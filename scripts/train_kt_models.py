"""Train, calibrate, and compare Knowledge Tracing models on ASSISTments 2009.

Models compared on a strict student-level 3-way split (70% train / 10% val / 20% test):
1. ``bkt_default``           — fixed-parameter BKT baseline;
2. ``bkt_em``                — BKT with EM-fitted (Baum-Welch) parameters on train;
3. ``dkt_masked_raw``        — LSTM DKT with masked BCEWithLogitsLoss (T = 1.0);
4. ``dkt_masked_calibrated`` — same DKT with post-hoc Temperature Scaling fitted on val.

Leakage guard: splits are made strictly on ``user_id`` with pairwise zero-overlap assertions
(``train ∩ val = ∅``, ``train ∩ test = ∅``, ``val ∩ test = ∅``). All models are evaluated on
the exact same ``t >= 1`` test interactions with AUC, ACC, Brier, NLL, and 15-bin ECE.

Usage::

    python3 scripts/train_kt_models.py --data data/kt/as_32m.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

from kag_pro.diagnosis.knowledge_tracing import (
    DeepKnowledgeTracer,
    EMKnowledgeTracer,
    KnowledgeTracer,
)

PRE_FIX_DKT_FALLBACK: dict[str, Any] = {
    "source": "benchmarks/results/kt_benchmark.json",
    "model": "dkt_unmasked_legacy",
    "n": 40813,
    "auc": 0.7715,
    "acc": 0.6795,
    "brier": 0.2373,
    "note": "Pre-fix unmasked BCELoss across all 45 skill outputs crushed predicted probabilities toward 0.",
}


def load_sequences(
    path: str,
    max_rows: int | None = None,
    dedup_order_id: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> dict[str, list[tuple[str, int]]]:
    """user_id -> ordered [(skill_name, 0/1)] using first attempts only.

    When ``dedup_order_id=True``, keeps strictly the first row for each ``(user_id, order_id)``
    to eliminate the ASSISTments 2009 multi-skill duplicate-row artifact (Xiong et al., EDM 2016).
    """
    per_student: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    seen_order_ids: set[tuple[str, int]] = set()
    valid_rows = 0
    duplicate_rows = 0

    with open(path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            if row.get("original") != "1" or row.get("correct") not in {"0", "1"}:
                continue
            skill = (row.get("skill_name") or "").strip()
            if not skill:
                continue
            try:
                order = int(row["order_id"])
            except (KeyError, TypeError, ValueError):
                continue

            valid_rows += 1
            uid = row["user_id"]
            key = (uid, order)
            if key in seen_order_ids:
                duplicate_rows += 1
                if dedup_order_id:
                    continue
            else:
                seen_order_ids.add(key)

            per_student[uid].append((order, skill, int(row["correct"])))

    if stats_out is not None:
        stats_out.clear()
        stats_out.update(
            {
                "dedup_order_id": bool(dedup_order_id),
                "valid_rows_before_dedup": valid_rows,
                "duplicate_order_id_rows_detected": duplicate_rows,
                "duplicate_order_id_rows_dropped": duplicate_rows if dedup_order_id else 0,
                "duplicate_row_rate": round(duplicate_rows / max(valid_rows, 1), 4),
            }
        )

    sequences = {}
    for uid, items in per_student.items():
        items.sort(key=lambda x: x[0])
        if len(items) >= 5:
            sequences[uid] = [(skill, correct) for _o, skill, correct in items]
    return sequences


def split_students_three_way(
    sequences: dict[str, list[tuple[str, int]]],
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> tuple[set[str], set[str], set[str]]:
    """Deterministic student-level 3-way split (default 70% train / 10% val / 20% test)."""
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to < 1.0.")

    students = sorted(sequences.keys())
    n = len(students)
    if n < 3:
        raise ValueError(f"Need at least 3 students for 3-way split, got {n}.")

    rng = random.Random(seed)
    rng.shuffle(students)

    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_val = 1
        n_train = n - 2

    train_ids = set(students[:n_train])
    val_ids = set(students[n_train : n_train + n_val])
    test_ids = set(students[n_train + n_val :])

    assert len(train_ids & val_ids) == 0, "student leakage between train and val"
    assert len(train_ids & test_ids) == 0, "student leakage between train and test"
    assert len(val_ids & test_ids) == 0, "student leakage between val and test"
    assert len(train_ids) + len(val_ids) + len(test_ids) == n
    return train_ids, val_ids, test_ids


def compute_nll(probs: list[float], labels: list[int], eps: float = 1e-7) -> float:
    """Binary negative log-likelihood (log-loss) with probability clipping."""
    if not probs:
        return 0.0
    total = 0.0
    for p, y in zip(probs, labels):
        pc = min(max(float(p), eps), 1.0 - eps)
        total += -(math.log(pc) if y else math.log(1.0 - pc))
    return total / len(probs)


def compute_ece(probs: list[float], labels: list[int], n_bins: int = 15) -> float:
    """Expected Calibration Error across ``n_bins`` equal-width bins on ``[0, 1]``."""
    if not probs:
        return 0.0
    bin_counts = [0] * n_bins
    bin_prob_sums = [0.0] * n_bins
    bin_label_sums = [0.0] * n_bins

    for p, y in zip(probs, labels):
        pc = min(max(float(p), 0.0), 1.0)
        idx = min(int(pc * n_bins), n_bins - 1)
        bin_counts[idx] += 1
        bin_prob_sums[idx] += pc
        bin_label_sums[idx] += float(y)

    n = len(probs)
    ece = 0.0
    for count, p_sum, y_sum in zip(bin_counts, bin_prob_sums, bin_label_sums):
        if count > 0:
            bin_conf = p_sum / count
            bin_acc = y_sum / count
            ece += abs(bin_acc - bin_conf) * (count / n)
    return ece


def _metrics(probs: list[float], labels: list[int], n_bins: int = 15) -> dict[str, Any]:
    if not probs:
        return {"n": 0}
    n = len(labels)
    auc = float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else 0.5
    acc = sum(1 for p, y in zip(probs, labels) if (p >= 0.5) == bool(y)) / n
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    nll = compute_nll(probs, labels)
    ece = compute_ece(probs, labels, n_bins=n_bins)
    return {
        "n": n,
        "auc": round(auc, 4),
        "acc": round(acc, 4),
        "brier": round(brier, 4),
        "nll": round(nll, 4),
        "ece_15": round(ece, 4),
    }


def _eval_bkt(
    tracer: KnowledgeTracer,
    sequences: dict[str, list[tuple[str, int]]],
    skip_first: bool = True,
) -> dict[str, Any]:
    """Score next-interaction prediction for BKT on ``t >= 1`` (same denominator as DKT)."""
    probs: list[float] = []
    labels: list[int] = []
    for seq in sequences.values():
        state = KnowledgeTracer(
            p_init=tracer.p_init,
            p_learn=tracer.p_learn,
            p_guess=tracer.p_guess,
            p_slip=tracer.p_slip,
        )
        for idx, (skill, correct) in enumerate(seq):
            p = state.predict(skill)
            if idx >= 1 or not skip_first:
                probs.append(p)
                labels.append(correct)
            state.update(skill, bool(correct))
    return _metrics(probs, labels)


def _eval_dkt(
    dkt: DeepKnowledgeTracer,
    sequences: dict[str, list[tuple[str, int]]],
) -> tuple[dict[str, Any], float]:
    """Score teacher-forced ``t >= 1`` predictions for DKT safely aligned with ground truth."""
    probs: list[float] = []
    labels: list[int] = []
    t0 = time.perf_counter()
    for seq in sequences.values():
        preds = dkt.predict_sequence(seq)
        expected_labels = [
            seq[t][1] for t in range(1, len(seq)) if seq[t][0] in dkt.skill_to_idx
        ]
        assert len(preds) == len(expected_labels), "DKT prediction/label alignment mismatch"
        for (_skill, prob), y in zip(preds, expected_labels):
            probs.append(prob)
            labels.append(y)
    elapsed = time.perf_counter() - t0
    return _metrics(probs, labels), elapsed


def _load_pre_fix_reference(legacy_path: Path = Path("benchmarks/results/kt_benchmark.json")) -> dict[str, Any]:
    if legacy_path.exists():
        try:
            payload = json.loads(legacy_path.read_text(encoding="utf-8"))
            dkt_old = payload.get("models", {}).get("dkt", {})
            if dkt_old:
                return {
                    "source": str(legacy_path),
                    "model": "dkt_unmasked_legacy",
                    "n": dkt_old.get("n"),
                    "auc": dkt_old.get("auc"),
                    "acc": dkt_old.get("acc"),
                    "brier": dkt_old.get("brier"),
                    "split": payload.get("split"),
                    "note": PRE_FIX_DKT_FALLBACK["note"],
                }
        except Exception:  # noqa: BLE001 - fall back to recorded frozen numbers
            pass
    return dict(PRE_FIX_DKT_FALLBACK)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train, calibrate, and evaluate BKT vs EM-BKT vs masked/calibrated DKT.",
    )
    parser.add_argument("--data", default="data/kt/as_32m.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-students", type=int, default=0, help="cap train students for DKT; 0 = all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--patience", type=int, default=5, help="early-stopping patience on val NLL (0 disables)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dedup-order-id",
        action="store_true",
        help="Keep strictly the first row per (user_id, order_id) (EDM 2016 multi-skill dedup control).",
    )
    parser.add_argument("--output", default="benchmarks/results/kt_calibration_benchmark.json")
    parser.add_argument("--model-out", default="data/kt/dkt_model_calibrated.pt")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    load_stats: dict[str, Any] = {}
    sequences = load_sequences(
        args.data,
        args.max_rows,
        dedup_order_id=args.dedup_order_id,
        stats_out=load_stats,
    )
    n_inter = sum(len(v) for v in sequences.values())
    skills = sorted({s for seq in sequences.values() for s, _ in seq})
    lens = [len(v) for v in sequences.values()]
    print(
        f"dataset={args.data} dedup_order_id={args.dedup_order_id} "
        f"valid_rows={load_stats['valid_rows_before_dedup']} "
        f"dup_dropped={load_stats['duplicate_order_id_rows_dropped']} "
        f"dup_rate={load_stats['duplicate_row_rate']:.4f} "
        f"students={len(sequences)} interactions={n_inter} skills={len(skills)} "
        f"avg_len={sum(lens) / len(lens):.1f} median_len={sorted(lens)[len(lens) // 2]}"
    )

    # Strict student-level 70 / 10 / 20 split with explicit 3-way zero-overlap audit
    train_ids, val_ids, test_ids = split_students_three_way(
        sequences, seed=args.seed, train_ratio=0.7, val_ratio=0.1
    )
    train_val_overlap = len(train_ids & val_ids)
    train_test_overlap = len(train_ids & test_ids)
    val_test_overlap = len(val_ids & test_ids)
    print(
        f"student-level 70/10/20 split: train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} "
        f"overlaps=(train&val={train_val_overlap}, train&test={train_test_overlap}, val&test={val_test_overlap})"
    )

    train = {uid: sequences[uid] for uid in sorted(train_ids)}
    train_skills = {skill for seq in train.values() for skill, _ in seq}
    val = {
        uid: sequences[uid]
        for uid in sorted(val_ids)
        if all(skill in train_skills for skill, _ in sequences[uid])
    }
    test = {
        uid: sequences[uid]
        for uid in sorted(test_ids)
        if all(skill in train_skills for skill, _ in sequences[uid])
    }
    val_dropped = len(val_ids) - len(val)
    test_dropped = len(test_ids) - len(test)
    print(
        f"unseen-skill filter: val_dropped={val_dropped} (kept={len(val)}), "
        f"test_dropped={test_dropped} (kept={len(test)})"
    )

    # --- 1) fixed-parameter BKT ---
    baseline = KnowledgeTracer()
    res_default = _eval_bkt(baseline, test)
    print(
        f"[bkt_default         ] AUC={res_default['auc']:.4f} ACC={res_default['acc']:.4f} "
        f"Brier={res_default['brier']:.4f} NLL={res_default['nll']:.4f} "
        f"ECE={res_default['ece_15']:.4f} n={res_default['n']}"
    )

    # --- 2) EM-fitted BKT (fitted strictly on train) ---
    em = EMKnowledgeTracer()
    skill_seqs: list[list[int]] = []
    for seq in train.values():
        per_skill: dict[str, list[int]] = defaultdict(list)
        for skill, correct in seq:
            per_skill[skill].append(correct)
        skill_seqs.extend(v for v in per_skill.values() if v)
    t_fit = time.perf_counter()
    params = em.fit(skill_seqs)
    fit_seconds = time.perf_counter() - t_fit
    print(
        f"[bkt_em] fitted in {fit_seconds:.1f}s over {len(skill_seqs)} (student,skill) sequences: "
        f"p_init={params['p_init']:.4f} p_learn={params['p_learn']:.4f} "
        f"p_guess={params['p_guess']:.4f} p_slip={params['p_slip']:.4f}"
    )
    res_em = _eval_bkt(em, test)
    print(
        f"[bkt_em              ] AUC={res_em['auc']:.4f} ACC={res_em['acc']:.4f} "
        f"Brier={res_em['brier']:.4f} NLL={res_em['nll']:.4f} "
        f"ECE={res_em['ece_15']:.4f} n={res_em['n']}"
    )

    # --- 3) Masked DKT (raw, T = 1.0) ---
    rng = random.Random(args.seed)
    train_items = list(train.items())
    rng.shuffle(train_items)
    if args.max_students and args.max_students > 0:
        train_items = train_items[: args.max_students]
    val_seqs = list(val.values())

    dkt = DeepKnowledgeTracer(hidden_size=args.hidden, learning_rate=args.lr)
    t_train = time.perf_counter()
    fit_info = dkt.fit(
        [seq for _uid, seq in train_items],
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        val_sequences=val_seqs if args.patience > 0 else None,
        patience=args.patience if args.patience > 0 else None,
    )
    train_seconds = time.perf_counter() - t_train

    res_dkt_raw, infer_raw_s = _eval_dkt(dkt, test)
    print(
        f"[dkt_masked_raw      ] AUC={res_dkt_raw['auc']:.4f} ACC={res_dkt_raw['acc']:.4f} "
        f"Brier={res_dkt_raw['brier']:.4f} NLL={res_dkt_raw['nll']:.4f} "
        f"ECE={res_dkt_raw['ece_15']:.4f} n={res_dkt_raw['n']} "
        f"train={train_seconds:.1f}s epochs_run={fit_info['epochs_run']} T=1.0000"
    )

    # --- 4) Masked DKT + Temperature Scaling (fitted strictly on val) ---
    t_cal = time.perf_counter()
    cal_info = dkt.fit_temperature(val_seqs)
    cal_seconds = time.perf_counter() - t_cal
    res_dkt_cal, infer_cal_s = _eval_dkt(dkt, test)
    print(
        f"[dkt_masked_calibrated] AUC={res_dkt_cal['auc']:.4f} ACC={res_dkt_cal['acc']:.4f} "
        f"Brier={res_dkt_cal['brier']:.4f} NLL={res_dkt_cal['nll']:.4f} "
        f"ECE={res_dkt_cal['ece_15']:.4f} n={res_dkt_cal['n']} "
        f"T={cal_info['temperature']:.4f} val_nll={cal_info['nll_before']:.4f}->{cal_info['nll_after']:.4f}"
    )

    # Same-denominator audit across all 4 models
    print(
        f"same-denominator check: bkt_default={res_default['n']} bkt_em={res_em['n']} "
        f"dkt_masked_raw={res_dkt_raw['n']} dkt_masked_calibrated={res_dkt_cal['n']}"
    )
    assert (
        res_default["n"] == res_em["n"] == res_dkt_raw["n"] == res_dkt_cal["n"]
    ), "models scored on different test samples"
    if not args.max_students:
        assert len(train_items) == len(train), "DKT training students != BKT/EM training students"

    skills_out = str(Path(args.model_out).with_suffix(".skills.json"))
    dkt.save(args.model_out, skills_out)
    print(f"saved calibrated DKT weights -> {args.model_out} (skills -> {skills_out})")

    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": args.data,
        "dataset_note": "ASSISTments 2009 Skill Builder subset streamed from pyBKT mirror (as.csv); first attempts only",
        "students": len(sequences),
        "interactions": n_inter,
        "skills": len(skills),
        "seed": args.seed,
        "dedup_order_id": load_stats["dedup_order_id"],
        "valid_rows_before_dedup": load_stats["valid_rows_before_dedup"],
        "duplicate_order_id_rows_dropped": load_stats["duplicate_order_id_rows_dropped"],
        "duplicate_row_rate": load_stats["duplicate_row_rate"],
        "eval_protocol": (
            "student-level 70/10/20 train/val/test split; next-interaction prediction t>=1 only; "
            "all models evaluated on the exact same test interactions; Temperature Scaling fitted strictly on val"
        ),
        "split": {
            "train_students": len(train_ids),
            "val_students": len(val_ids),
            "test_students": len(test_ids),
            "val_kept_students": len(val),
            "val_dropped_unseen_skills": val_dropped,
            "test_kept_students": len(test),
            "test_dropped_unseen_skills": test_dropped,
            "train_val_overlap": train_val_overlap,
            "train_test_overlap": train_test_overlap,
            "val_test_overlap": val_test_overlap,
        },
        "pre_fix_reference": _load_pre_fix_reference(),
        "models": {
            "bkt_default": res_default,
            "bkt_em": {**res_em, **params, "fit_seconds": round(fit_seconds, 2)},
            "dkt_masked_raw": {
                **res_dkt_raw,
                "temperature": 1.0,
                "train_seconds": round(train_seconds, 2),
                "infer_seconds": round(infer_raw_s, 3),
                "train_students": len(train_items),
                "epochs_requested": args.epochs,
                "epochs_run": fit_info["epochs_run"],
                "best_val_loss": fit_info["best_val_loss"],
                "hidden": args.hidden,
                "batch_size": args.batch_size,
                "lr": args.lr,
            },
            "dkt_masked_calibrated": {
                **res_dkt_cal,
                "temperature": cal_info["temperature"],
                "calibration_val_n": cal_info["val_n"],
                "calibration_val_nll_before": cal_info["nll_before"],
                "calibration_val_nll_after": cal_info["nll_after"],
                "calibration_seconds": round(cal_seconds, 3),
                "infer_seconds": round(infer_cal_s, 3),
            },
        },
        "total_seconds": round(time.perf_counter() - t0, 2),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved KT calibration benchmark: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
