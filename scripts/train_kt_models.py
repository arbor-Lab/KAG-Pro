"""Train and compare Knowledge Tracing models on ASSISTments 2009 (student-level split).

Models compared on the same student-level 80/20 split:
1. `bkt_default` — the fixed-parameter BKT currently used online;
2. `bkt_em`      — BKT with EM-fitted (Baum-Welch) parameters;
3. `dkt`         — LSTM Deep Knowledge Tracing (Piech et al., 2015).

Leakage guard: splits are made on `user_id`, never on interactions, so no student appears in
both train and test. The script prints the overlap check explicitly.

Dataset: ASSISTments 2009-2010 Skill Builder (`as.csv`, pyBKT mirror). We stream the first
`--max-bytes` of the file and keep the complete rows, which is enough for a fair comparison and
keeps the repo artifact small. Metrics: AUC and ACC on the next-interaction prediction task.

Usage:
    .venv/bin/python scripts/train_kt_models.py --data data/kt/as_part.csv --max-students 1200
"""

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from sklearn.metrics import roc_auc_score

from kag_pro.diagnosis.knowledge_tracing import (
    DeepKnowledgeTracer,
    EMKnowledgeTracer,
    KnowledgeTracer,
)


def load_sequences(path: str, max_rows: int | None = None) -> dict[str, list[tuple[str, int]]]:
    """user_id -> ordered [(skill_name, 0/1)] using first attempts only."""
    per_student: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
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
            per_student[row["user_id"]].append((order, skill, int(row["correct"])))
    sequences = {}
    for uid, items in per_student.items():
        items.sort(key=lambda x: x[0])
        if len(items) >= 5:
            sequences[uid] = [(skill, correct) for _o, skill, correct in items]
    return sequences


def _eval_bkt(
    tracer, sequences: dict[str, list[tuple[str, int]]], skip_first: bool = True,
) -> dict:
    """Score next-interaction prediction for BKT.

    `skip_first=True` drops the prediction for each student's first interaction: DKT cannot
    emit a t=0 prediction (it needs at least one prior step), so skipping it here is what makes
    the three models share an identical denominator instead of silently comparing 41,369 vs
    40,813 interactions.
    """
    probs, labels = [], []
    for seq in sequences.values():
        state = KnowledgeTracer(
            p_init=tracer.p_init, p_learn=tracer.p_learn, p_guess=tracer.p_guess, p_slip=tracer.p_slip
        )
        for idx, (skill, correct) in enumerate(seq):
            p = state.predict(skill)
            if idx >= 1 or not skip_first:
                probs.append(p)
                labels.append(correct)
            state.update(skill, bool(correct))
    return _metrics(probs, labels)


def _metrics(probs: list[float], labels: list[int]) -> dict:
    if not probs:
        return {"n": 0}
    auc = roc_auc_score(labels, probs)
    acc = sum(1 for p, y in zip(probs, labels) if (p >= 0.5) == bool(y)) / len(labels)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels)
    return {"n": len(labels), "auc": round(auc, 4), "acc": round(acc, 4), "brier": round(brier, 4)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate BKT vs EM-BKT vs DKT.")
    parser.add_argument("--data", default="data/kt/as_part.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-students", type=int, default=0, help="cap students used for DKT training; 0 = all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="benchmarks/results/kt_benchmark.json")
    parser.add_argument("--model-out", default="data/kt/dkt_model.pt")
    args = parser.parse_args()

    t0 = time.perf_counter()
    sequences = load_sequences(args.data, args.max_rows)
    n_inter = sum(len(v) for v in sequences.values())
    skills = sorted({s for seq in sequences.values() for s, _ in seq})
    lens = [len(v) for v in sequences.values()]
    print(
        f"dataset={args.data} students={len(sequences)} interactions={n_inter} skills={len(skills)} "
        f"avg_len={sum(lens)/len(lens):.1f} median_len={sorted(lens)[len(lens)//2]}"
    )

    rng = random.Random(args.seed)
    students = sorted(sequences)
    rng.shuffle(students)
    cut = int(len(students) * 0.8)
    train_ids, test_ids = set(students[:cut]), set(students[cut:])
    overlap = train_ids & test_ids
    print(f"student-level split: train={len(train_ids)} test={len(test_ids)} overlap={len(overlap)}")
    assert not overlap, "student leakage between train and test"
    train = {uid: sequences[uid] for uid in train_ids}
    # Fair comparison: keep only test sequences whose skills were seen in training, so DKT is not
    # penalised by unknown skill ids and BKT/DKT are scored on exactly the same interactions.
    train_skills = {skill for seq in train.values() for skill, _ in seq}
    test = {
        uid: seq for uid in test_ids if all(skill in train_skills for skill, _ in sequences[uid])
        for seq in [sequences[uid]]
    }
    dropped = len(test_ids) - len(test)
    print(f"test sequences dropped for unseen skills: {dropped}; kept={len(test)}")

    # --- 1) fixed-parameter BKT (current online behavior) ---
    # Same denominator as DKT: score from the 2nd interaction onward (DKT has no t=0 output).
    baseline = KnowledgeTracer()
    res_default = _eval_bkt(baseline, test)
    print(f"[bkt_default] AUC={res_default['auc']:.4f} ACC={res_default['acc']:.4f} "
          f"Brier={res_default['brier']:.4f} n={res_default['n']}")

    # --- 2) EM-fitted BKT ---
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
    print(f"[bkt_em     ] AUC={res_em['auc']:.4f} ACC={res_em['acc']:.4f} "
          f"Brier={res_em['brier']:.4f} n={res_em['n']}")

    # --- 3) DKT ---
    train_items = list(train.items())
    rng.shuffle(train_items)
    if args.max_students and args.max_students > 0:
        train_items = train_items[: args.max_students]
    dkt = DeepKnowledgeTracer(hidden_size=args.hidden)
    t_train = time.perf_counter()
    dkt.fit([seq for _uid, seq in train_items], epochs=args.epochs)
    train_seconds = time.perf_counter() - t_train

    probs, labels = [], []
    t_infer = time.perf_counter()
    for seq in test.values():
        for idx, (_skill, prob) in enumerate(dkt.predict_sequence(seq)):
            probs.append(prob)
            labels.append(seq[idx + 1][1])
    infer_seconds = time.perf_counter() - t_infer
    res_dkt = _metrics(probs, labels)
    print(
        f"[dkt        ] AUC={res_dkt['auc']:.4f} ACC={res_dkt['acc']:.4f} "
        f"Brier={res_dkt['brier']:.4f} n={res_dkt['n']} "
        f"train={train_seconds:.1f}s infer={infer_seconds:.1f}s students={len(train_items)} "
        f"epochs={args.epochs} hidden={args.hidden}"
    )
    # Denominator audit: DKT can only score t>=1, so all models must now agree exactly.
    print(f"same-denominator check: bkt_default={res_default['n']} bkt_em={res_em['n']} "
          f"dkt={res_dkt['n']} gap={res_dkt['n'] - res_default['n']}")
    assert res_default["n"] == res_em["n"] == res_dkt["n"], "models scored on different samples"
    if not args.max_students:
        assert len(train_items) == len(train), "DKT training students != BKT/EM training students"

    dkt.save(args.model_out, str(Path(args.model_out).with_suffix(".skills.json")))
    print(f"saved DKT weights -> {args.model_out}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": args.data,
        "dataset_note": "ASSISTments 2009 Skill Builder subset streamed from pyBKT mirror (as.csv); first attempts only",
        "students": len(sequences),
        "interactions": n_inter,
        "skills": len(skills),
        "eval_protocol": (
            "next-interaction prediction, t>=1 only (DKT has no t=0 output); "
            "all three models scored on the exact same interactions"
        ),
        "split": {"train_students": len(train_ids), "test_students": len(test_ids), "overlap": len(overlap)},
        "models": {
            "bkt_default": res_default,
            "bkt_em": {**res_em, **params, "fit_seconds": round(fit_seconds, 2)},
            "dkt": {
                **res_dkt,
                "train_seconds": round(train_seconds, 2),
                "infer_seconds": round(infer_seconds, 2),
                "train_students": len(train_items),
                "epochs": args.epochs,
                "hidden": args.hidden,
            },
        },
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved KT benchmark: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
