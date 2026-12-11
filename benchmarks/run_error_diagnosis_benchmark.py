"""Error-diagnosis benchmark: legacy rule classifier vs Structured LLM classifier.

Runs both systems on the hand-authored `error_diagnosis_eval.jsonl` (90 items / 17 classes),
reports Accuracy, Macro-F1, Weighted-F1, per-class F1, top confusion pairs, latency and token
cost, and dumps a 20-item audit file for human review.

Usage:
    LLM_MODEL=deepseek-chat .venv/bin/python benchmarks/run_error_diagnosis_benchmark.py \
        --model deepseek-chat --workers 8
"""

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from kag_pro.diagnosis.classifier import ErrorClassifier, StructuredErrorClassifier

# DeepSeek public list price (CNY / 1M tokens); override with --price-in/--price-out if needed.
DEFAULT_PRICE_IN = 2.0
DEFAULT_PRICE_OUT = 8.0


def load_items(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _f1_scores(gold: list[str], pred: list[str], labels: list[str]) -> tuple[dict, float, float]:
    per_class = {}
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for g in gold if g == label),
        }
    macro = statistics.fmean(v["f1"] for v in per_class.values())
    total = len(gold)
    weighted = sum(v["f1"] * v["support"] for v in per_class.values()) / total if total else 0.0
    return per_class, round(macro, 4), round(weighted, 4)


def _confusion_pairs(gold: list[str], pred: list[str], top_n: int = 5) -> list[dict]:
    counts: dict[tuple[str, str], int] = {}
    for g, p in zip(gold, pred):
        if g != p:
            counts[(g, p)] = counts.get((g, p), 0) + 1
    pairs = sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]
    return [{"gold": g, "predicted": p, "count": c} for (g, p), c in pairs]


def evaluate(name: str, fn, items: list[dict], workers: int, labels: list[str]) -> dict:
    def run(item):
        t0 = time.perf_counter()
        try:
            out = fn(item)
            err = None
        except Exception as exc:  # noqa: BLE001 - one bad item must not kill the benchmark
            out, err = {"error_type": "concept_confusion"}, str(exc)
        latency = (time.perf_counter() - t0) * 1000.0
        return {
            "id": item["id"],
            "gold": item["expected_error_type"],
            "pred": out.get("error_type"),
            "latency_ms": round(latency, 2),
            "knowledge_point": out.get("knowledge_point", ""),
            "source": out.get("source", "rule"),
            "usage": out.get("usage") or {},
            "error": err,
        }

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run, items))
    wall_ms = (time.perf_counter() - t_start) * 1000.0

    gold = [r["gold"] for r in rows]
    pred = [r["pred"] or "" for r in rows]
    per_class, macro, weighted = _f1_scores(gold, pred, labels)
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    lat = [r["latency_ms"] for r in rows]
    prompt_tokens = sum(int(r["usage"].get("prompt_tokens", 0)) for r in rows)
    completion_tokens = sum(int(r["usage"].get("completion_tokens", 0)) for r in rows)
    results = {
        "name": name,
        "accuracy": round(acc, 4),
        "macro_f1": macro,
        "weighted_f1": weighted,
        "per_class": per_class,
        "confusion_pairs": _confusion_pairs(gold, pred),
        "latency_p50_ms": round(statistics.median(lat), 2),
        "latency_p95_ms": round(sorted(lat)[max(0, int(len(lat) * 0.95) - 1)], 2),
        "wall_time_ms": round(wall_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "source_breakdown": {
            s: sum(1 for r in rows if r["source"] == s) for s in sorted({r["source"] for r in rows})
        },
        "errors": [r for r in rows if r["error"]],
        "rows": rows,
    }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare rule vs Structured LLM error classifier.")
    parser.add_argument("--dataset", default="benchmarks/datasets/error_diagnosis_eval.jsonl")
    parser.add_argument("--model", default=None, help="LLM model; defaults to LLM_MODEL env")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--audit-size", type=int, default=20)
    parser.add_argument("--price-in", type=float, default=DEFAULT_PRICE_IN)
    parser.add_argument("--price-out", type=float, default=DEFAULT_PRICE_OUT)
    parser.add_argument("--output", default="benchmarks/results/error_diagnosis_benchmark.json")
    parser.add_argument("--audit-out", default="benchmarks/results/error_diagnosis_audit.json")
    args = parser.parse_args()

    items = load_items(args.dataset)
    labels = list(ErrorClassifier.ERROR_PATTERNS)
    print(f"dataset={args.dataset} items={len(items)} classes={len(labels)}")

    rule = evaluate(
        "rule_v1",
        lambda it: ErrorClassifier.classify(it["question"], it["student_answer"], it["reference_answer"]),
        items,
        workers=args.workers,
        labels=labels,
    )

    structured_clf = StructuredErrorClassifier(model=args.model)
    llm = evaluate(
        "structured_llm",
        lambda it: structured_clf.classify(it["question"], it["student_answer"], it["reference_answer"]),
        items,
        workers=args.workers,
        labels=labels,
    )

    def cost(prompt: int, completion: int) -> float:
        return round(prompt / 1_000_000 * args.price_in + completion / 1_000_000 * args.price_out, 4)

    for res in (rule, llm):
        res["cost_cny"] = cost(res["prompt_tokens"], res["completion_tokens"])

    for res in (rule, llm):
        print(
            f"[{res['name']:14s}] Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | "
            f"WeightedF1={res['weighted_f1']:.4f} | P50={res['latency_p50_ms']:.1f}ms | "
            f"P95={res['latency_p95_ms']:.1f}ms | tokens={res['prompt_tokens']}/{res['completion_tokens']} | "
            f"cost=¥{res['cost_cny']:.4f} | source={res['source_breakdown']}"
        )
    print("top confusion pairs (structured_llm):")
    for pair in llm["confusion_pairs"]:
        print(f"  {pair['gold']} -> {pair['predicted']} x{pair['count']}")
    print("per-class F1 (structured_llm):")
    for label, stats in sorted(llm["per_class"].items(), key=lambda kv: kv[1]["f1"]):
        print(f"  {label:26s} f1={stats['f1']:.3f} (support={stats['support']})")

    report = {
        "timestamp": datetime.now().isoformat(),
        "dataset": args.dataset,
        "dataset_note": "hand-authored K12 misconception items, not generated by the classifier prompt",
        "model": structured_clf._model,
        "pricing_cny_per_1m": {"input": args.price_in, "output": args.price_out},
        "systems": {"rule_v1": {k: v for k, v in rule.items() if k != "rows"},
                    "structured_llm": {k: v for k, v in llm.items() if k != "rows"}},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark report: {out}")

    rng = random.Random(42)
    by_id = {r["id"]: r for r in llm["rows"]}
    rule_by_id = {r["id"]: r for r in rule["rows"]}
    sample = rng.sample(items, min(args.audit_size, len(items)))
    audit = []
    for item in sample:
        row = by_id[item["id"]]
        audit.append(
            {
                "id": item["id"],
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "student_answer": item["student_answer"],
                "expected_error_type": item["expected_error_type"],
                "label_reason": item["label_reason"],
                "llm_pred": row["pred"],
                "llm_knowledge_point": row["knowledge_point"],
                "rule_pred": rule_by_id[item["id"]]["pred"],
                "human_verdict": None,
                "note": "",
                "annotator": "pending_human",
            }
        )
    audit_path = Path(args.audit_out)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(audit)}-item audit file: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
