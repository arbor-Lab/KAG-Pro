"""Verifier benchmark: legacy (top-1, serial, reasoning model) vs fast judge (top-3, batch/concurrent).

The 30 labeled claims are grouped into 10 synthetic "answers" of 3 claims each, so the batch
mode is exercised the way it runs online (one judge call per answer, several claims per call).

Measures on `benchmarks/datasets/verifier_eval.jsonl` (10 supported / 10 contradicted /
10 neutral, hand-labeled against the indexed textbook chunks):

- three-class accuracy and macro-F1
- hallucination interception recall = recall on the `contradicted` class
- verifier latency per answer and per claim (P50 / P95)
- prompt/completion tokens and estimated cost

Usage:
    .venv/bin/python benchmarks/run_verifier_benchmark.py --workers 8
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from kag_pro.core.generator import Generator
from kag_pro.core.vector_store import VectorStore
from kag_pro.core.verifier import FactualVerifier
from kag_pro.utils.config import get_config

LABELS = ["supported", "neutral", "contradicted"]
GROUP_SIZE = 3


class UsageTrackingGenerator:
    """Wraps a Generator and accumulates token usage across judge calls."""

    def __init__(self, model: str):
        self._inner = Generator(model=model)
        self.model = model
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.errors = 0

    def call_with_usage(self, system, user, temperature=0.0, max_tokens=800):
        self.calls += 1
        try:
            text, usage = self._inner.call_with_usage(
                system=system, user=user, temperature=temperature, max_tokens=max_tokens,
            )
        except Exception:
            self.errors += 1
            raise
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        return text, usage

    def call(self, system, user, temperature=0.0, max_tokens=800):
        return self.call_with_usage(system, user, temperature, max_tokens)[0]


def load_items(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_config(name: str, items: list[dict], store, model: str | None, **kwargs) -> dict:
    if model is None:  # local NLI: no LLM, no token accounting
        judge = None
        verifier = FactualVerifier(store, generator=None, judge_mode="nli", **kwargs)
    else:
        judge = UsageTrackingGenerator(model)
        verifier = FactualVerifier(store, generator=judge, **kwargs)

    rows, answer_latencies = [], []
    for start in range(0, len(items), GROUP_SIZE):
        group = items[start : start + GROUP_SIZE]
        answer = "。".join(item["claim"] for item in group) + "。"
        result = verifier.verify("", answer)
        answer_latencies.append(result["timings"]["total_ms"])

        # Claim extraction strips the trailing 。 — normalise both sides before matching.
        predicted = {}
        for key, label in (
            ("supported", "supported"), ("contradicted", "contradicted"),
            ("unsupported", "neutral"),
        ):
            for entry in result[key]:
                predicted[entry["claim"].rstrip("。 ").strip()] = label

        per_claim = result["timings"]["total_ms"] / max(1, result["total_claims"])
        for item in group:
            rows.append({
                "id": item["id"],
                "expected": item["expected"],
                "predicted": predicted.get(item["claim"].rstrip("。 ").strip(), "missing"),
                "latency_ms": per_claim,
            })

    metrics = _score(rows)
    metrics.update({
        "config": name,
        "model": model or "local-nli",
        "judge_calls": judge.calls if judge else 0,
        "judge_errors": judge.errors if judge else 0,
        "prompt_tokens": judge.prompt_tokens if judge else 0,
        "completion_tokens": judge.completion_tokens if judge else 0,
        "per_answer_p50_ms": round(statistics.median(answer_latencies), 1),
        "per_answer_p95_ms": round(
            sorted(answer_latencies)[max(0, int(0.95 * len(answer_latencies)) - 1)], 1
        ),
        "answers": len(answer_latencies),
    })
    return {"metrics": metrics, "rows": rows}


def _score(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(1 for r in rows if r["expected"] == r["predicted"])
    per_class = {}
    for label in LABELS:
        tp = sum(1 for r in rows if r["expected"] == label and r["predicted"] == label)
        fp = sum(1 for r in rows if r["expected"] != label and r["predicted"] == label)
        fn = sum(1 for r in rows if r["expected"] == label and r["predicted"] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "support": tp + fn,
        }
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(LABELS)
    lat = [r["latency_ms"] for r in rows]
    confusion = Counter((r["expected"], r["predicted"]) for r in rows)
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "hallucination_recall": per_class["contradicted"]["recall"],
        "per_claim_p50_ms": round(statistics.median(lat), 1),
        "per_claim_p95_ms": round(sorted(lat)[max(0, int(0.95 * n) - 1)], 1),
        "confusion": {f"{a}->{b}": c for (a, b), c in sorted(confusion.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="benchmarks/datasets/verifier_eval.jsonl")
    parser.add_argument("--output", default="benchmarks/results/verifier_benchmark.json")
    parser.add_argument("--legacy-model", default=None, help="default: LLM_MODEL from config")
    parser.add_argument("--fast-model", default="deepseek-chat")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-legacy", action="store_true")
    parser.add_argument("--only", default=None, help="run a single config by name")
    parser.add_argument("--price-in", type=float, default=2.0, help="CNY per 1M prompt tokens")
    parser.add_argument("--price-out", type=float, default=8.0, help="CNY per 1M completion tokens")
    args = parser.parse_args()

    items = load_items(args.dataset)
    store = VectorStore()
    print(f"dataset={args.dataset} items={len(items)} groups={GROUP_SIZE} "
          f"collection={store.count()} chunks")

    legacy_model = args.legacy_model or get_config()["llm_model"]
    configs = []
    if not args.skip_legacy:
        configs.append(
            ("legacy_top1_serial", legacy_model, dict(
                top_k_evidence=1, judge_workers=1, batch_judge=False,
            ))
        )
    configs.append(
        ("p1_7_top3_batch_fast", args.fast_model, dict(
            top_k_evidence=3, batch_judge=True,
        ))
    )
    configs.append(
        ("p1_7_top3_concurrent_fast", args.fast_model, dict(
            top_k_evidence=3, judge_workers=args.workers, batch_judge=False,
        ))
    )
    configs.append(("plan_b_nli_local", None, dict(top_k_evidence=3)))
    if args.only:
        configs = [c for c in configs if c[0] == args.only]

    results = {}
    for name, model, kwargs in configs:
        print(f"\n=== {name} (judge={model}, {kwargs}) ===")
        out = run_config(name, items, store, model, **kwargs)
        m = out["metrics"]
        m["cost_cny"] = round(
            m["prompt_tokens"] / 1_000_000 * args.price_in
            + m["completion_tokens"] / 1_000_000 * args.price_out, 4,
        )
        results[name] = {"metrics": m, "rows": out["rows"]}
        print(
            f"Acc={m['accuracy']:.4f} MacroF1={m['macro_f1']:.4f} "
            f"hallucination_recall={m['hallucination_recall']:.4f}"
        )
        print(
            f"per-answer P50={m['per_answer_p50_ms']:.1f}ms P95={m['per_answer_p95_ms']:.1f}ms | "
            f"per-claim P50={m['per_claim_p50_ms']:.1f}ms P95={m['per_claim_p95_ms']:.1f}ms | "
            f"calls={m['judge_calls']} tokens={m['prompt_tokens']}/{m['completion_tokens']} "
            f"cost=¥{m['cost_cny']:.4f}"
        )
        print("  per-class:", {
            k: f"P{v['precision']:.2f}/R{v['recall']:.2f}/F{v['f1']:.2f}"
            for k, v in m["per_class"].items()
        })
        print("  confusion:", m["confusion"])

    payload = {
        "dataset": args.dataset,
        "n_items": len(items),
        "group_size": GROUP_SIZE,
        "note": (
            "30 claims hand-labeled by the assistant against indexed textbook chunks "
            "(10 supported / 10 contradicted / 10 neutral); not teacher-annotated. "
            "Claims grouped 3 per answer so batch judging is exercised as in production. "
            "Cost estimated at ¥%.1f/¥%.1f per 1M in/out tokens." % (args.price_in, args.price_out)
        ),
        "results": {k: v["metrics"] for k, v in results.items()},
        "rows": {k: v["rows"] for k, v in results.items()},
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
