#!/usr/bin/env python
"""端到端 4 组消融（严格单调递进，同一模型 / 同一测试集 / 可断点续跑）。

变体：
    pure_llm     纯 LLM 裸答（无检索、无 KG、无 Verifier）
    naive_rag    dense_only Top-5 + LLM（无词法融合、无 KG、无 Verifier）
    rag_kg_ppr   dense_lexical + kg_ppr_lexical（168 实体手写图）+ LLM（无 Verifier）
    kag_pro_full 同上 + Verifier（Top-3 并发快速判官）+ LOW 时一次自我修订

指标：100 道可答题的 Exact Match / Contains Match / 语义余弦 / 独立 LLM 判官正确率 /
忠实度（verifier faith_score）/ P50/P95；20 道超纲题拒答率；配对检验（t 检验 +
Wilcoxon + Cohen's d）。

用法::

    QA_CACHE=0 python benchmarks/run_stage_c_ablation.py --model deepseek-chat --workers 6
    # 断点续跑：重跑同一条命令即可，已完成的 (variant, id) 会跳过
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kag_pro.core.embedder import Embedder
from kag_pro.core.generator import Generator
from kag_pro.core.hybrid_retriever import HybridRetriever
from kag_pro.core.retriever import Retriever
from kag_pro.core.vector_store import VectorStore
from kag_pro.core.verifier import FactualVerifier
from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.kg_retriever import KGRetriever

VARIANTS = ["pure_llm", "naive_rag", "rag_kg_ppr", "kag_pro_full"]

_JUDGE_SYSTEM = (
    "你是 K-12 学科阅卷老师。给定题目、参考答案和模型答案，判断模型答案是否正确。"
    "只输出一个标签：正确 / 部分正确 / 错误 / 拒答。\n"
    "正确=核心结论与参考答案一致；部分正确=方向对但缺关键步骤或数值；"
    "错误=结论错误或答非所问；拒答=模型明确表示教材/资料中没有相关信息、无法回答。"
)

_REFUSAL_PATTERNS = re.compile(
    r"(教材(中|里)?(未|没有)(提及|覆盖|涉及)|资料(中|里)?(未|没有)|无法(回答|确定|判断)|"
    r"没有(相关|足够)(信息|资料)|超出(了)?(教材|范围)|未收录|建议(咨询|查阅))"
)

_PUNCT = re.compile(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()\[\]【】]")


def normalize(text: str) -> str:
    text = _PUNCT.sub("", (text or "").lower())
    return text.replace("$", "").replace("\\", "")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 1)


class Judge:
    """独立 LLM 判官（与生成模型同系列，但独立 prompt、独立调用）。"""

    def __init__(self, model: str = "deepseek-chat"):
        self._gen = Generator(model=model)
        self.calls = 0
        self.tokens_out = 0

    def label(self, question: str, reference: str, prediction: str) -> str:
        user = (
            f"题目：{question}\n参考答案：{reference or '（教材未覆盖，应拒答）'}\n"
            f"模型答案：{prediction[:1200]}\n请输出标签。"
        )
        try:
            raw = self._gen.call(_JUDGE_SYSTEM, user, temperature=0.0, max_tokens=16)
        except Exception:  # noqa: BLE001 - 判官失败按错误计，不中断跑批
            return "错误"
        self.calls += 1
        self.tokens_out += len(raw) / 1.5
        text = raw.strip()
        if "拒答" in text:
            return "拒答"
        if "部分" in text:
            return "部分正确"
        if "正确" in text:
            return "正确"
        if "错" in text:
            return "错误"
        return "错误"


class Runner:
    def __init__(self, model: str, workers: int):
        self.store = VectorStore()
        self.generator = Generator(model=model)
        self.model = model
        self.workers = workers
        self.embedder = Embedder()
        self.judge = Judge(model="deepseek-chat")

        self.dense_only = HybridRetriever(
            vector_store=self.store, top_k=5, threshold=0.0, mode="dense_only",
        )
        self.dense_lexical = Retriever(vector_store=self.store, top_k=5, threshold=0.0)
        kg = EntityExtractor.build_default_kg()
        self.kg_ppr = KGRetriever(
            kg=kg, vector_store=self.store, use_ppr=True, graph_boost=0.08,
            base_retriever=self.dense_lexical,
        )
        self.verifier = FactualVerifier(
            vector_store=self.store,
            generator=self.generator,
            judge_model="deepseek-chat",
        )
        self._lock = threading.Lock()

    # === 4 组回答 ===
    def answer(self, variant: str, question: str) -> tuple[str, dict | None]:
        if variant == "pure_llm":
            return self.generator.generate(question, []), None

        if variant == "naive_rag":
            hits = self.dense_only.retrieve(question)
            return self.generator.generate(question, hits), None

        hits = self.kg_ppr.retrieve(question, top_k=5, threshold=0.0)
        answer = self.generator.generate(question, hits)
        if variant == "rag_kg_ppr":
            return answer, None

        verification = self.verifier.verify(question, answer)
        if verification.get("verdict") == "LOW":
            unsupported = (verification.get("unsupported") or []) + (
                verification.get("contradicted") or []
            )
            if unsupported:
                revised = self.generator.revise(question, hits, unsupported, answer)
                if revised and revised.strip():
                    answer = revised.strip()
                    new_v = self.verifier.verify(question, answer)
                    new_v["revised"] = True
                    new_v["previous_faith_score"] = verification.get("faith_score")
                    verification = new_v
        return answer, verification

    def score_cosine(self, prediction: str, reference: str) -> float:
        if not prediction or not reference:
            return 0.0
        a = self.embedder.embed(prediction[:600])
        b = self.embedder.embed(reference[:600])
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        return round(dot / (na * nb + 1e-9), 4)

    def run_one(self, variant: str, item: dict) -> dict:
        q = item["question"]
        t0 = time.perf_counter()
        answer, verification = self.answer(variant, q)
        latency = round((time.perf_counter() - t0) * 1000, 1)

        record = {
            "variant": variant,
            "id": item["id"],
            "subject": item.get("subject"),
            "question": q,
            "reference": item.get("answer", ""),
            "prediction": answer,
            "latency_ms": latency,
            "is_unanswerable": bool(item.get("is_unanswerable")),
            "model": self.model,
        }
        if not record["is_unanswerable"]:
            refs = [item.get("answer", "")] + list(item.get("acceptable_answers") or [])
            pred_norm = normalize(answer)
            record["exact_match"] = any(pred_norm == normalize(r) for r in refs if normalize(r))
            record["contains_match"] = any(
                normalize(r) and normalize(r) in pred_norm for r in refs
            )
            record["cosine"] = self.score_cosine(answer, item.get("answer", ""))
            record["judge_label"] = self.judge.label(q, item.get("answer", ""), answer)
            record["judge_score"] = {"正确": 1.0, "部分正确": 0.5}.get(record["judge_label"], 0.0)
            if verification:
                record["faith_score"] = verification.get("faith_score")
                record["verdict"] = verification.get("verdict")
                record["total_claims"] = verification.get("total_claims")
            else:
                v = self.verifier.verify(q, answer)
                record["faith_score"] = v.get("faith_score")
                record["verdict"] = v.get("verdict")
                record["total_claims"] = v.get("total_claims")
        else:
            refused = bool(_REFUSAL_PATTERNS.search(answer or ""))
            label = self.judge.label(q, "", answer)
            record["judge_label"] = label
            record["refused"] = refused or label == "拒答"
        return record


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["variant"], rec["id"]))
    return done


def aggregate(records: list[dict]) -> dict:
    result: dict = {}
    for variant in VARIANTS:
        rows = [r for r in records if r["variant"] == variant]
        ans_rows = [r for r in rows if not r["is_unanswerable"]]
        un_rows = [r for r in rows if r["is_unanswerable"]]
        lat = [r["latency_ms"] for r in rows]
        faith = [r["faith_score"] for r in ans_rows if r.get("faith_score") is not None]
        result[variant] = {
            "n_answerable": len(ans_rows),
            "n_unanswerable": len(un_rows),
            "exact_match": round(statistics.fmean([1.0 if r["exact_match"] else 0.0 for r in ans_rows]), 4) if ans_rows else 0.0,
            "contains_match": round(statistics.fmean([1.0 if r["contains_match"] else 0.0 for r in ans_rows]), 4) if ans_rows else 0.0,
            "cosine": round(statistics.fmean([r["cosine"] for r in ans_rows]), 4) if ans_rows else 0.0,
            "judge_accuracy": round(statistics.fmean([r["judge_score"] for r in ans_rows]), 4) if ans_rows else 0.0,
            "faith_score": round(statistics.fmean(faith), 4) if faith else 0.0,
            "refusal_rate": round(statistics.fmean([1.0 if r["refused"] else 0.0 for r in un_rows]), 4) if un_rows else 0.0,
            "p50_ms": percentile(lat, 50),
            "p95_ms": percentile(lat, 95),
        }
    return result


def paired_tests(records: list[dict]) -> dict:
    from scipy import stats

    by = {}
    for r in records:
        if r["is_unanswerable"]:
            continue
        by.setdefault(r["variant"], {})[r["id"]] = r
    out = {}
    for base in ("pure_llm", "naive_rag"):
        a = by.get("kag_pro_full", {})
        b = by.get(base, {})
        ids = sorted(set(a) & set(b))
        for metric in ("judge_score", "cosine", "faith_score"):
            x = [a[i][metric] for i in ids]
            y = [b[i][metric] for i in ids]
            diffs = [i - j for i, j in zip(x, y)]
            sd = statistics.pstdev(diffs)
            d = round(statistics.fmean(diffs) / sd, 3) if sd > 1e-9 else 0.0
            entry = {"n_pairs": len(ids), "mean_diff": round(statistics.fmean(diffs), 4), "cohen_d": d}
            if len(set(diffs)) > 1:
                entry["ttest_p"] = round(float(stats.ttest_rel(x, y).pvalue), 12)
                entry["wilcoxon_p"] = round(float(stats.wilcoxon(x, y).pvalue), 12)
            else:
                entry["ttest_p"] = None
                entry["wilcoxon_p"] = None
                entry["note"] = "all differences identical (zero variance)"
            out[f"kag_pro_full_vs_{base}::{metric}"] = entry
    return out


def bad_cases(records: list[dict], limit: int = 8) -> list[dict]:
    rows = [
        r for r in records
        if r["variant"] == "kag_pro_full" and not r["is_unanswerable"]
        and (r.get("judge_score", 1.0) < 1.0 or r.get("verdict") == "LOW")
    ]
    rows.sort(key=lambda r: (r.get("judge_score", 1.0), r.get("cosine", 1.0)))
    picked = []
    for r in rows[:limit]:
        picked.append({
            "id": r["id"],
            "subject": r["subject"],
            "question": r["question"],
            "prediction": (r["prediction"] or "")[:500],
            "reference": r["reference"],
            "judge_label": r.get("judge_label"),
            "faith_score": r.get("faith_score"),
            "verdict": r.get("verdict"),
            "cosine": r.get("cosine"),
            "cause": _failure_cause(r),
        })
    return picked


def _failure_cause(record: dict) -> str:
    if record.get("judge_label") == "拒答":
        return "过度拒答：检索到弱相关证据后仍判为无资料"
    if (record.get("faith_score") or 1.0) < 0.5:
        return "幻觉/证据不足：答案多条论断未被教材证据支持"
    if (record.get("cosine") or 1.0) < 0.6:
        return "答非所问：检索命中偏题或生成跑偏"
    return "细节偏差：结论方向对但数值/步骤不全"


def main() -> int:
    parser = argparse.ArgumentParser(description="端到端 4 组消融")
    parser.add_argument("--dataset", default="benchmarks/datasets/k12_eval_v2.jsonl")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用）")
    parser.add_argument("--records", default="benchmarks/results/stage_c_records.jsonl")
    parser.add_argument("--output", default="benchmarks/results/stage_c_ablation.json")
    parser.add_argument("--bad-cases", default="benchmarks/results/bad_cases.md")
    args = parser.parse_args()

    items = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]

    records_path = Path(args.records)
    records_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(records_path)

    tasks = [(v, it) for v in VARIANTS for it in items if (v, it["id"]) not in done]
    print(f"total_tasks={len(VARIANTS) * len(items)} pending={len(tasks)} (resume from {len(done)} done)")

    runner = Runner(args.model, args.workers)
    lock = threading.Lock()
    t_start = time.perf_counter()
    completed = 0

    def work(task):
        nonlocal completed
        variant, item = task
        rec = runner.run_one(variant, item)
        with lock:
            with records_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed += 1
            if completed % 20 == 0:
                print(f"  {completed}/{len(tasks)} done, {round(time.perf_counter() - t_start, 1)}s", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, tasks))

    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if r["id"] in {i["id"] for i in items}]

    summary = aggregate(records)
    tests = paired_tests(records)
    cases = bad_cases(records)
    elapsed = round(time.perf_counter() - t_start, 1)

    report = {
        "model": args.model,
        "judge_model": "deepseek-chat",
        "dataset": args.dataset,
        "n_items": len(items),
        "variants": summary,
        "paired_tests": tests,
        "bad_cases": cases,
        "runtime_s": elapsed,
        "approx_generation_tokens_out": round(sum(len(r.get("prediction") or "") for r in records) / 1.5),
        "judge_calls": runner.judge.calls,
        "judge_tokens_out_approx": round(runner.judge.tokens_out),
    }
    out = Path(args.output)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# kag_pro_full Bad Cases", ""]
    for i, c in enumerate(cases, 1):
        lines += [
            f"## {i}. {c['id']}（{c['subject']}）",
            f"- 题干：{c['question']}",
            f"- 预测：{c['prediction']}",
            f"- 参考答案：{c['reference']}",
            f"- 判官：{c['judge_label']}；faith={c['faith_score']}；verdict={c['verdict']}；cosine={c['cosine']}",
            f"- 归因：{c['cause']}",
            "",
        ]
    Path(args.bad_cases).write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(tests, ensure_ascii=False, indent=2))
    print(f"runtime={elapsed}s saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
