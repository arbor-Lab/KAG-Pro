#!/usr/bin/env python3
"""Offline retrieval benchmark (zero LLM API cost): clean ablation with cold-cache latency isolation.

Compares 5 variants under identical cold-cache conditions (embedder LRU cleared before each variant):
  1. dense_only          - Pure dense vector similarity (true baseline)
  2. dense_lexical       - Legacy dense + jieba lexical overlap
  3. bm25_dense_rrf      - Corpus-wide BM25 + Dense vector fused via RRF
  4. hybrid_rerank       - BM25 + Dense RRF Top-20 + Cross-Encoder Rerank Top-K (if model cached)
  5. kg_enhanced         - Current KG-enhanced retriever
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from kag_pro.core.bm25_index import BM25Index
from kag_pro.core.hybrid_retriever import HybridRetriever
from kag_pro.core.reranker import CrossEncoderReranker
from kag_pro.core.retriever import Retriever
from kag_pro.core.vector_store import VectorStore
from kag_pro.evaluation.metrics import RetrievalMetrics
from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.graph import KnowledgeGraph
from kag_pro.kg.kg_retriever import KGRetriever


def load_eval_jsonl(path: str | Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_retrieval_benchmark(
    dataset_path: str = "benchmarks/datasets/k12_eval_v2.jsonl",
    top_k: int = 5,
    candidate_k: int = 20,
    reranker_model: str | None = None,
    kg_auto_path: str | None = "data/kg_pilot_4subj.json",
    kg_merged_path: str | None = None,
    output_path: str = "benchmarks/results/retrieval_hybrid_ablation.json",
    variants: list[str] | None = None,
    kg_extra_specs: list[str] | None = None,
) -> dict:
    items = load_eval_jsonl(dataset_path)
    answerable = [item for item in items if not item.get("is_unanswerable", False)]

    store = VectorStore()
    if store.count() == 0:
        raise RuntimeError("VectorStore is empty. Please index textbooks before running retrieval benchmark.")

    # Pre-build BM25 index once (fair: in production BM25 index is built once at startup, not per query)
    t_bm25 = time.perf_counter()
    all_docs = store.get_all_documents()
    shared_bm25 = BM25Index(all_docs)
    bm25_build_ms = round((time.perf_counter() - t_bm25) * 1000.0, 1)
    print(f"Built BM25 index over {shared_bm25.size} chunks in {bm25_build_ms} ms")

    dense_only = HybridRetriever(vector_store=store, top_k=top_k, threshold=0.0, mode="dense_only")
    dense_lexical = Retriever(vector_store=store, top_k=top_k, threshold=0.0)
    bm25_dense_rrf = HybridRetriever(
        vector_store=store,
        top_k=top_k,
        threshold=0.0,
        mode="bm25_dense_rrf",
        candidate_k=candidate_k,
        bm25_index=shared_bm25,
    )

    reranker = CrossEncoderReranker(model_name=reranker_model, local_files_only=True)
    reranker_ready = reranker.is_available()
    hybrid_rerank = HybridRetriever(
        vector_store=store,
        top_k=top_k,
        threshold=0.0,
        mode="hybrid_rerank",
        candidate_k=candidate_k,
        bm25_index=shared_bm25,
        reranker=reranker,
    )

    conditional_rerank = HybridRetriever(
        vector_store=store,
        top_k=top_k,
        threshold=0.0,
        mode="conditional_rerank",
        candidate_k=candidate_k,
        bm25_index=shared_bm25,
        reranker=reranker,
    )

    kg = EntityExtractor.build_default_kg()
    kg_legacy = KGRetriever(kg=kg, vector_store=store, use_ppr=False)
    kg_ppr = KGRetriever(
        kg=kg,
        vector_store=store,
        use_ppr=True,
        graph_boost=0.08,
        base_retriever=dense_lexical,
    )

    retrievers: list[tuple[str, object]] = [
        ("dense_only", lambda q: dense_only.retrieve(q)),
        ("dense_lexical", lambda q: dense_lexical.retrieve(q)),
        ("bm25_dense_rrf", lambda q: bm25_dense_rrf.retrieve(q)),
    ]
    if reranker_ready:
        retrievers.append(("conditional_rerank", lambda q: conditional_rerank.retrieve(q)))
        retrievers.append(("hybrid_rerank", lambda q: hybrid_rerank.retrieve(q)))
    else:
        print(
            f"[SKIP hybrid_rerank/conditional_rerank] Local Cross-Encoder '{reranker.model_name}' not found "
            f"in HuggingFace cache. Download it once to enable rerank benchmarking."
        )
    retrievers.append(("kg_1hop_additive", lambda q: kg_legacy.retrieve(q, top_k=top_k, threshold=0.0)))
    retrievers.append(("kg_ppr_lexical", lambda q: kg_ppr.retrieve(q, top_k=top_k, threshold=0.0)))

    kg_merged_stats = None
    if kg_merged_path and Path(kg_merged_path).exists():
        try:
            kg_merged = KnowledgeGraph.load(kg_merged_path)
            kg_ppr_merged = KGRetriever(
                kg=kg_merged,
                vector_store=store,
                use_ppr=True,
                graph_boost=0.08,
                base_retriever=dense_lexical,
            )
            retrievers.append(("kg_ppr_auto_merged", lambda q: kg_ppr_merged.retrieve(q, top_k=top_k, threshold=0.0)))
            kg_merged_stats = {
                "path": str(kg_merged_path),
                "entities": kg_merged.entity_count(),
                "relations": kg_merged.relation_count(),
            }
            print(f"Loaded consolidated KG: {kg_merged.entity_count()} entities / "
                  f"{kg_merged.relation_count()} relations from {kg_merged_path}")
        except Exception as exc:  # noqa: BLE001 - benchmark must not die on a bad graph file
            print(f"[SKIP kg_ppr_auto_merged] Failed to load {kg_merged_path}: {exc}")
    else:
        print(f"[SKIP kg_ppr_auto_merged] No consolidated graph at {kg_merged_path}")

    kg_auto_stats = None
    if kg_auto_path and Path(kg_auto_path).exists():
        try:
            kg_auto = KnowledgeGraph.load(kg_auto_path)
            kg_ppr_auto = KGRetriever(
                kg=kg_auto,
                vector_store=store,
                use_ppr=True,
                graph_boost=0.08,
                base_retriever=dense_lexical,
            )
            retrievers.append(("kg_ppr_auto", lambda q: kg_ppr_auto.retrieve(q, top_k=top_k, threshold=0.0)))
            kg_auto_stats = {
                "path": str(kg_auto_path),
                "entities": kg_auto.entity_count(),
                "relations": kg_auto.relation_count(),
            }
            print(f"Loaded auto-extracted KG: {kg_auto.entity_count()} entities / "
                  f"{kg_auto.relation_count()} relations from {kg_auto_path}")
        except Exception as exc:  # noqa: BLE001 - benchmark must not die on a bad graph file
            print(f"[SKIP kg_ppr_auto] Failed to load {kg_auto_path}: {exc}")
    else:
        print(f"[SKIP kg_ppr_auto] No auto-extracted graph at {kg_auto_path}")

    kg_extra_stats: dict[str, dict] = {}
    for spec in kg_extra_specs or []:
        # Format: label=path or label=path@related_to_weight
        if "=" not in spec:
            print(f"[SKIP kg_extra] Invalid spec (expected label=path[@rel_weight]): {spec}")
            continue
        label, path_part = spec.split("=", 1)
        rel_weights = None
        if "@" in path_part:
            path_str, weight_str = path_part.rsplit("@", 1)
            rel_weights = {"related_to": float(weight_str)}
        else:
            path_str = path_part
        if not Path(path_str).exists():
            print(f"[SKIP {label}] No graph file at {path_str}")
            continue
        try:
            kg_extra = KnowledgeGraph.load(path_str)
            kg_ppr_extra = KGRetriever(
                kg=kg_extra,
                vector_store=store,
                use_ppr=True,
                graph_boost=0.08,
                base_retriever=dense_lexical,
                relation_weights=rel_weights,
            )
            retrievers.append((label, lambda q, r=kg_ppr_extra: r.retrieve(q, top_k=top_k, threshold=0.0)))
            kg_extra_stats[label] = {
                "path": str(path_str),
                "entities": kg_extra.entity_count(),
                "relations": kg_extra.relation_count(),
                "relation_weights": rel_weights,
            }
            print(
                f"Loaded extra KG [{label}]: {kg_extra.entity_count()} entities / "
                f"{kg_extra.relation_count()} relations from {path_str}"
                + (f" (relation_weights={rel_weights})" if rel_weights else "")
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[SKIP {label}] Failed to load {path_str}: {exc}")

    report: dict = {
        "timestamp": datetime.now().isoformat(),
        "dataset": str(dataset_path),
        "total_items": len(items),
        "evaluated_answerable": len(answerable),
        "top_k": top_k,
        "candidate_k": candidate_k,
        "vector_store_chunks": store.count(),
        "bm25_build_ms": bm25_build_ms,
        "reranker_model": reranker.model_name if reranker_ready else None,
        "cold_cache_isolated": True,
        "kg_auto": kg_auto_stats,
        "kg_merged": kg_merged_stats,
        "kg_extra": kg_extra_stats or None,
        "variants": {},
    }

    if variants:
        wanted = set(variants)
        retrievers = [(name, fn) for name, fn in retrievers if name in wanted]
        print(f"Selected variants: {[name for name, _ in retrievers]}")

    for name, fn in retrievers:
        # Critical: clear embedder LRU cache before EVERY variant for apples-to-apples latency
        store.clear_embedder_cache()

        records = []
        rerank_triggers = 0
        for item in answerable:
            t0 = time.perf_counter()
            hits = fn(item["question"])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if name == "conditional_rerank" and conditional_rerank.last_timings_ms.get("rerank_triggered"):
                rerank_triggers += 1
            records.append(
                {
                    "id": item["id"],
                    "subject": item["subject"],
                    "hits": hits,
                    "expected_keywords": item.get("expected_keywords", []),
                    "latency_ms": round(latency_ms, 3),
                }
            )
        metrics = RetrievalMetrics.evaluate_batch(records, k=top_k)
        if name == "conditional_rerank":
            metrics["rerank_trigger_rate"] = round(rerank_triggers / max(len(answerable), 1), 4)
        report["variants"][name] = metrics
        extra = f" | trigger={rerank_triggers}/{len(answerable)}" if name == "conditional_rerank" else ""
        print(
            f"[{name:<18}] Recall@{top_k}={metrics[f'recall@{top_k}']:.4f} | "
            f"MRR@{top_k}={metrics[f'mrr@{top_k}']:.4f} | "
            f"NDCG@{top_k}={metrics[f'ndcg@{top_k}']:.4f} | "
            f"P50={metrics.get('p50_latency_ms', 0):6.1f}ms | P95={metrics.get('p95_latency_ms', 0):6.1f}ms{extra}"
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved offline retrieval benchmark to: {out_file}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KAG-Pro 离线检索消融基准测试（零 LLM API 消耗，冷缓存隔离）")
    parser.add_argument("--dataset", default="benchmarks/datasets/k12_eval_v2.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument("--kg-auto", default="data/kg_pilot_4subj.json")
    parser.add_argument("--kg-merged", default="data/kg_pilot_4subj_merged_088.json")
    parser.add_argument("--output", default="benchmarks/results/retrieval_hybrid_ablation.json")
    parser.add_argument(
        "--variants", nargs="*", default=None,
        help="只跑指定变体，如 --variants dense_only dense_lexical kg_ppr_lexical",
    )
    parser.add_argument(
        "--kg-extra", nargs="*", default=None,
        help="额外加载 KG+PPR 变体，格式 label=path 或 label=path@related_to_weight",
    )
    args = parser.parse_args()
    run_retrieval_benchmark(
        dataset_path=args.dataset,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        reranker_model=args.reranker_model,
        kg_auto_path=args.kg_auto,
        kg_merged_path=args.kg_merged,
        output_path=args.output,
        variants=args.variants,
        kg_extra_specs=args.kg_extra,
    )
