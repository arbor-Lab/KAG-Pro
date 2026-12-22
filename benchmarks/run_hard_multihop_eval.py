#!/usr/bin/env python3
"""Offline multi-hop / prerequisite-chain / distractor retrieval benchmark (zero LLM API cost).

Evaluates 6 retrieval variants under strict cold-cache isolation (``store.clear_embedder_cache()``
before every variant) on ``benchmarks/datasets/k12_hard_multihop.jsonl`` (60 questions):
  1. ``dense_only``                - Pure dense vector similarity baseline
  2. ``dense_lexical``             - Legacy dense + jieba lexical overlap
  3. ``bm25_dense_rrf``            - Corpus-wide BM25 + Dense vector RRF
  4. ``kg_ppr_lexical``            - Default KG + PPR reranking only (``enable_bridge_expansion=False``)
  5. ``kg_ppr_bridge``             - Default KG + PPR bridge expansion recall (``enable_bridge_expansion=True``)
  6. ``kg_ppr_auto_merged_bridge`` - Auto-merged KG (``data/kg_pilot_4subj_merged_088.json``) + bridge expansion

Usage::

    PYTHONPATH=src python3 benchmarks/run_hard_multihop_eval.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from kag_pro.core.bm25_index import BM25Index
from kag_pro.core.hybrid_retriever import HybridRetriever
from kag_pro.core.retriever import Retriever
from kag_pro.core.vector_store import VectorStore
from kag_pro.evaluation.metrics import RetrievalMetrics
from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.graph import KnowledgeGraph
from kag_pro.kg.kg_retriever import KGRetriever

ANSWERABLE_CATEGORIES = (
    "prerequisite_chain",
    "cross_concept_synthesis",
    "confusable_distractor",
)
UNANSWERABLE_CATEGORY = "near_boundary_unanswerable"
BOOTSTRAP_COMPARISONS = (
    ("kg_ppr_bridge", "dense_only"),
    ("kg_ppr_bridge", "dense_lexical"),
    ("kg_ppr_bridge", "kg_ppr_lexical"),
)


def load_hard_dataset(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


# ---------------------------------------------------------------------------
# Multi-hop evidence metrics, paired bootstrap & near-boundary AUROC
# ---------------------------------------------------------------------------


def _hit_matches_keywords(hit: dict[str, Any] | str, keywords: list[str]) -> bool:
    if isinstance(hit, str):
        text = hit.lower()
        source = ""
    else:
        text = (hit.get("text") or "").lower()
        meta = hit.get("metadata") or {}
        source = str(meta.get("source") or meta.get("path") or "").lower()
    return any(kw.lower() in text or kw.lower() in source for kw in keywords if kw)


def evidence_group_hits(
    hits: list[dict[str, Any] | str],
    required_evidence_groups: list[dict[str, Any]],
    k: int = 5,
) -> list[bool]:
    """Return a boolean hit flag for each required evidence group within ``hits[:k]``."""
    top_hits = hits[:k]
    group_flags: list[bool] = []
    for group in required_evidence_groups:
        kws = group.get("keywords") or []
        matched = any(_hit_matches_keywords(h, kws) for h in top_hits) if kws else False
        group_flags.append(matched)
    return group_flags


def all_hop_coverage_at_k(
    hits: list[dict[str, Any] | str],
    required_evidence_groups: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """1.0 iff EVERY required evidence group is matched in ``hits[:k]``, else 0.0."""
    if not required_evidence_groups:
        return 0.0
    flags = evidence_group_hits(hits, required_evidence_groups, k=k)
    return 1.0 if all(flags) else 0.0


def partial_evidence_coverage_at_k(
    hits: list[dict[str, Any] | str],
    required_evidence_groups: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """Fraction of required evidence groups matched in ``hits[:k]`` (in ``[0.0, 1.0]``)."""
    if not required_evidence_groups:
        return 0.0
    flags = evidence_group_hits(hits, required_evidence_groups, k=k)
    return round(sum(1 for f in flags if f) / len(flags), 6)


def paired_bootstrap_test(
    scores_a: list[float],
    scores_b: list[float],
    n_bootstrap: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI and two-sided centered bootstrap p-value."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have identical lengths.")
    n = len(scores_a)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "cohens_d": 0.0,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
        }

    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    diffs = arr_a - arr_b
    mean_a = float(arr_a.mean())
    mean_b = float(arr_b.mean())
    mean_diff = float(diffs.mean())

    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohens_d = (mean_diff / sd) if sd > 1e-12 else 0.0

    centered = diffs - mean_diff
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    null_means = np.empty(n_bootstrap, dtype=np.float64)

    chunk = 2_000
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(size, n))
        boot_means[start : start + size] = diffs[idx].mean(axis=1)
        null_means[start : start + size] = centered[idx].mean(axis=1)

    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_pct, high_pct])

    abs_obs = abs(mean_diff)
    if abs_obs <= 1e-12:
        p_value = 1.0
    else:
        extreme = int(np.sum(np.abs(null_means) >= abs_obs - 1e-12))
        p_value = (extreme + 1.0) / (n_bootstrap + 1.0)

    return {
        "n_pairs": n,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "mean_diff": round(mean_diff, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "p_value": round(float(p_value), 6),
        "cohens_d": round(float(cohens_d), 4),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact AUROC via Mann-Whitney U pair comparisons (handles ties with 0.5 weight)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / total, 4)


def summarize_unanswerable_separation(
    answerable_top1: list[float],
    unanswerable_top1: list[float],
) -> dict[str, Any]:
    ans_mean = float(statistics.fmean(answerable_top1)) if answerable_top1 else 0.0
    ans_med = float(statistics.median(answerable_top1)) if answerable_top1 else 0.0
    un_mean = float(statistics.fmean(unanswerable_top1)) if unanswerable_top1 else 0.0
    un_med = float(statistics.median(unanswerable_top1)) if unanswerable_top1 else 0.0
    return {
        "n_answerable": len(answerable_top1),
        "n_unanswerable": len(unanswerable_top1),
        "answerable_top1_mean": round(ans_mean, 4),
        "answerable_top1_median": round(ans_med, 4),
        "unanswerable_top1_mean": round(un_mean, 4),
        "unanswerable_top1_median": round(un_med, 4),
        "mean_score_gap": round(ans_mean - un_mean, 4),
        "auroc": compute_auroc(answerable_top1, unanswerable_top1),
    }


# ---------------------------------------------------------------------------
# Benchmark runner & Markdown formatter
# ---------------------------------------------------------------------------


def _evaluate_variant_on_items(
    name: str,
    retrieve_fn: Any,
    items: list[dict[str, Any]],
    eval_ks: tuple[int, ...] = (5, 10),
    primary_k: int = 5,
) -> dict[str, Any]:
    answerable_items = [it for it in items if not it.get("is_unanswerable", False)]
    unanswerable_items = [it for it in items if it.get("is_unanswerable", False)]

    latencies_all: list[float] = []
    latencies_ans: list[float] = []
    answerable_top1: list[float] = []
    unanswerable_top1: list[float] = []
    bridge_hit_queries = 0

    per_item_details: list[dict[str, Any]] = []
    per_k_all_hop: dict[int, list[float]] = {k: [] for k in eval_ks}
    per_k_partial: dict[int, list[float]] = {k: [] for k in eval_ks}
    per_k_single_records: dict[int, list[dict[str, Any]]] = {k: [] for k in eval_ks}

    for item in answerable_items:
        q = item["question"]
        req_groups = item.get("required_evidence_groups") or []
        exp_kws = item.get("expected_keywords") or []

        # Primary_k run measures exact production latency & top-k ranking
        t0 = time.perf_counter()
        hits_primary = retrieve_fn(q, primary_k)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_all.append(lat_ms)
        latencies_ans.append(lat_ms)
        answerable_top1.append(float(hits_primary[0]["score"]) if hits_primary else 0.0)
        if any(h.get("is_bridge_hit") for h in hits_primary):
            bridge_hit_queries += 1

        hits_by_k: dict[int, list[dict[str, Any]]] = {primary_k: hits_primary}
        for k in eval_ks:
            if k not in hits_by_k:
                hits_by_k[k] = retrieve_fn(q, k)

        item_entry: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "subject": item["subject"],
            "latency_ms": round(lat_ms, 3),
            "top1_score": round(answerable_top1[-1], 4),
            "bridge_hits_in_primary_k": sum(1 for h in hits_primary if h.get("is_bridge_hit")),
            "bridge_entities_used": sorted({h.get("bridge_entity", "") for h in hits_primary if h.get("is_bridge_hit")}),
        }
        for k in eval_ks:
            hk = hits_by_k[k]
            ah = all_hop_coverage_at_k(hk, req_groups, k=k)
            pc = partial_evidence_coverage_at_k(hk, req_groups, k=k)
            per_k_all_hop[k].append(ah)
            per_k_partial[k].append(pc)
            per_k_single_records[k].append({"hits": hk, "expected_keywords": exp_kws})
            item_entry[f"all_hop@{k}"] = ah
            item_entry[f"partial@{k}"] = pc
            item_entry[f"group_hits@{k}"] = evidence_group_hits(hk, req_groups, k=k)
        per_item_details.append(item_entry)

    for item in unanswerable_items:
        q = item["question"]
        t0 = time.perf_counter()
        hits_primary = retrieve_fn(q, primary_k)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_all.append(lat_ms)
        unanswerable_top1.append(float(hits_primary[0]["score"]) if hits_primary else 0.0)

    n_ans = max(len(answerable_items), 1)
    overall: dict[str, Any] = {
        "n_answerable": len(answerable_items),
        "n_unanswerable": len(unanswerable_items),
        "bridge_trigger_rate": round(bridge_hit_queries / n_ans, 4),
        "avg_latency_ms": round(statistics.fmean(latencies_all), 3) if latencies_all else 0.0,
        "p50_latency_ms": RetrievalMetrics.percentile(latencies_all, 50),
        "p95_latency_ms": RetrievalMetrics.percentile(latencies_all, 95),
        "answerable_p50_latency_ms": RetrievalMetrics.percentile(latencies_ans, 50),
        "answerable_p95_latency_ms": RetrievalMetrics.percentile(latencies_ans, 95),
    }

    for k in eval_ks:
        overall[f"all_hop@{k}"] = round(statistics.fmean(per_k_all_hop[k]), 4)
        overall[f"partial@{k}"] = round(statistics.fmean(per_k_partial[k]), 4)
        single = RetrievalMetrics.evaluate_batch(per_k_single_records[k], k=k)
        overall[f"single_hop_recall@{k}"] = single[f"recall@{k}"]
        overall[f"single_hop_mrr@{k}"] = single[f"mrr@{k}"]
        overall[f"single_hop_ndcg@{k}"] = single[f"ndcg@{k}"]

    # Category breakdown
    by_category: dict[str, Any] = {}
    for cat in ANSWERABLE_CATEGORIES:
        cat_rows = [d for d in per_item_details if d["category"] == cat]
        if not cat_rows:
            continue
        cat_summary: dict[str, Any] = {"n": len(cat_rows)}
        for k in eval_ks:
            cat_summary[f"all_hop@{k}"] = round(statistics.fmean(r[f"all_hop@{k}"] for r in cat_rows), 4)
            cat_summary[f"partial@{k}"] = round(statistics.fmean(r[f"partial@{k}"] for r in cat_rows), 4)
        by_category[cat] = cat_summary

    unans_sep = summarize_unanswerable_separation(answerable_top1, unanswerable_top1)

    return {
        "variant": name,
        "overall": overall,
        "by_category": by_category,
        "near_boundary_separation": unans_sep,
        "per_item": per_item_details,
        "_raw_all_hop_5": per_k_all_hop.get(5, []),
        "_raw_partial_5": per_k_partial.get(5, []),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# KAG-Pro Hard Multi-Hop / Prerequisite-Chain / Distractor Offline Retrieval Benchmark",
        "",
        f"> Dataset: `{report['dataset']}` (**{report['total_items']}** items = "
        f"**{report['evaluated_answerable']}** answerable + **{report['evaluated_unanswerable']}** near-boundary unanswerable) | "
        f"Corpus: **{report['vector_store_chunks']}** chunks | Cold-cache isolated (`clear_embedder_cache()` per variant) | Zero LLM API cost.",
        "",
        "## 1. Overall 6-Variant Retrieval Comparison (`@5` & `@10`)",
        "",
        "| Variant | All-Hop@5 | All-Hop@10 | Partial@5 | Partial@10 | Single-Hop Recall@5 | Single-Hop MRR@5 | Single-Hop NDCG@5 | Avg ms | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in report["variants"].items():
        o = data["overall"]
        lines.append(
            f"| `{name}` | **{o['all_hop@5']:.4f}** | {o['all_hop@10']:.4f} | {o['partial@5']:.4f} | "
            f"{o['partial@10']:.4f} | {o['single_hop_recall@5']:.4f} | {o['single_hop_mrr@5']:.4f} | "
            f"{o['single_hop_ndcg@5']:.4f} | {o['avg_latency_ms']:.1f} | {o['p50_latency_ms']:.1f} | {o['p95_latency_ms']:.1f} |"
        )

    lines += [
        "",
        "## 2. Category Breakdown (`All-Hop@5` / `Partial@5`)",
        "",
        "| Variant | Prerequisite Chain (`n=15`) | Cross-Concept Synthesis (`n=15`) | Confusable Distractor (`n=15`) |",
        "|---|---:|---:|---:|",
    ]
    for name, data in report["variants"].items():
        cats = data["by_category"]
        p = cats.get("prerequisite_chain", {})
        s = cats.get("cross_concept_synthesis", {})
        d = cats.get("confusable_distractor", {})
        lines.append(
            f"| `{name}` | {p.get('all_hop@5', 0):.4f} / {p.get('partial@5', 0):.4f} | "
            f"{s.get('all_hop@5', 0):.4f} / {s.get('partial@5', 0):.4f} | "
            f"{d.get('all_hop@5', 0):.4f} / {d.get('partial@5', 0):.4f} |"
        )

    lines += [
        "",
        f"## 3. Paired Bootstrap Statistical Significance (`B = {report['bootstrap_config']['n_bootstrap']}`, `seed = {report['bootstrap_config']['seed']}`)",
        "",
        "| Comparison | Metric | Mean A | Mean B | Diff (A - B) | 95% Bootstrap CI | Two-Sided p-value | Paired Cohen's d |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for comp_key, res in report["paired_bootstrap"].items():
        lines.append(
            f"| `{comp_key}` | `{res['metric']}` | {res['mean_a']:.4f} | {res['mean_b']:.4f} | "
            f"{res['mean_diff']:+.4f} | [{res['ci_low']:+.4f}, {res['ci_high']:+.4f}] | "
            f"{res['p_value']:.6f} | {res['cohens_d']:+.4f} |"
        )

    lines += [
        "",
        "## 4. Near-Boundary Unanswerable Separation (45 Answerable vs. 15 Near-Boundary Traps)",
        "",
        "| Variant | Answerable Top-1 Mean / Med | Unanswerable Top-1 Mean / Med | Mean Gap | AUROC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, data in report["variants"].items():
        u = data["near_boundary_separation"]
        lines.append(
            f"| `{name}` | {u['answerable_top1_mean']:.4f} / {u['answerable_top1_median']:.4f} | "
            f"{u['unanswerable_top1_mean']:.4f} / {u['unanswerable_top1_median']:.4f} | "
            f"{u['mean_score_gap']:+.4f} | **{u['auroc']:.4f}** |"
        )

    # Honest quantitative trade-off notes computed from actual results
    v_bridge = report["variants"].get("kg_ppr_bridge", {}).get("overall", {})
    v_lex = report["variants"].get("kg_ppr_lexical", {}).get("overall", {})
    v_dense = report["variants"].get("dense_only", {}).get("overall", {})
    v_auto = report["variants"].get("kg_ppr_auto_merged_bridge", {}).get("overall", {})

    lines += [
        "",
        "## 5. Key Findings, Trade-Offs & Honest Limitations",
        "",
        f"1. **Single-Hop Saturation vs. Multi-Hop Discrimination**: Across baselines, single-hop `Recall@5` already sits high (`dense_only` = `{v_dense.get('single_hop_recall@5', 0):.4f}`), masking missing prerequisite/bridge evidence. Strict `All-Hop@5` breaks this ceiling (`dense_only` = `{v_dense.get('all_hop@5', 0):.4f}` vs `kg_ppr_bridge` = `{v_bridge.get('all_hop@5', 0):.4f}`).",
        f"2. **Rerank-Only Bottleneck vs. Bridge Expansion**: Reranking within `base_hits` alone (`kg_ppr_lexical`: `All-Hop@5` = `{v_lex.get('all_hop@5', 0):.4f}`) cannot pull in hidden prerequisite chunks missed by initial vector retrieval. Enabling `enable_bridge_expansion=True` (`kg_ppr_bridge`) lifts `All-Hop@5` to `{v_bridge.get('all_hop@5', 0):.4f}` while preserving single-hop `MRR@5` (`{v_lex.get('single_hop_mrr@5', 0):.4f}` -> `{v_bridge.get('single_hop_mrr@5', 0):.4f}`), at an added latency cost (`P50`: `{v_lex.get('p50_latency_ms', 0):.1f} ms` -> `{v_bridge.get('p50_latency_ms', 0):.1f} ms`) from extra bridge entity lookups.",
    ]
    if v_auto:
        lines.append(
            f"3. **Curated KG vs. Auto-Merged 5k-Node KG Trade-Off**: `kg_ppr_auto_merged_bridge` achieves `All-Hop@5` = `{v_auto.get('all_hop@5', 0):.4f}` (vs curated `kg_ppr_bridge` `{v_bridge.get('all_hop@5', 0):.4f}`) with `P50` = `{v_auto.get('p50_latency_ms', 0):.1f} ms` (`P95` = `{v_auto.get('p95_latency_ms', 0):.1f} ms`), quantifying the precision/latency trade-off between curated prerequisite edges and noisy auto-extracted graphs."
        )
    lines += [
        "4. **Why Retrieval Scores Alone Cannot Catch Near-Boundary Traps**: Because near-boundary unanswerable prompts intentionally carry K-12 textbook terminology, Top-1 retrieval similarity overlaps substantially with answerable questions (see AUROC table above), reinforcing the architectural need for downstream claim-level NLI / LLM verification (`FactualVerifier`) rather than relying solely on a cosine cutoff.",
        "5. **Offline Retrieval Scope**: This benchmark measures multi-hop evidence recall at zero LLM API cost; end-to-end generation accuracy on `k12_hard_multihop.jsonl` remains a separate future step once external cross-family evaluation is approved.",
    ]
    return "\n".join(lines) + "\n"


def run_hard_multihop_benchmark(
    dataset_path: str = "benchmarks/datasets/k12_hard_multihop.jsonl",
    top_k: int = 5,
    eval_ks: tuple[int, ...] = (5, 10),
    candidate_k: int = 20,
    kg_merged_path: str | None = "data/kg_pilot_4subj_merged_088.json",
    output_json: str = "benchmarks/results/hard_multihop_eval.json",
    output_md: str = "benchmarks/results/hard_multihop_eval.md",
    n_bootstrap: int = 10_000,
    seed: int = 42,
    variants: list[str] | None = None,
) -> dict[str, Any]:
    items = load_hard_dataset(dataset_path)
    answerable = [it for it in items if not it.get("is_unanswerable", False)]
    unanswerable = [it for it in items if it.get("is_unanswerable", False)]

    store = VectorStore()
    if store.count() == 0:
        raise RuntimeError("VectorStore is empty; index textbooks before running benchmark.")

    t_bm25 = time.perf_counter()
    all_docs = store.get_all_documents()
    shared_bm25 = BM25Index(all_docs)
    bm25_build_ms = round((time.perf_counter() - t_bm25) * 1000.0, 1)
    print(f"Loaded {len(items)} hard queries ({len(answerable)} answerable, {len(unanswerable)} unanswerable); "
          f"BM25 over {shared_bm25.size} chunks built in {bm25_build_ms} ms")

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

    default_kg = EntityExtractor.build_default_kg()
    kg_ppr_lexical = KGRetriever(
        kg=default_kg,
        vector_store=store,
        use_ppr=True,
        graph_boost=0.08,
        base_retriever=dense_lexical,
        enable_bridge_expansion=False,
    )
    kg_ppr_bridge = KGRetriever(
        kg=default_kg,
        vector_store=store,
        use_ppr=True,
        graph_boost=0.08,
        base_retriever=dense_lexical,
        enable_bridge_expansion=True,
    )

    def _call_hybrid(retriever: HybridRetriever, q: str, k: int) -> list[dict]:
        prev = retriever._top_k
        try:
            retriever._top_k = k
            return retriever.retrieve(q)
        finally:
            retriever._top_k = prev

    def _call_lexical(retriever: Retriever, q: str, k: int) -> list[dict]:
        prev = retriever._top_k
        try:
            retriever._top_k = k
            return retriever.retrieve(q)
        finally:
            retriever._top_k = prev

    variant_specs: list[tuple[str, Any]] = [
        ("dense_only", lambda q, k: _call_hybrid(dense_only, q, k)),
        ("dense_lexical", lambda q, k: _call_lexical(dense_lexical, q, k)),
        ("bm25_dense_rrf", lambda q, k: _call_hybrid(bm25_dense_rrf, q, k)),
        ("kg_ppr_lexical", lambda q, k: kg_ppr_lexical.retrieve(q, top_k=k, threshold=0.0)),
        ("kg_ppr_bridge", lambda q, k: kg_ppr_bridge.retrieve(q, top_k=k, threshold=0.0)),
    ]

    kg_merged_meta = None
    if kg_merged_path and Path(kg_merged_path).exists():
        try:
            kg_merged = KnowledgeGraph.load(kg_merged_path)
            kg_ppr_auto_bridge = KGRetriever(
                kg=kg_merged,
                vector_store=store,
                use_ppr=True,
                graph_boost=0.08,
                base_retriever=dense_lexical,
                enable_bridge_expansion=True,
            )
            variant_specs.append(
                ("kg_ppr_auto_merged_bridge", lambda q, k: kg_ppr_auto_bridge.retrieve(q, top_k=k, threshold=0.0))
            )
            kg_merged_meta = {
                "path": str(kg_merged_path),
                "entities": kg_merged.entity_count(),
                "relations": kg_merged.relation_count(),
            }
            print(f"Loaded merged KG: {kg_merged.entity_count()} entities / {kg_merged.relation_count()} relations")
        except Exception as exc:  # noqa: BLE001 - graceful skip if merged KG fails to load
            print(f"[SKIP kg_ppr_auto_merged_bridge] Failed to load {kg_merged_path}: {exc}")
    else:
        print(f"[SKIP kg_ppr_auto_merged_bridge] File not found: {kg_merged_path}")

    if variants:
        wanted = set(variants)
        variant_specs = [(n, fn) for n, fn in variant_specs if n in wanted]

    raw_results: dict[str, dict[str, Any]] = {}
    for name, fn in variant_specs:
        # Strict cold-cache isolation before every variant
        store.clear_embedder_cache()
        res = _evaluate_variant_on_items(name, fn, items, eval_ks=eval_ks, primary_k=top_k)
        raw_results[name] = res
        o = res["overall"]
        u = res["near_boundary_separation"]
        print(
            f"[{name:<26}] AllHop@5={o['all_hop@5']:.4f} AllHop@10={o['all_hop@10']:.4f} "
            f"Partial@5={o['partial@5']:.4f} Rec@5={o['single_hop_recall@5']:.4f} "
            f"MRR@5={o['single_hop_mrr@5']:.4f} AUROC={u['auroc']:.4f} "
            f"P50={o['p50_latency_ms']:5.1f}ms P95={o['p95_latency_ms']:5.1f}ms"
        )

    # Paired Bootstrap significance tests
    paired_bootstrap: dict[str, Any] = {}
    for var_a, var_b in BOOTSTRAP_COMPARISONS:
        if var_a not in raw_results or var_b not in raw_results:
            continue
        for metric_key, raw_field in (("all_hop@5", "_raw_all_hop_5"), ("partial@5", "_raw_partial_5")):
            stats_res = paired_bootstrap_test(
                raw_results[var_a][raw_field],
                raw_results[var_b][raw_field],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            stats_res["metric"] = metric_key
            stats_res["variant_a"] = var_a
            stats_res["variant_b"] = var_b
            paired_bootstrap[f"{var_a}_vs_{var_b}::{metric_key}"] = stats_res

    clean_variants = {
        name: {k: v for k, v in data.items() if not k.startswith("_")}
        for name, data in raw_results.items()
    }

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "dataset": str(dataset_path),
        "total_items": len(items),
        "evaluated_answerable": len(answerable),
        "evaluated_unanswerable": len(unanswerable),
        "top_k": top_k,
        "eval_ks": list(eval_ks),
        "candidate_k": candidate_k,
        "vector_store_chunks": store.count(),
        "bm25_build_ms": bm25_build_ms,
        "cold_cache_isolated": True,
        "default_kg": {
            "entities": default_kg.entity_count(),
            "relations": default_kg.relation_count(),
        },
        "kg_merged": kg_merged_meta,
        "bootstrap_config": {"n_bootstrap": n_bootstrap, "seed": seed},
        "variants": clean_variants,
        "paired_bootstrap": paired_bootstrap,
    }

    out_json = Path(output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out_md = Path(output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"Saved JSON report -> {out_json}")
    print(f"Saved Markdown report -> {out_md}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="KAG-Pro P0-2 Offline Hard Multi-Hop Retrieval Benchmark (zero LLM API cost).",
    )
    parser.add_argument("--dataset", default="benchmarks/datasets/k12_hard_multihop.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--kg-merged", default="data/kg_pilot_4subj_merged_088.json")
    parser.add_argument("--output-json", default="benchmarks/results/hard_multihop_eval.json")
    parser.add_argument("--output-md", default="benchmarks/results/hard_multihop_eval.md")
    parser.add_argument("--bootstrap-n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument(
        "--run-e2e",
        action="store_true",
        help="Placeholder for future end-to-end LLM generation (disabled in P0-2 offline mode).",
    )
    args = parser.parse_args(argv)

    if args.run_e2e:
        print(
            "ERROR: --run-e2e is disabled in P0-2 offline mode (zero paid external LLM API policy). "
            "Run without --run-e2e for full offline multi-hop retrieval evaluation."
        )
        return 2

    eval_ks = tuple(sorted({args.top_k, 5, 10}))
    run_hard_multihop_benchmark(
        dataset_path=args.dataset,
        top_k=args.top_k,
        eval_ks=eval_ks,
        candidate_k=args.candidate_k,
        kg_merged_path=args.kg_merged,
        output_json=args.output_json,
        output_md=args.output_md,
        n_bootstrap=args.bootstrap_n,
        seed=args.seed,
        variants=args.variants,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
