"""True Hybrid Retrieval: Dense Vector + Corpus-wide BM25 + RRF / Score Fusion + Conditional Rerank."""

import hashlib
import time

from kag_pro.core.bm25_index import BM25Index
from kag_pro.core.reranker import CrossEncoderReranker
from kag_pro.core.retriever import Retriever, _content_terms
from kag_pro.core.vector_store import VectorStore
from kag_pro.utils.config import get_config


def _doc_key(hit: dict) -> str:
    """Stable deduplication key for a retrieved chunk."""
    doc_id = hit.get("id")
    if doc_id:
        return str(doc_id)
    text = hit.get("text") or ""
    source = str((hit.get("metadata") or {}).get("source", ""))
    return hashlib.md5(f"{source}::{text}".encode()).hexdigest()


def rrf_fuse(
    dense_hits: list[dict],
    bm25_hits: list[dict],
    k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[dict]:
    """Fuse dense and sparse rankings via Reciprocal Rank Fusion (RRF).

    RRF(d) = w_dense / (k + rank_dense(d)) + w_bm25 / (k + rank_bm25(d))
    """
    merged: dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        key = _doc_key(hit)
        entry = merged.setdefault(key, {**hit, "dense_rank": None, "bm25_rank": None, "rrf_score": 0.0})
        entry["dense_rank"] = rank
        entry["vector_score"] = hit.get("score", 0.0)
        entry["rrf_score"] += dense_weight / (k + rank)

    for rank, hit in enumerate(bm25_hits, start=1):
        key = _doc_key(hit)
        if key not in merged:
            merged[key] = {**hit, "dense_rank": None, "bm25_rank": None, "rrf_score": 0.0}
        entry = merged[key]
        entry["bm25_rank"] = rank
        entry["bm25_score"] = hit.get("bm25_score", hit.get("score", 0.0))
        entry["rrf_score"] += bm25_weight / (k + rank)

    max_possible = (dense_weight + bm25_weight) / (k + 1)
    fused: list[dict] = []
    for entry in merged.values():
        norm_score = min(entry["rrf_score"] / max_possible, 1.0) if max_possible > 0 else 0.0
        entry["rrf_score"] = round(entry["rrf_score"], 6)
        entry["score"] = round(max(norm_score, entry.get("vector_score", 0.0) * 0.5), 4)
        fused.append(entry)

    fused.sort(key=lambda h: h["rrf_score"], reverse=True)
    return fused


def score_fuse(
    query: str,
    dense_hits: list[dict],
    bm25_hits: list[dict],
    vector_weight: float = 0.7,
) -> list[dict]:
    """Score-calibrated hybrid fusion preserving dense cosine similarity + BM25 recall rescue.

    Unlike rank-only RRF, this retains calibrated dense scores (which empirically outperform
    RRF on MRR@5 for well-segmented K12 corpora) while still unioning BM25-rescued candidates.
    """
    query_terms = _content_terms(query)
    max_bm25 = max((h.get("bm25_score", h.get("score", 0.0)) for h in bm25_hits), default=0.0)
    merged: dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        key = _doc_key(hit)
        merged[key] = {
            **hit,
            "dense_rank": rank,
            "bm25_rank": None,
            "vector_score": hit.get("score", 0.0),
            "bm25_score": 0.0,
        }

    for rank, hit in enumerate(bm25_hits, start=1):
        key = _doc_key(hit)
        bm25_raw = hit.get("bm25_score", hit.get("score", 0.0))
        if key not in merged:
            merged[key] = {
                **hit,
                "dense_rank": None,
                "bm25_rank": rank,
                "vector_score": 0.0,
                "bm25_score": bm25_raw,
            }
        else:
            merged[key]["bm25_rank"] = rank
            merged[key]["bm25_score"] = bm25_raw

    fused: list[dict] = []
    for entry in merged.values():
        vec_s = float(entry.get("vector_score", 0.0))
        lex_s = Retriever._lexical_score(query_terms, entry.get("text", ""))
        bm25_norm = (float(entry.get("bm25_score", 0.0)) / max_bm25) if max_bm25 > 0 else 0.0
        # Sparse signal combines exact lexical coverage and corpus-normalized BM25
        sparse_s = max(lex_s, bm25_norm)
        if entry["dense_rank"] is not None:
            combined = vector_weight * vec_s + (1.0 - vector_weight) * sparse_s
        else:
            # BM25-only rescued chunk (not in dense top-N): conservative cap so it doesn't
            # displace high-confidence dense hits unless lexical/BM25 match is strong
            combined = (1.0 - vector_weight) * sparse_s + 0.35 * bm25_norm

        entry["lexical_score"] = round(lex_s, 4)
        entry["score"] = round(min(combined, 1.0), 4)
        fused.append(entry)

    fused.sort(key=lambda h: h["score"], reverse=True)
    return fused


class HybridRetriever:
    """Multi-mode retriever supporting clean ablation and confidence-gated reranking.

    Modes:
      - ``dense_only``:         Pure dense vector similarity (ChromaDB)
      - ``bm25_only``:          Pure corpus-wide BM25 sparse retrieval
      - ``bm25_dense_rrf``:     Dense Top-N + BM25 Top-N fused via rank-only RRF
      - ``hybrid_rerank``:      Dense + BM25 → RRF Top-N → unconditional Cross-Encoder Rerank
      - ``conditional_rerank``: Score-calibrated Dense+BM25 fusion; triggers Cross-Encoder ONLY
                                when top-1 dense similarity < ``rerank_trigger_threshold``
    """

    VALID_MODES = ("dense_only", "bm25_only", "bm25_dense_rrf", "hybrid_rerank", "conditional_rerank")

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int | None = None,
        threshold: float | None = None,
        mode: str | None = None,
        rrf_k: int | None = None,
        candidate_k: int | None = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        vector_weight: float | None = None,
        rerank_trigger_threshold: float | None = None,
        bm25_index: BM25Index | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        config = get_config()
        self._store = vector_store
        self._top_k = top_k if top_k is not None else config["retrieval_top_k"]
        self._threshold = threshold if threshold is not None else config["retrieval_threshold"]
        self._mode = mode or config.get("retrieval_mode", "conditional_rerank")
        if self._mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode '{self._mode}'. Must be one of {self.VALID_MODES}.")

        self._rrf_k = rrf_k if rrf_k is not None else config.get("rrf_k", 60)
        self._candidate_k = (
            candidate_k if candidate_k is not None else max(config.get("rerank_candidates", 20), self._top_k)
        )
        self._dense_weight = dense_weight
        self._bm25_weight = bm25_weight
        self._vector_weight = (
            vector_weight if vector_weight is not None else config.get("retrieval_vector_weight", 0.7)
        )
        self._rerank_trigger_threshold = (
            rerank_trigger_threshold
            if rerank_trigger_threshold is not None
            else config.get("rerank_trigger_threshold", 0.65)
        )
        self._bm25 = bm25_index
        self._bm25_doc_count = bm25_index.size if bm25_index is not None else -1
        self._reranker = reranker
        self.last_timings_ms: dict[str, float | bool] = {}

    def _ensure_bm25(self) -> BM25Index:
        current_count = self._store.count()
        if self._bm25 is None or self._bm25_doc_count != current_count:
            docs = self._store.get_all_documents()
            self._bm25 = BM25Index(docs)
            self._bm25_doc_count = current_count
        return self._bm25

    def _get_reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def retrieve(self, query: str, stage: str | None = None, subject: str | None = None) -> list[dict]:
        t_start = time.perf_counter()
        timings: dict[str, float | bool] = {
            "dense_ms": 0.0,
            "bm25_ms": 0.0,
            "rrf_ms": 0.0,
            "rerank_ms": 0.0,
            "rerank_triggered": False,
        }

        if self._mode == "dense_only":
            t0 = time.perf_counter()
            hits = self._store.search(
                query=query,
                top_k=self._top_k,
                threshold=self._threshold,
                stage_filter=stage,
                subject_filter=subject,
            )
            timings["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
            self.last_timings_ms = timings
            return hits[: self._top_k]

        if self._mode == "bm25_only":
            t0 = time.perf_counter()
            bm25 = self._ensure_bm25()
            hits = bm25.search(query=query, top_k=self._top_k, stage_filter=stage, subject_filter=subject)
            timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
            self.last_timings_ms = timings
            return hits[: self._top_k]

        # Step 1: Dense retrieval (Top-candidate_k)
        t0 = time.perf_counter()
        dense_hits = self._store.search(
            query=query,
            top_k=self._candidate_k,
            threshold=0.0,
            stage_filter=stage,
            subject_filter=subject,
        )
        timings["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        # Step 2: Corpus-wide BM25 retrieval (Top-candidate_k)
        t0 = time.perf_counter()
        bm25 = self._ensure_bm25()
        bm25_hits = bm25.search(
            query=query,
            top_k=self._candidate_k,
            stage_filter=stage,
            subject_filter=subject,
        )
        timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        if not dense_hits and not bm25_hits:
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
            self.last_timings_ms = timings
            return []

        # Step 3: Fusion (score-calibrated for conditional_rerank; RRF for bm25_dense_rrf / hybrid_rerank)
        t0 = time.perf_counter()
        if self._mode == "conditional_rerank":
            fused = score_fuse(
                query=query,
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                vector_weight=self._vector_weight,
            )
        else:
            fused = rrf_fuse(
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                k=self._rrf_k,
                dense_weight=self._dense_weight,
                bm25_weight=self._bm25_weight,
            )
        candidates = fused[: self._candidate_k]
        timings["rrf_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        # Step 4: Unconditional or Confidence-Gated Cross-Encoder Reranking
        top1_dense = float(dense_hits[0].get("raw_score", dense_hits[0].get("score", 0.0))) if dense_hits else 0.0
        should_rerank = self._mode == "hybrid_rerank" or (
            self._mode == "conditional_rerank" and top1_dense < self._rerank_trigger_threshold
        )

        if should_rerank:
            reranker = self._get_reranker()
            if reranker.is_available():
                t0 = time.perf_counter()
                results = reranker.rerank(query=query, candidates=candidates, top_k=self._top_k)
                timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                timings["rerank_triggered"] = True
            else:
                results = candidates[: self._top_k]
        else:
            results = candidates[: self._top_k]

        if self._threshold > 0.0:
            results = [h for h in results if h.get("score", 0.0) >= self._threshold]

        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
        self.last_timings_ms = timings
        return results[: self._top_k]

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def top_k(self) -> int:
        return self._top_k

    @property
    def threshold(self) -> float:
        return self._threshold
