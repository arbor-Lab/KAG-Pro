"""Offline unit tests for BM25Index, RRF fusion, CrossEncoderReranker, and HybridRetriever."""

import pytest

from kag_pro.core.bm25_index import BM25Index, tokenize_k12
from kag_pro.core.hybrid_retriever import HybridRetriever, rrf_fuse
from kag_pro.core.reranker import CrossEncoderReranker


class _FakeStore:
    """In-memory fake VectorStore for deterministic offline testing."""

    def __init__(self, docs: list[dict], dense_order: list[tuple[str, float]]):
        self._docs = docs
        self._by_id = {d["id"]: d for d in docs}
        self._dense_order = dense_order
        self.cache_cleared = 0

    def count(self) -> int:
        return len(self._docs)

    def get_all_documents(self) -> list[dict]:
        return list(self._docs)

    def clear_embedder_cache(self) -> None:
        self.cache_cleared += 1

    def search(self, query: str, top_k: int = 5, threshold: float = 0.0, stage_filter=None, subject_filter=None):
        hits = []
        for doc_id, score in self._dense_order:
            if score < threshold:
                continue
            doc = self._by_id[doc_id]
            hits.append({
                "id": doc["id"],
                "text": doc["text"],
                "metadata": doc.get("metadata", {}),
                "score": score,
            })
        return hits[:top_k]


def _sample_corpus() -> list[dict]:
    return [
        {
            "id": "d1",
            "text": "平行线的性质：两直线平行，同位角相等，内错角相等。",
            "metadata": {"source": "math_parallel.txt", "subject": "math", "stage": "junior"},
        },
        {
            "id": "d2",
            "text": "韦达定理指出一元二次方程 ax^2+bx+c=0 的两根之和 x1+x2=-b/a，两根之积 x1*x2=c/a。",
            "metadata": {"source": "math_vieta.txt", "subject": "math", "stage": "junior"},
        },
        {
            "id": "d3",
            "text": "欧姆定律公式 I=U/R 描述了导体中电流与电压成正比、与电阻成反比。",
            "metadata": {"source": "phys_ohm.txt", "subject": "physics", "stage": "junior"},
        },
        {
            "id": "d4",
            "text": "植物叶绿体在光照下进行光合作用，将二氧化碳和水转化为有机物和氧气。",
            "metadata": {"source": "bio_photo.txt", "subject": "biology", "stage": "junior"},
        },
    ]


def test_k12_tokenizer_preserves_domain_terms():
    tokens = tokenize_k12("请解释一下韦达定理和勾股定理是什么？")
    assert "韦达定理" in tokens
    assert "勾股定理" in tokens
    assert "什么" not in tokens


def test_bm25_rescues_exact_term_missed_by_dense():
    docs = _sample_corpus()
    # Dense retrieval completely misses d2 (returns only d1 and d4)
    store = _FakeStore(docs, dense_order=[("d1", 0.85), ("d4", 0.72)])

    dense_only = HybridRetriever(vector_store=store, top_k=2, threshold=0.0, mode="dense_only")
    dense_ids = [h["id"] for h in dense_only.retrieve("韦达定理 两根之和")]
    assert "d2" not in dense_ids

    hybrid_rrf = HybridRetriever(vector_store=store, top_k=2, threshold=0.0, mode="bm25_dense_rrf", candidate_k=4)
    rrf_hits = hybrid_rrf.retrieve("韦达定理 两根之和")
    rrf_ids = [h["id"] for h in rrf_hits]
    assert "d2" in rrf_ids
    assert hybrid_rrf.last_timings_ms["total_ms"] >= 0.0


def test_rrf_fuse_ranks_dual_hit_highest():
    dense = [
        {"id": "a", "text": "doc a", "score": 0.9},
        {"id": "b", "text": "doc b", "score": 0.8},
    ]
    bm25 = [
        {"id": "b", "text": "doc b", "bm25_score": 8.5, "score": 8.5},
        {"id": "c", "text": "doc c", "bm25_score": 7.0, "score": 7.0},
    ]
    fused = rrf_fuse(dense, bm25, k=60)
    # 'b' appears in both lists (rank 2 dense + rank 1 bm25) -> highest RRF score
    assert fused[0]["id"] == "b"
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["bm25_rank"] == 1


def test_cross_encoder_reranker_reorders_and_calibrates_sigmoid():
    def fake_cross_encoder(pairs: list[tuple[str, str]]) -> list[float]:
        return [3.0 if "欧姆定律" in passage else -2.0 for _, passage in pairs]

    reranker = CrossEncoderReranker(score_fn=fake_cross_encoder)
    assert reranker.is_available() is True

    candidates = [
        {"id": "d1", "text": "平行线的性质", "score": 0.9},
        {"id": "d3", "text": "欧姆定律公式 I=U/R", "score": 0.4},
    ]
    ranked = reranker.rerank("欧姆定律是什么", candidates, top_k=2)
    assert ranked[0]["id"] == "d3"
    assert 0.9 < ranked[0]["rerank_score"] < 1.0
    assert 0.0 < ranked[1]["rerank_score"] < 0.2


def test_hybrid_rerank_end_to_end_with_mock_reranker():
    docs = _sample_corpus()
    store = _FakeStore(docs, dense_order=[("d1", 0.88), ("d3", 0.70), ("d2", 0.65)])

    def fake_ce(pairs: list[tuple[str, str]]) -> list[float]:
        return [4.0 if "韦达定理" in text else 0.0 for _, text in pairs]

    retriever = HybridRetriever(
        vector_store=store,
        top_k=2,
        threshold=0.0,
        mode="hybrid_rerank",
        candidate_k=4,
        reranker=CrossEncoderReranker(score_fn=fake_ce),
    )
    results = retriever.retrieve("韦达定理公式")
    assert len(results) == 2
    assert results[0]["id"] == "d2"
    assert retriever.last_timings_ms["rerank_ms"] >= 0.0


def test_bm25_index_subject_boost_and_invalid_mode():
    bm25 = BM25Index(_sample_corpus())
    hits = bm25.search("欧姆定律", top_k=2, subject_filter="physics")
    assert hits and hits[0]["id"] == "d3"

    store = _FakeStore(_sample_corpus(), dense_order=[])
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        HybridRetriever(vector_store=store, mode="invalid_mode")


def test_conditional_rerank_skips_high_confidence_and_triggers_low_confidence():
    docs = _sample_corpus()
    ce_calls = {"count": 0}

    def counting_ce(pairs: list[tuple[str, str]]) -> list[float]:
        ce_calls["count"] += 1
        return [4.0 if "韦达定理" in text else -1.0 for _, text in pairs]

    reranker = CrossEncoderReranker(score_fn=counting_ce)

    # High-confidence dense top1 (0.85 >= 0.65) -> must skip Cross-Encoder
    high_conf_store = _FakeStore(docs, dense_order=[("d2", 0.85), ("d1", 0.60)])
    r_high = HybridRetriever(
        vector_store=high_conf_store,
        top_k=2,
        threshold=0.0,
        mode="conditional_rerank",
        rerank_trigger_threshold=0.65,
        reranker=reranker,
    )
    hits_high = r_high.retrieve("韦达定理 两根之和")
    assert hits_high[0]["id"] == "d2"
    assert r_high.last_timings_ms["rerank_triggered"] is False
    assert ce_calls["count"] == 0

    # Low-confidence dense top1 (0.52 < 0.65) -> must trigger Cross-Encoder rescue
    low_conf_store = _FakeStore(docs, dense_order=[("d1", 0.52), ("d2", 0.48)])
    r_low = HybridRetriever(
        vector_store=low_conf_store,
        top_k=2,
        threshold=0.0,
        mode="conditional_rerank",
        rerank_trigger_threshold=0.65,
        reranker=reranker,
    )
    hits_low = r_low.retrieve("韦达定理 两根之和")
    assert hits_low[0]["id"] == "d2"
    assert r_low.last_timings_ms["rerank_triggered"] is True
    assert ce_calls["count"] == 1
