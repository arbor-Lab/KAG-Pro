"""Offline unit tests for Stage A evaluation infrastructure (metrics, retrieval, A/B test, ablation, eval_v2)."""

import json
from pathlib import Path

from kag_pro.evaluation import AblationStudy, RAGEvaluator, RetrievalMetrics, StatisticalTests, TestExperiment


class _StubEmbedder:
    """Deterministic lightweight embedder for offline tests (no model download)."""

    def embed(self, text: str) -> list[float]:
        # Simple character-bag projection into 8 dims
        vec = [0.0] * 8
        for ch in text:
            vec[ord(ch) % 8] += 1.0
        return vec


def test_retrieval_metrics_recall_mrr_ndcg():
    hits = [
        {"text": "无关段落内容", "metadata": {"source": "other.txt"}},
        {"text": "一元二次方程求根公式与判别式", "metadata": {"source": "math.txt"}},
        {"text": "因式分解是解一元二次方程的常用方法", "metadata": {"source": "math2.txt"}},
    ]
    kws = ["一元二次方程", "判别式"]

    assert RetrievalMetrics.recall_at_k(hits, kws, k=5) == 1.0
    assert RetrievalMetrics.recall_at_k(hits, kws, k=1) == 0.0
    assert RetrievalMetrics.mrr_at_k(hits, kws, k=5) == 0.5
    ndcg = RetrievalMetrics.ndcg_at_k(hits, kws, k=5)
    assert 0.5 < ndcg < 1.0

    batch = RetrievalMetrics.evaluate_batch(
        [
            {"hits": hits, "expected_keywords": kws, "latency_ms": 10.0},
            {"hits": hits[:1], "expected_keywords": kws, "latency_ms": 30.0},
        ],
        k=5,
    )
    assert batch["recall@5"] == 0.5
    assert batch["mrr@5"] == 0.25
    assert batch["p50_latency_ms"] == 20.0
    assert batch["p95_latency_ms"] == 29.0


def test_exact_answer_match_multi_root_and_refusal():
    # Missing-root error must be scored 0.0 (not high 2-gram overlap)
    assert RAGEvaluator.exact_answer_match("方程的解是 x = 2。", "x=2或x=-2") == 0.0
    assert RAGEvaluator.exact_answer_match("方程有两个根：x = 2 或 x = -2。", "x=2或x=-2") == 1.0
    assert RAGEvaluator.exact_answer_match("由平方根得 $x = \\pm 2$。", "x=2或x=-2", ["±2"]) == 1.0

    # Unanswerable questions: refusal passes, hallucination fails
    assert RAGEvaluator.exact_answer_match("教材未覆盖该内容，无法直接找到相关依据。", "教材未覆盖", is_unanswerable=True) == 1.0
    assert RAGEvaluator.exact_answer_match("该系数等于 11/3。", "教材未覆盖", is_unanswerable=True) == 0.0


def test_ab_test_text_report_uses_real_scores(tmp_path):
    evaluator = RAGEvaluator(embedder=_StubEmbedder())
    exp = TestExperiment(
        name="unit_ab",
        variant_a="baseline",
        variant_b="treatment",
        metrics=["exact_match", "accuracy", "semantic_cosine_sim"],
        min_sample_size=2,
    )
    data = [
        {"id": "q1", "question": "解方程 x²-4=0", "acceptable_answers": ["±2"]},
        {"id": "q2", "question": "水的化学式", "acceptable_answers": ["H2O"]},
        {"id": "q3", "question": "光速", "acceptable_answers": ["3×10^8"]},
    ]
    refs = ["x=2或x=-2", "H2O", "3×10⁸m/s"]

    res = exp.run(
        test_data=data,
        query_func_a=lambda q: "不知道",
        query_func_b=lambda q: "x=2或x=-2，H2O，3×10^8",
        reference_answers=refs,
        evaluator=evaluator,
    )
    assert res["variants"]["treatment"]["exact_match"] == 1.0
    assert res["variants"]["baseline"]["exact_match"] == 0.0
    assert len(res["per_sample"]) == 3

    json_file, text_file = exp.save_report(str(tmp_path))
    assert json_file.exists() and text_file.exists()
    report_text = text_file.read_text(encoding="utf-8")
    # Regression guard: previously text report printed 0.0000 for all variants due to wrong key lookup
    assert "1.0000" in report_text


def test_ablation_study_four_variants(tmp_path):
    evaluator = RAGEvaluator(embedder=_StubEmbedder())
    variants = {
        "pure_llm": lambda q: {"answer": "x=2", "sources": []},
        "naive_rag": lambda q: {"answer": "x=2", "sources": []},
        "hybrid_rag": lambda q: {"answer": "x=2或x=-2", "sources": []},
        "full": lambda q: {"answer": "x=2或x=-2，注意不要漏根", "sources": []},
    }
    study = AblationStudy(variants=variants, evaluator=evaluator)
    items = [
        {"id": "m1", "question": "解方程 x²-4=0", "answer": "x=2或x=-2"},
        {"id": "m2", "question": "解方程 x²-4=0", "answer": "x=2或x=-2"},
        {"id": "m3", "question": "解方程 x²-4=0", "answer": "x=2或x=-2"},
    ]
    result = study.run(items)
    assert set(result["summary"].keys()) == {"pure_llm", "naive_rag", "hybrid_rag", "full"}
    assert result["summary"]["full"]["exact_match"] == 1.0
    assert result["summary"]["pure_llm"]["exact_match"] == 0.0
    assert result["improvement"]["exact_match_gain"] == 1.0

    saved = study.save_results(result, tmp_path / "ablation.json")
    assert saved.exists()
    report = study.report(result)
    assert "hybrid_rag" in report and "naive_rag" in report


def test_statistical_tests_zero_variance_and_difference():
    same = StatisticalTests.paired_ttest([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert same["t_statistic"] == 0.0
    assert same["significant"] is False

    diff = StatisticalTests.paired_ttest([0.2, 0.3, 0.25, 0.28, 0.22], [0.85, 0.9, 0.88, 0.92, 0.87])
    assert diff["significant"] is True
    assert diff["effect_size"] >= 0.8


def test_k12_eval_v2_dataset_integrity():
    dataset_path = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "k12_eval_v2.jsonl"
    assert dataset_path.exists()
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 120

    unanswerable = [r for r in rows if r["is_unanswerable"]]
    answerable = [r for r in rows if not r["is_unanswerable"]]
    assert len(unanswerable) == 20
    assert len(answerable) == 100

    subjects = {r["subject"] for r in answerable}
    assert subjects == {
        "math",
        "physics",
        "chemistry",
        "biology",
        "chinese",
        "english",
        "history",
        "geography",
        "politics",
        "science",
        "olympiad",
    }
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
