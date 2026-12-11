"""System acceptance test suite — functional verification and local latency baseline.

Case identifiers (TC-xxx) are referenced by the test tables of the thesis
chapter 5. The whole suite runs offline: vector stores and LLM generators are
replaced by in-process fakes, so no network access or API key is required.

Coverage map:
    TC-001  hybrid retrieval fusion and ranking
    TC-002  weak-retrieval clarification branch
    TC-003  knowledge-graph entity linking and enrichment
    TC-004  education stage detection (keyword fast path + LLM parsing)
    TC-005  error-type classification across all 17 patterns
    TC-006  stage-aware diagnosis feedback generation
    TC-007  BKT mastery update and grading
    TC-008  weak-point ranking, exercise generation, LaTeX escape repair
    TC-009  image upload validation and image vector ingestion
    TC-010  orchestrator end-to-end integration (offline)
    TC-011  local pipeline latency baseline
"""

import json
import time
from unittest.mock import MagicMock

import pytest

from kag_pro.core.event_bus import EventBus, Events
from kag_pro.core.paper_generator import (
    _escape_latex_backslashes,
    _restore_latex_control_chars,
)
from kag_pro.core.registry import PluginRegistry
from kag_pro.core.retriever import Retriever
from kag_pro.core.types import QueryResult
from kag_pro.core.verifier import FactualVerifier
from kag_pro.diagnosis.classifier import ErrorClassifier
from kag_pro.diagnosis.diagnoser import ErrorDiagnoser
from kag_pro.diagnosis.knowledge_tracing import KnowledgeTracer
from kag_pro.diagnosis.recommender import ExerciseRecommender
from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.graph import KnowledgeGraph
from kag_pro.kg.kg_retriever import KGRetriever
from kag_pro.orchestration.orchestrator import EducationOrchestrator
from kag_pro.stage.detector import EducationStage, StageDetector

try:
    from PIL import Image

    PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - pillow is an optional dependency
    PIL_AVAILABLE = False


@pytest.fixture(autouse=True)
def _isolate_low_confidence_log(monkeypatch, tmp_path):
    """Keep the low-confidence JSONL sink out of the repository during tests."""
    monkeypatch.setenv("LOW_CONFIDENCE_LOG", str(tmp_path / "low_conf.jsonl"))


# === Lightweight offline fakes ===

class FakeGenerator:
    """Deterministic generator standing in for the remote LLM."""

    def __init__(self, answer: str = "fake-answer"):
        self._answer = answer
        self.calls = 0

    def generate(self, question, context_chunks, enrichment=None, history=None):
        self.calls += 1
        return f"{self._answer}:{question}"

    def call(self, system, user, temperature=0.3, max_tokens=800):
        self.calls += 1
        return self._answer


class FakeJsonGenerator(FakeGenerator):
    """Generator returning a valid exercise JSON payload."""

    def call(self, system, user, temperature=0.3, max_tokens=2000):
        self.calls += 1
        return json.dumps(
            {
                "exercises": [
                    {
                        "knowledge_point": "一元二次方程",
                        "question": "解方程 $x^2=4$",
                        "answer": "$x=\\pm 2$",
                    }
                ]
            },
            ensure_ascii=False,
        )


class FakeAnalysisGenerator(FakeGenerator):
    """Generator emulating the stage-detector analysis response format."""

    def call(self, system, user, temperature=0.3, max_tokens=800):
        self.calls += 1
        return "知识模块：二次函数\n学段：初中\n学科：数学\n原因：涉及函数图像与最值"


class FakeDetector:
    def analyze(self, question, generator=None):
        return {"stage": "初中", "subject": "math", "knowledge_module": "kp", "reason": "r"}

    def detect(self, question, generator=None):
        return EducationStage.MIDDLE


class FakeRetriever:
    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, query, stage=None, subject=None):
        return list(self._hits)


class FakeStore:
    """In-memory stand-in for VectorStore."""

    def __init__(self):
        self.cached_entry = None
        self.stored = []
        self.added = []

    def add_documents(self, docs):
        self.added.extend(docs)

    def count(self):
        return len(self.added)

    def clear(self):
        self.added = []

    def cache_lookup(self, query, stage="", threshold=0.95):
        return self.cached_entry

    def cache_store(self, query, answer, stage="", faith_score=1.0):
        self.stored.append({"query": query, "answer": answer, "stage": stage})


class FakeVerifier:
    def verify(self, question, answer):
        return {"faith_score": 1.0, "verdict": "HIGH"}


def make_registry(hits, detector=None, generator=None, verifier=None):
    registry = PluginRegistry()
    registry.register("stage-detector", detector or FakeDetector())
    registry.register("generator", generator or FakeGenerator())
    registry.register("retriever", FakeRetriever(hits))
    registry.register("verifier", verifier or FakeVerifier())
    registry.register("vector-store", FakeStore())
    return registry


# === TC-001 hybrid retrieval fusion ===

class TestTC001HybridRetrieval:
    """Verify over-fetch, weighted fusion and fused-threshold filtering."""

    def test_overfetch_and_weighted_fusion(self):
        store = MagicMock()
        store.search.return_value = [
            {"text": "三角形的内角和等于180度。", "metadata": {"source": "a.txt"}, "score": 0.92},
            {"text": "三角形具有稳定性。", "metadata": {"source": "a.txt"}, "score": 0.60},
        ]
        retriever = Retriever(vector_store=store, top_k=5, threshold=0.3)
        results = retriever.retrieve("三角形的内角和是多少")

        # candidates are over-fetched with multiplier 4 and threshold disabled
        assert store.search.call_args.kwargs["top_k"] == 20
        assert store.search.call_args.kwargs["threshold"] == 0.0
        assert len(results) == 2
        # fused score = 0.7 * vector + 0.3 * lexical
        top = results[0]
        assert top["lexical_score"] == 1.0
        assert top["score"] == pytest.approx(0.7 * 0.92 + 0.3 * 1.0, abs=1e-4)

    def test_lexical_score_promotes_keyword_exact_chunk(self):
        store = MagicMock()
        store.search.return_value = [
            {"text": "平行线的同位角相等。", "metadata": {"source": "a.txt"}, "score": 0.62},
            {"text": "勾股定理：两直角边的平方和等于斜边的平方。", "metadata": {"source": "b.txt"}, "score": 0.55},
        ]
        retriever = Retriever(vector_store=store, top_k=5, threshold=0.3)
        results = retriever.retrieve("勾股定理是什么")
        assert results[0]["metadata"]["source"] == "b.txt"

    def test_threshold_applied_after_fusion(self):
        store = MagicMock()
        store.search.return_value = [
            {"text": "完全无关的内容。", "metadata": {"source": "a.txt"}, "score": 0.32},
        ]
        retriever = Retriever(vector_store=store, top_k=5, threshold=0.3)
        assert retriever.retrieve("勾股定理是什么") == []


# === TC-002 weak-retrieval clarification + claim-level verification ===

class TestTC002ClarificationAndVerification:
    """Weak retrieval must not be answered by the model; answers must be verified."""

    def test_weak_retrieval_triggers_clarification(self):
        hits = [{"text": "无关片段", "metadata": {"source": "x.txt"}, "score": 0.2}]
        orchestrator = EducationOrchestrator(make_registry(hits))
        result = orchestrator.query("一个教材库没有覆盖的问题")

        assert isinstance(result, QueryResult)
        assert result.clarification is True
        assert "没有找到" in result.answer
        assert result.answer.startswith("在当前教材库中")

    def test_strong_retrieval_goes_through_generation(self):
        hits = [{"text": "三角形内角和是180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}]
        orchestrator = EducationOrchestrator(make_registry(hits))
        result = orchestrator.query("三角形的内角和是多少")

        assert result.clarification is False
        assert result.answer.startswith("fake-answer:")
        assert result.sources[0]["source"] == "geo.txt"

    def test_heuristic_mode_supports_similar_evidence(self):
        store = MagicMock()
        store.search.return_value = [
            {"text": "三角形内角和为180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}
        ]
        verifier = FactualVerifier(store, judge_mode="heuristic")
        result = verifier.verify("三角形的内角和是多少", "三角形的内角和等于180度。")
        assert result["judge_mode"] == "heuristic"
        assert result["verdict"] == "HIGH"
        assert len(result["supported"]) == result["total_claims"]

    def test_contradicted_claims_are_penalized_harder(self):
        store = MagicMock()
        store.search.return_value = [
            {"text": "三角形内角和为180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}
        ]

        class ContradictingJudge:
            def call(self, system, user, temperature=0.0, max_tokens=64):
                return "矛盾"

        verifier = FactualVerifier(store, generator=ContradictingJudge(), judge_mode="llm")
        answer = "三角形内角和等于180度。勾股定理适用于所有三角形。"
        result = verifier.verify("q", answer)

        assert result["contradicted"]
        # every claim contradicted → raw 0.0 minus 0.2 per contradiction → LOW
        assert result["faith_score"] == 0.0
        assert result["verdict"] == "LOW"


# === TC-003 knowledge graph linking and enrichment ===

class TestTC003KnowledgeGraph:
    @staticmethod
    def _build_kg():
        kg = KnowledgeGraph()
        kg.add_entity("kp_quad", "一元二次方程", "知识点")
        kg.add_entity("kp_factor", "因式分解", "知识点")
        kg.add_entity("mis_root", "漏根", "常见错误")
        kg.add_relation("kp_factor", "prerequisite", "kp_quad")
        kg.add_relation("kp_quad", "common_mistake", "mis_root")
        return kg

    def test_prerequisite_and_mistake_traversal(self):
        kg = self._build_kg()
        assert [e["name"] for e in kg.get_prerequisites("kp_quad")] == ["因式分解"]
        assert [e["name"] for e in kg.get_common_mistakes("kp_quad")] == ["漏根"]
        assert kg.entity_count() == 3
        assert kg.relation_count() == 2

    def test_entity_linking_and_enrichment(self):
        kg = self._build_kg()
        store = MagicMock()
        store.search.return_value = [
            {
                "text": "一元二次方程的一般形式是 ax²+bx+c=0。",
                "metadata": {"source": "algebra.txt"},
                "score": 0.8,
            }
        ]
        retriever = KGRetriever(kg=kg, vector_store=store)
        hits = retriever.retrieve("如何求解一元二次方程")
        # graph score (same entity) must not lower a strong vector hit
        # PPR 会把种子实体的质量按转移概率分摊到邻居，因此略低于 1.0 属正常
        assert hits[0]["graph_score"] >= 0.5
        assert hits[0]["score"] >= hits[0]["vector_score"]

        enrichment = retriever.get_enrichment("如何求解一元二次方程")
        assert enrichment["prerequisites"][0]["name"] == "因式分解"
        assert enrichment["mistakes"][0]["name"] == "漏根"

    def test_entity_chunk_ranks_above_irrelevant_chunk(self):
        """排序断言：含目标实体的 chunk 必须稳定排在无关 chunk 之前。

        无关 chunk 的原始向量分更高（0.78 > 0.74），仅靠向量会被反超；
        KG 的加法增益应把含实体的 chunk 顶回第一。
        """
        kg = self._build_kg()
        store = MagicMock()
        store.search.return_value = [
            {"text": "与图谱无关的片段。", "metadata": {"source": "z.txt"}, "score": 0.78},
            {
                "text": "一元二次方程的求根公式与判别式。",
                "metadata": {"source": "algebra.txt"},
                "score": 0.74,
            },
        ]
        retriever = KGRetriever(kg=kg, vector_store=store, use_ppr=True, graph_boost=0.08)
        hits = retriever.retrieve("如何求解一元二次方程")
        assert hits[0]["metadata"]["source"] == "algebra.txt"
        assert hits[0]["graph_score"] > 0.0
        assert hits[0]["score"] > hits[1]["score"]

    def test_no_entity_keeps_pure_vector_score(self):
        kg = self._build_kg()
        store = MagicMock()
        store.search.return_value = [
            {"text": "与图谱无关的片段。", "metadata": {"source": "z.txt"}, "score": 0.77}
        ]
        retriever = KGRetriever(kg=kg, vector_store=store)
        hits = retriever.retrieve("完全无关的问题")
        assert hits[0]["graph_score"] == 0.0
        assert hits[0]["score"] == hits[0]["vector_score"]


# === TC-004 stage detection ===

class TestTC004StageDetection:
    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            ("三角形的面积怎么算", EducationStage.PRIMARY),
            ("因式分解和二次函数有什么关系", EducationStage.MIDDLE),
            ("导数和极限的关系是什么", EducationStage.HIGH),
        ],
    )
    def test_keyword_fast_path(self, question, expected):
        assert StageDetector.detect(question, use_llm=False) is expected

    def test_uncertain_question_falls_back_to_default(self):
        # no keyword scores twice → never guesses blindly with use_llm=False
        assert StageDetector.detect("今天天气怎么样", use_llm=False) is EducationStage.MIDDLE

    def test_analysis_field_parsing(self):
        result = StageDetector.analyze("二次函数最值问题", generator=FakeAnalysisGenerator())
        assert result["stage"] == "初中"
        assert result["subject"] == "数学"
        assert result["knowledge_module"] == "二次函数"


# === TC-005 error classification (all 17 patterns) ===

class TestTC005ErrorClassification:
    def test_all_17_patterns_are_reachable(self):
        patterns = ErrorClassifier.ERROR_PATTERNS
        assert len(patterns) == 17

        unreachable = []
        for error_type, config in patterns.items():
            question = " ".join(config["keywords"])
            result = ErrorClassifier.classify(question, "", "")
            if result["error_type"] != error_type:
                unreachable.append((error_type, result["error_type"]))
        assert unreachable == [], f"unreachable patterns: {unreachable}"

    def test_missing_root_prefers_quadratic_context(self):
        result = ErrorClassifier.classify("解方程 x²-4=0", "x=2", "x=2 或 x=-2")
        assert result["error_type"] == "missing_root"
        assert result["knowledge_point"] == "一元二次方程求根"
        assert 0.0 < result["confidence"] <= 1.0

    def test_unmatched_input_falls_back_to_concept_confusion(self):
        result = ErrorClassifier.classify("今天天气怎么样", "不知道", "不知道")
        assert result["error_type"] == "concept_confusion"

    def test_short_answer_bonus_does_not_leak_missing_root(self):
        """非二次方程题目的"答案偏短"不能把结果拉成漏根。

        回归背景：missing_root 的长度加成原本写在 is_quadratic 清零之后且不受其约束，
        导致物理/化学等任何"学生答案比标准答案短"的诊断都被误判为漏根。
        """
        result = ErrorClassifier.classify(
            "一个 2kg 的物体受到的重力是多少？", "2N", "G=mg=2×10=20N，约为 20 牛顿"
        )
        assert result["error_type"] != "missing_root"

        # 二次方程语境下该加成仍然有效
        quadratic = ErrorClassifier.classify("解方程 x²-4=0", "x=2", "x=2 或 x=-2")
        assert quadratic["error_type"] == "missing_root"


# === TC-006 stage-aware diagnosis feedback ===

class TestTC006DiagnosisFeedback:
    @staticmethod
    def _make_diagnoser():
        store = MagicMock()
        store.search.return_value = [
            {"text": "一元二次方程开平方时正负号都要考虑。", "metadata": {"source": "alg.txt"}, "score": 0.8}
        ]
        generator = FakeGenerator(answer="错误分析：只有一个根。知识回顾：正数有两个平方根。")
        return ErrorDiagnoser(vector_store=store, generator=generator)

    def test_diagnosis_returns_structured_feedback(self):
        diagnoser = self._make_diagnoser()
        result = diagnoser.diagnose("解方程 x²-4=0", "x=2", "x=2 或 x=-2", stage="middle")
        assert result["error_type"] == "missing_root"
        assert result["knowledge_point"] == "一元二次方程求根"
        assert result["remedial_content"]
        assert "知识回顾" in result["personalized_feedback"]

    def test_recommendation_and_diagnosis_are_separate(self):
        diagnoser = self._make_diagnoser()
        exercises = diagnoser.generate_exercises("一元二次方程求根", "missing_root", count=3)
        assert exercises


# === TC-007 BKT mastery tracking ===

class TestTC007KnowledgeTracing:
    def test_correct_answer_raises_mastery(self):
        tracer = KnowledgeTracer()
        record = tracer.update("一元二次方程", correct=True)
        assert record["p_know_after"] > record["p_know_before"]
        assert tracer.get_mastery("一元二次方程") in {"proficient", "mastered"}

    def test_wrong_answer_lowers_mastery(self):
        tracer = KnowledgeTracer()
        record = tracer.update("一元二次方程", correct=False)
        assert record["p_know_after"] < record["p_know_before"]
        assert tracer.get_mastery("一元二次方程") == "beginner"

    def test_weakest_ranking_and_grading(self):
        tracer = KnowledgeTracer()
        for _ in range(4):
            tracer.update("因式分解", correct=True)
        tracer.update("有理数运算", correct=False)
        weakest = dict(tracer.get_weakest(3))
        assert "有理数运算" in weakest
        assert tracer.get_all_mastery()["因式分解"]["p_know"] > weakest["有理数运算"]

    def test_mastery_level_boundaries(self):
        assert KnowledgeTracer._mastery_level(0.90) == "mastered"
        assert KnowledgeTracer._mastery_level(0.70) == "proficient"
        assert KnowledgeTracer._mastery_level(0.50) == "developing"
        assert KnowledgeTracer._mastery_level(0.20) == "beginner"


# === TC-008 ranking, exercise generation and LaTeX repair ===

class TestTC008RecommendAndLatex:
    def test_weak_points_sorted_by_count_then_mastery(self):
        weak = [
            {"knowledge_point": "A", "error_count": 2},
            {"knowledge_point": "B", "error_count": 5},
            {"knowledge_point": "C", "error_count": 2},
        ]
        mastery = {
            "A": {"p_know": 0.8, "mastery": "proficient"},
            "B": {"p_know": 0.6, "mastery": "developing"},
            "C": {"p_know": 0.2, "mastery": "beginner"},
        }
        ranked = ExerciseRecommender._rank_by_mastery(weak, mastery)
        assert [w["knowledge_point"] for w in ranked] == ["B", "C", "A"]
        assert ranked[0]["p_know"] == 0.6

    def test_recommend_generates_exercises_and_path(self):
        kg = KnowledgeGraph()
        kg.add_entity("kp_quad", "一元二次方程", "知识点")
        kg.add_entity("kp_factor", "因式分解", "知识点")
        kg.add_relation("kp_factor", "prerequisite", "kp_quad")

        recommender = ExerciseRecommender(
            kg=kg, vector_store=MagicMock(), generator=FakeJsonGenerator()
        )
        history = [{"knowledge_point": "一元二次方程", "error_type": "missing_root", "question": "q"}]
        result = recommender.recommend(history, count=1)

        assert result["weak_points"][0]["knowledge_point"] == "一元二次方程"
        assert result["exercises"][0]["question"] == "解方程 $x^2=4$"
        assert any("先修知识" in step for step in result["learning_path"])

    def test_latex_escape_repairs_invalid_json_escapes(self):
        raw = '{"ai": "$\\sin x$"}'  # bare \s is not a legal JSON escape
        with pytest.raises(json.JSONDecodeError):
            json.loads(raw)
        parsed = json.loads(_escape_latex_backslashes(raw))
        assert parsed["ai"] == "$\\sin x$"

    def test_latex_control_chars_are_restored(self):
        raw = '{"q": "$\\frac{1}{2}$"}'  # \f decodes to a form feed
        value = json.loads(raw)["q"]
        assert value != "$\\frac{1}{2}$"
        assert _restore_latex_control_chars(value) == "$\\frac{1}{2}$"
        assert json.loads(_escape_latex_backslashes(raw))["q"] == "$\\frac{1}{2}$"


# === TC-009 image upload validation ===

@pytest.mark.skipif(not PIL_AVAILABLE, reason="pillow is required for image tests")
class TestTC009ImageUpload:
    @staticmethod
    def _make_pipeline():
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline

        class FakeImageCollection:
            def __init__(self):
                self.records = []

            def add(self, ids, embeddings, metadatas):
                self.records.append({"ids": ids, "metadatas": metadatas})

        class FakeImageStore:
            def __init__(self):
                self.collection = FakeImageCollection()

            def get_image_collection(self):
                return self.collection

        class FakeImageEmbedder:
            model_type = "clip"

            def embed_image(self, image_path):
                return [0.1, 0.2, 0.3]

        store = FakeImageStore()
        pipeline = MultimodalRAGPipeline(vector_store=store, embedder=FakeImageEmbedder())
        return pipeline, store

    def test_valid_image_is_embedded_and_stored(self, tmp_path):
        pipeline, store = self._make_pipeline()
        image_path = tmp_path / "problem.png"
        Image.new("RGB", (60, 60), color="white").save(image_path)

        image_id = pipeline.upload_image(str(image_path))
        assert image_id == "problem"
        assert store.collection.records[0]["metadatas"][0]["type"] == "image"

    def test_corrupt_file_is_rejected(self, tmp_path):
        pipeline, _ = self._make_pipeline()
        bad_path = tmp_path / "broken.png"
        bad_path.write_bytes(b"not an image at all")

        with pytest.raises(Exception):
            pipeline.upload_image(str(bad_path))

    def test_vision_api_error_is_not_burned_into_the_answer(self, tmp_path):
        """视觉模型失败时必须显式报错，不能把错误信息当成图像内容去生成答案。

        回归背景：Qwen-VL 欠费/配额不足时曾返回错误字符串，被当作"图像描述"
        拼进提示词，导致模型煞有介事地讲解"账户欠费"提示页。
        """
        from kag_pro.core.multimodal_pipeline import MultimodalRAGPipeline
        from kag_pro.embedding.multimodal import VisionAPIError

        class RaisingVL:
            model_type = "deepseek-vl"

            def get_description(self, image_path, prompt=""):
                raise VisionAPIError("视觉模型调用失败：账户欠费")

        class NeverCalledGenerator:
            calls = 0

            def generate(self, *args, **kwargs):
                NeverCalledGenerator.calls += 1
                return "不应被调用"

            def call(self, *args, **kwargs):
                NeverCalledGenerator.calls += 1
                return ""

        image_path = tmp_path / "q.png"
        Image.new("RGB", (40, 40), color="white").save(image_path)

        pipeline = MultimodalRAGPipeline(vector_store=MagicMock(), embedder=RaisingVL())
        fake_orch = MagicMock()
        fake_orch.registry.resolve.return_value = NeverCalledGenerator()
        pipeline._orchestrator = fake_orch

        result = pipeline.visual_question_answering(str(image_path), "这道题怎么解？")

        assert "图像识别未成功" in result.answer
        assert "账户欠费" in result.answer
        assert NeverCalledGenerator.calls == 0, "视觉失败时不应调用生成模型"


# === TC-010 orchestrator end-to-end integration ===

class TestTC010Integration:
    def test_query_publishes_expected_event_sequence(self):
        hits = [{"text": "三角形内角和是180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}]
        bus = EventBus()
        orchestrator = EducationOrchestrator(make_registry(hits), bus=bus)

        seen = []
        for event in (
            Events.QUERY_RECEIVED,
            Events.STAGE_DETECTED,
            Events.RETRIEVAL_COMPLETED,
            Events.ANSWER_GENERATED,
        ):
            bus.subscribe(event, lambda payload, name=event: seen.append(name))

        orchestrator.query("三角形的内角和是多少")
        assert seen == [
            Events.QUERY_RECEIVED,
            Events.STAGE_DETECTED,
            Events.RETRIEVAL_COMPLETED,
            Events.ANSWER_GENERATED,
        ]

    def test_verified_high_answer_is_cached(self):
        hits = [{"text": "三角形内角和是180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}]
        registry = make_registry(hits)
        orchestrator = EducationOrchestrator(registry)
        store = registry.resolve("vector-store")

        result = orchestrator.query("三角形的内角和是多少", verify=True)
        assert result.verification["verdict"] == "HIGH"
        assert store.stored and store.stored[0]["query"] == "三角形的内角和是多少"

    def test_cache_hit_skips_generation(self):
        hits = [{"text": "三角形内角和是180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}]
        registry = make_registry(hits)
        generator = registry.resolve("generator")
        orchestrator = EducationOrchestrator(registry)
        store = registry.resolve("vector-store")
        store.cached_entry = {"answer": "缓存答案", "similarity": 0.99, "faith_score": 1.0, "stage": "初中"}

        result = orchestrator.query("三角形的内角和是多少")
        assert result.cache_hit is True
        assert result.answer == "缓存答案"
        assert generator.calls == 0


# === TC-011 local latency baseline ===

class TestTC011LocalLatency:
    """Timing for the local (non-LLM) stages of the pipeline.

    Only stages that do not call a remote model are timed here, so the
    numbers are reproducible offline. End-to-end latency that includes LLM
    generation is measured by benchmarks/run_benchmark.py instead.
    """

    def test_retrieval_fusion_latency(self):
        store = MagicMock()
        store.search.return_value = [
            {
                "text": "三角形的内角和等于180度，这是平面几何的基本结论。",
                "metadata": {"source": f"doc_{i}.txt"},
                "score": 0.9 - i * 0.001,
            }
            for i in range(200)
        ]
        retriever = Retriever(vector_store=store, top_k=5, threshold=0.3)

        start = time.perf_counter()
        for _ in range(20):
            retriever.retrieve("三角形的内角和是多少")
        elapsed_ms = (time.perf_counter() - start) * 1000 / 20

        print(f"[TC-011] retrieval fusion (200 candidates): {elapsed_ms:.2f} ms/call")
        assert elapsed_ms < 100.0

    def test_classification_latency(self):
        start = time.perf_counter()
        for _ in range(1000):
            ErrorClassifier.classify("解方程 x²-4=0", "x=2", "x=2 或 x=-2")
        elapsed_ms = (time.perf_counter() - start) * 1000 / 1000

        print(f"[TC-011] error classification: {elapsed_ms:.3f} ms/call")
        assert elapsed_ms < 5.0

    def test_bkt_update_latency(self):
        tracer = KnowledgeTracer()
        start = time.perf_counter()
        for i in range(2000):
            tracer.update(f"kp_{i % 50}", correct=bool(i % 3))
        elapsed_ms = (time.perf_counter() - start) * 1000 / 2000

        print(f"[TC-011] BKT update: {elapsed_ms:.4f} ms/call")
        assert elapsed_ms < 1.0

    def test_kg_retrieval_latency_on_default_graph(self):
        kg = EntityExtractor.build_default_kg()
        store = MagicMock()
        store.search.return_value = [
            {
                "text": "一元二次方程的求根公式与判别式。",
                "metadata": {"source": "alg.txt"},
                "score": 0.85,
            }
        ]
        retriever = KGRetriever(kg=kg, vector_store=store)

        start = time.perf_counter()
        for _ in range(50):
            retriever.retrieve("如何求解一元二次方程")
        elapsed_ms = (time.perf_counter() - start) * 1000 / 50

        print(
            f"[TC-011] KG retrieval ({kg.entity_count()} entities, "
            f"{kg.relation_count()} relations): {elapsed_ms:.2f} ms/call"
        )
        assert elapsed_ms < 50.0
