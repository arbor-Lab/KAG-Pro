"""Regression tests for pre-retrieval intent gate, current-question-only stage
classification, referential follow-ups, and '通用' uncertain stage fallback.
"""

from __future__ import annotations

import pytest

from kag_pro.core.intent_gate import (
    build_retrieval_query,
    classify_query_intent,
    is_referential_followup,
)
from kag_pro.core.registry import PluginRegistry
from kag_pro.orchestration.orchestrator import EducationOrchestrator
from kag_pro.stage.detector import StageDetector


class _RecordingDetector:
    """Stub stage detector that records every question passed to analyze()."""

    def __init__(self, responses: dict[str, dict] | None = None):
        self.calls: list[str] = []
        self._responses = responses or {}

    def analyze(self, question: str, generator=None) -> dict:
        self.calls.append(question)
        if question in self._responses:
            return dict(self._responses[question])
        return {"stage": "通用", "subject": "通用", "knowledge_module": "", "reason": "不确定"}


class _RecordingRetriever:
    """Stub retriever recording queries and stage/subject filters."""

    def __init__(self, hits: list[dict] | None = None):
        self.calls: list[dict] = []
        self._hits = hits or [
            {
                "text": "一元二次方程 ax^2+bx+c=0 可用因式分解法求解。",
                "score": 0.91,
                "metadata": {"source": "gen_mid_math_01.txt", "stage": "初中", "subject": "数学"},
            }
        ]

    def retrieve(self, query: str, stage=None, subject=None) -> list[dict]:
        self.calls.append({"query": query, "stage": stage, "subject": subject})
        return list(self._hits)


class _RecordingGenerator:
    """Stub generator recording generate/generate_stream invocations."""

    def __init__(self, answer: str = "因式分解得 (x-2)(x-3)=0，所以 x=2 或 x=3 [1]。"):
        self.calls: list[dict] = []
        self._answer = answer

    def generate(self, question: str, hits: list[dict], enrichment=None, history=None, mode=None, guided_context=None) -> str:
        self.calls.append({
            "question": question,
            "hits": hits,
            "history": history,
            "mode": mode,
        })
        return self._answer

    def generate_stream(self, question: str, hits: list[dict], enrichment=None, history=None, mode=None, guided_context=None):
        self.calls.append({
            "question": question,
            "hits": hits,
            "history": history,
            "mode": mode,
        })
        yield self._answer


class _StubVectorStore:
    def cache_lookup(self, *args, **kwargs):
        return None

    def cache_store(self, *args, **kwargs):
        return None


class _StubVerifier:
    def __init__(self):
        self.calls: list[str] = []

    def verify(self, question: str, answer: str) -> dict:
        self.calls.append(question)
        return {"faith_score": 0.95, "verdict": "HIGH", "supported": ["c1"], "unsupported": [], "contradicted": []}


def _make_orchestrator(detector=None, retriever=None, generator=None, verifier=None):
    reg = PluginRegistry()
    det = detector or _RecordingDetector()
    ret = retriever or _RecordingRetriever()
    gen = generator or _RecordingGenerator()
    ver = verifier or _StubVerifier()
    reg.register("stage-detector", det)
    reg.register("retriever", ret)
    reg.register("generator", gen)
    reg.register("vector-store", _StubVectorStore())
    reg.register("verifier", ver)
    return EducationOrchestrator(reg), det, ret, gen, ver


class TestIntentGateClassifier:
    """Unit tests for classify_query_intent and anti-false-positive guards."""

    @pytest.mark.parametrize("utterance", ["你好", "你好！", "您好", "hi", "Hello!", "早上好", "在吗"])
    def test_greetings_route_to_greeting(self, utterance: str):
        res = classify_query_intent(utterance)
        assert res.intent == "greeting"
        assert not res.is_study
        assert "知识点" in res.reply or "题目" in res.reply

    @pytest.mark.parametrize("utterance", ["你是谁", "你能做什么", "怎么用？", "你好，你是谁"])
    def test_meta_questions_route_to_meta(self, utterance: str):
        res = classify_query_intent(utterance)
        assert res.intent == "meta"
        assert not res.is_study
        assert "KAG-Pro" in res.reply

    @pytest.mark.parametrize("utterance", ["谢谢", "再见", "哈哈", "今天天气怎么样", "ok", "测试"])
    def test_chitchat_routes_to_chitchat(self, utterance: str):
        res = classify_query_intent(utterance)
        assert res.intent == "chitchat"
        assert not res.is_study
        assert res.reply

    @pytest.mark.parametrize(
        "question",
        [
            "解一元二次方程 x^2 - 5x + 6 = 0",
            "你好用英语怎么说？",
            "光合作用的条件是什么？",
            "那第二步呢",
            "那第二步呢？",
            "再讲一遍",
            "举个例子",
            "不会",
            "不知道",
            "B",
            "100克",
            "88",
            "勾股定理怎么用",
        ],
    )
    def test_study_followups_and_guided_attempts_never_blocked(self, question: str):
        res = classify_query_intent(question)
        assert res.intent == "study"
        assert res.is_study


class TestOrchestratorIntentGateAndStage:
    """End-to-end orchestrator tests for the 4 core scenarios."""

    @pytest.mark.parametrize("mode", ["direct", "guided"])
    def test_standalone_greeting_skips_retrieval_in_both_modes(self, mode: str):
        orch, det, ret, gen, ver = _make_orchestrator()

        # Non-streaming
        res = orch.query("你好", verify=True, mode=mode)
        assert res.stage == "通用"
        assert res.sources == []
        assert res.citations == []
        assert res.verification is None
        assert res.quiz_card is None
        assert res.guided_state is None
        assert res.analysis.get("intent") == "greeting"
        assert "[1]" not in res.answer
        assert len(det.calls) == 0
        assert len(ret.calls) == 0
        assert len(gen.calls) == 0
        assert len(ver.calls) == 0

        # Streaming: zero thought events, no retrieval, clean reply
        events = list(orch.query_stream("你好", verify=True, mode=mode))
        event_types = [e["type"] for e in events]
        assert "thought" not in event_types
        assert event_types == ["answer_delta", "meta", "done"]
        meta = next(e["data"] for e in events if e["type"] == "meta")
        assert meta["stage"] == "通用"
        assert meta["sources"] == []
        assert meta["citations"] == []
        assert meta["analysis"]["intent"] == "greeting"
        assert len(ret.calls) == 0

    @pytest.mark.parametrize("mode", ["direct", "guided"])
    def test_greeting_after_middle_math_does_not_inherit_stage_or_retrieve(self, mode: str):
        math_q = "解一元二次方程 x^2 - 5x + 6 = 0"
        det = _RecordingDetector({
            math_q: {"stage": "初中", "subject": "数学", "knowledge_module": "一元二次方程", "reason": "初中代数"},
        })
        orch, det, ret, gen, ver = _make_orchestrator(detector=det)

        # Turn 1: real middle-school math question
        turn1 = orch.query(math_q, mode=mode)
        assert turn1.stage == "初中"
        assert len(turn1.sources) == 1
        assert len(ret.calls) == 1

        # Turn 2: greeting with full math history
        history = [
            {"role": "user", "content": math_q},
            {"role": "bot", "content": turn1.answer},
        ]
        events = list(orch.query_stream("你好", verify=True, history=history, mode=mode))
        assert [e["type"] for e in events] == ["answer_delta", "meta", "done"]
        meta = next(e["data"] for e in events if e["type"] == "meta")
        assert meta["stage"] == "通用"
        assert meta["stage"] != "初中"
        assert meta["sources"] == []
        assert meta["citations"] == []
        assert meta["analysis"]["intent"] == "greeting"
        # Neither detector nor retriever was invoked again for "你好"
        assert len(det.calls) == 1
        assert len(ret.calls) == 1

    def test_referential_followup_uses_history_for_retrieval_without_guessing_stage(self):
        math_q = "解一元二次方程 x^2 - 5x + 6 = 0"
        followup = "那第二步呢"
        assert is_referential_followup(followup)

        history = [
            {"role": "user", "content": math_q},
            {"role": "bot", "content": "第一步把方程写成标准形式并因式分解。"},
            {"role": "user", "content": "你好"},
            {"role": "bot", "content": "你好！今天想一起弄懂什么知识点？"},
        ]
        # Retrieval query skips the greeting turn and anchors on the prior study question
        rq = build_retrieval_query(followup, history)
        assert math_q in rq
        assert followup in rq
        assert "你好" not in rq

        orch, det, ret, gen, _ = _make_orchestrator()
        res = orch.query(followup, history=history, mode="direct")
        # StageDetector only saw current question ("那第二步呢"), returned uncertain -> "通用"
        assert det.calls == [followup]
        assert res.stage == "通用"
        assert res.analysis["intent"] == "study"
        # Retrieval ran with enriched query and stage=None (no hardcoded middle-school bias)
        assert len(ret.calls) == 1
        assert math_q in ret.calls[0]["query"]
        assert ret.calls[0]["stage"] is None
        # Generator still received full history for dialogue continuity
        assert len(gen.calls) == 1
        assert gen.calls[0]["history"] == history

    def test_normal_academic_question_runs_full_retrieval_and_dual_modes(self):
        q = "光合作用的光反应和暗反应有什么区别？"
        det = _RecordingDetector({
            q: {"stage": "高中", "subject": "生物", "knowledge_module": "光合作用", "reason": "高中生物必修一"},
        })
        orch, det, ret, gen, _ = _make_orchestrator(detector=det)

        direct_res = orch.query(q, mode="direct")
        assert direct_res.stage == "高中"
        assert direct_res.analysis["intent"] == "study"
        assert len(direct_res.sources) == 1
        assert len(direct_res.citations) == 1
        assert ret.calls[-1]["query"] == q
        assert ret.calls[-1]["stage"] == "high"

        guided_res = orch.query(q, mode="guided")
        assert guided_res.stage == "高中"
        assert guided_res.mode == "guided"
        assert guided_res.guided_state is not None
        assert len(guided_res.sources) == 1

    def test_stage_detector_analyze_returns_general_when_uncertain_or_followup(self):
        class _EmptyGen:
            def __init__(self):
                self.called = False

            def call(self, **kwargs):
                self.called = True
                return "无法判断具体学段"

        # Pure referential follow-up short-circuits to 通用 without even needing LLM
        gen1 = _EmptyGen()
        res_followup = StageDetector.analyze("那第二步呢", generator=gen1)
        assert res_followup["stage"] == "通用"
        assert res_followup["subject"] == "通用"
        assert not gen1.called

        # Ambiguous non-followup where LLM does not specify a stage falls back to 通用
        gen2 = _EmptyGen()
        res_uncertain = StageDetector.analyze("这个概念怎么理解", generator=gen2)
        assert res_uncertain["stage"] == "通用"
        assert res_uncertain["subject"] == "通用"
