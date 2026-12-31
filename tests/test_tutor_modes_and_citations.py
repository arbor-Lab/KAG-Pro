"""Unit and regression tests for dual tutor modes (direct/guided) and [1]/[2] citations.

Covers:
1. Mode normalization & invalid mode handling across Generator, Orchestrator, API, and MCP.
2. Direct-mode conclusion-first prompt, lightweight [1]/[2] citations, 1-to-1 ordering,
   citation sanitization (no fabricated indices, [资料k] -> [k], LaTeX math preserved).
3. Guided-mode prompt rules (~100-150 chars, probe/mastery, no spoiler, 1 question),
   lightweight state inference (correct -> advance, wrong/1st stuck -> hint_first_step,
   2 consecutive stuck -> fallback_full), and optional structured quiz_card extraction.
4. Backward compatibility when mode is omitted or when custom generators lack mode kwargs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import frontend.server as server  # noqa: E402

from kag_pro.core.event_bus import EventBus  # noqa: E402
from kag_pro.core.generator import (  # noqa: E402
    _DIRECT_SYSTEM_PROMPT,
    _GUIDED_NO_CONTEXT_SYSTEM_PROMPT,
    _GUIDED_SYSTEM_PROMPT,
    _SYSTEM_PROMPT,
    DEFAULT_TUTOR_MODE,
    Generator,
    StubGenerator,
    _build_user_prompt,
    build_citations,
    extract_citation_indices,
    extract_quiz_card,
    infer_guided_state,
    normalize_tutor_mode,
    sanitize_citations,
)
from kag_pro.core.registry import PluginRegistry  # noqa: E402
from kag_pro.mcp_server.server import KAGProMCPServer  # noqa: E402
from kag_pro.orchestration.orchestrator import EducationOrchestrator  # noqa: E402
from kag_pro.stage.detector import EducationStage  # noqa: E402


def _make_mock_generator(reply: str = "结论：负极发生氧化反应 [1]。") -> tuple[Generator, MagicMock]:
    gen = object.__new__(Generator)
    gen._model = "mock-model"
    gen._max_tokens = 512

    mock_create = MagicMock()
    mock_create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    gen._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
    )
    return gen, mock_create


def _make_stream_generator(chunks: list[str]) -> tuple[Generator, MagicMock]:
    gen = object.__new__(Generator)
    gen._model = "mock-model"
    gen._max_tokens = 512

    stream_events = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=c))])
        for c in chunks
    ]
    mock_create = MagicMock(return_value=iter(stream_events))
    gen._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
    )
    return gen, mock_create


# ---------------------------------------------------------------------------
# 1. Mode normalization & validation
# ---------------------------------------------------------------------------


class TestTutorModeValidation:
    def test_default_and_valid_modes(self):
        assert DEFAULT_TUTOR_MODE == "direct"
        assert normalize_tutor_mode() == "direct"
        assert normalize_tutor_mode(None) == "direct"
        assert normalize_tutor_mode("direct") == "direct"
        assert normalize_tutor_mode("  DIRECT  ") == "direct"
        assert normalize_tutor_mode("guided") == "guided"
        assert normalize_tutor_mode("Guided") == "guided"

    @pytest.mark.parametrize("bad_mode", ["", "   ", "socratic", "fast", 123])
    def test_invalid_mode_raises_value_error(self, bad_mode):
        with pytest.raises(ValueError, match="Unsupported tutor mode"):
            normalize_tutor_mode(bad_mode)  # type: ignore[arg-type]

    def test_generator_and_stub_reject_invalid_mode(self):
        gen, _ = _make_mock_generator()
        with pytest.raises(ValueError, match="Unsupported tutor mode"):
            gen.generate("q", [], mode="unknown_mode")
        with pytest.raises(ValueError, match="Unsupported tutor mode"):
            list(gen.generate_stream("q", [], mode="unknown_mode"))

        stub = StubGenerator()
        assert stub.generate("q", []) == stub.STUB_ANSWER
        assert stub.generate("q", [], mode="guided") == stub.GUIDED_STUB_ANSWER
        with pytest.raises(ValueError, match="Unsupported tutor mode"):
            stub.generate("q", [], mode="bad")


# ---------------------------------------------------------------------------
# 2. Citation formatting, 1-to-1 numbering, and sanitization
# ---------------------------------------------------------------------------


class TestCitationsFormattingAndSanitization:
    def test_format_context_uses_bracket_numbers_matching_order(self):
        chunks = [
            {"text": "空气中氧气约占21%。", "metadata": {"source": "gen_mid_che_02.txt"}, "score": 0.92},
            {"text": "氮气约占78%。", "metadata": {"source": "gen_hig_geo_03.txt"}, "score": 0.85},
        ]
        formatted = Generator._format_context(chunks)
        assert formatted.startswith("[1] (来源: gen_mid_che_02.txt, 相关度: 0.92)")
        assert "[2] (来源: gen_hig_geo_03.txt, 相关度: 0.85)" in formatted
        assert "[资料1]" not in formatted

        citations = build_citations(chunks)
        assert len(citations) == 2
        assert citations[0]["index"] == 1
        assert citations[0]["marker"] == "[1]"
        assert citations[0]["source"] == "gen_mid_che_02.txt"
        assert citations[0]["score"] == 0.92
        assert citations[0]["stage"] == "初中"
        assert citations[0]["subject"] == "化学"
        assert citations[0]["display_name"]
        assert "gen_" not in citations[0]["display_name"]

        assert citations[1]["index"] == 2
        assert citations[1]["marker"] == "[2]"
        assert citations[1]["source"] == "gen_hig_geo_03.txt"
        assert citations[1]["score"] == 0.85
        assert citations[1]["stage"] == "高中"
        assert citations[1]["subject"] == "地理"
        assert citations[1]["edition"] == "湘教版"
        assert "高中地理 · 湘教版" in citations[1]["display_name"]

    def test_sanitize_citations_normalizes_and_strips_out_of_range(self):
        text = "氧气约占21% [资料1]，氮气约占78% [2][2]，且不含虚假引用 [3] 和 [0]。"
        cleaned = sanitize_citations(text, max_index=2)
        assert "[1]" in cleaned
        assert "[2]" in cleaned
        assert "[2][2]" not in cleaned
        assert "[资料1]" not in cleaned
        assert "[3]" not in cleaned
        assert "[0]" not in cleaned
        assert extract_citation_indices(cleaned, max_index=2) == [1, 2]

    def test_sanitize_citations_strips_all_when_no_context(self):
        text = "答案是 went [1]（注：教材未覆盖，以上为一般知识补充）[2]。"
        cleaned = sanitize_citations(text, max_index=0)
        assert "[1]" not in cleaned
        assert "[2]" not in cleaned
        assert "went" in cleaned

    def test_sanitize_citations_preserves_latex_math_brackets(self):
        text = r"立方根写作 $\sqrt[3]{8}=2$，向量分量 $a[1]=3$，结论成立 [1]，去掉越界 [5]。"
        cleaned = sanitize_citations(text, max_index=2)
        assert r"$\sqrt[3]{8}=2$" in cleaned
        assert "$a[1]=3$" in cleaned
        assert "[1]" in cleaned
        assert "[5]" not in cleaned

    def test_generator_sanitizes_direct_and_stream_outputs(self):
        chunks = [{"text": "核酸携带遗传信息。", "metadata": {"source": "bio.txt"}, "score": 0.9}]
        gen, mock_create = _make_mock_generator("细胞中遗传信息的主要携带者是核酸 [资料1]，非 [4]。")
        out = gen.generate("细胞中遗传信息的主要携带者是什么？", chunks)
        assert out == "细胞中遗传信息的主要携带者是核酸 [1]，非。"
        sent_sys = mock_create.call_args.kwargs["messages"][0]["content"]
        sent_user = mock_create.call_args.kwargs["messages"][1]["content"]
        assert sent_sys == _DIRECT_SYSTEM_PROMPT == _SYSTEM_PROMPT
        assert "仅可使用 [1]" in sent_user

        stream_gen, _ = _make_stream_generator(["答案是核酸 [资", "料1]，不含 [", "9]。"])
        streamed = "".join(stream_gen.generate_stream("q", chunks))
        assert "[1]" in streamed
        assert "[资料1]" not in streamed
        assert "[9]" not in streamed


# ---------------------------------------------------------------------------
# 3. Guided mode prompt, state inference, and quiz card extraction
# ---------------------------------------------------------------------------


class TestGuidedModeAndState:
    def test_guided_prompts_enforce_throttle_no_spoiler_and_rules(self):
        for prompt in (_GUIDED_SYSTEM_PROMPT, _GUIDED_NO_CONTEXT_SYSTEM_PROMPT):
            assert "100" in prompt and "150" in prompt
            assert "剧透" in prompt
            assert "1个小追问" in prompt or "1 个小追问" in prompt
            assert "连续卡住2次" in prompt or "连续卡住 2 次" in prompt
            assert "第一步" in prompt
            assert "Markdown" in prompt
            assert "LaTeX" in prompt

    def test_infer_guided_state_initial_probe_with_mastery(self):
        state = infer_guided_state(
            "把20克盐溶解在80克水中，盐水的浓度是多少？",
            history=None,
            mastery={"浓度问题": {"p_know": 0.35, "level": "较薄弱"}},
            analysis={"knowledge_module": "浓度问题"},
        )
        assert state["action"] == "probe"
        assert state["stuck_count"] == 0
        assert state["fallback_full_explanation"] is False
        assert "浓度问题" in state["mastery_summary"]
        assert "0.35" in state["mastery_summary"]
        assert state["kp_id"] == "浓度问题"

    def test_infer_guided_state_progressions_and_two_stuck_fallback(self):
        # 1. Correct -> advance
        s_correct = infer_guided_state(
            "总质量是 20 + 80 = 100 克",
            history=[{"role": "user", "content": "怎么算浓度？"}],
            guided_context={"attempt_status": "correct"},
        )
        assert s_correct["action"] == "advance"
        assert s_correct["stuck_count"] == 0
        assert s_correct["fallback_full_explanation"] is False

        # 2. First stuck (inferred from history/current input) -> hint_first_step
        s_stuck1 = infer_guided_state(
            "我不会，不知道怎么算溶液质量",
            history=[
                {"role": "user", "content": "把20克盐溶解在80克水中，浓度是多少？"},
                {"role": "bot", "content": "先想想这杯盐水一共多少克？"},
            ],
        )
        assert s_stuck1["action"] == "hint_first_step"
        assert s_stuck1["stuck_count"] == 1
        assert s_stuck1["fallback_full_explanation"] is False

        # 3. Second consecutive stuck -> fallback_full
        s_stuck2 = infer_guided_state(
            "还是不会，没思路",
            history=[
                {"role": "user", "content": "把20克盐溶解在80克水中，浓度是多少？"},
                {"role": "bot", "content": "先想想这杯盐水一共多少克？"},
                {"role": "user", "content": "我不会"},
                {"role": "bot", "content": "第一步把盐和水的质量加起来，试试看是多少？"},
            ],
        )
        assert s_stuck2["action"] == "fallback_full"
        assert s_stuck2["stuck_count"] == 2
        assert s_stuck2["fallback_full_explanation"] is True

        # 4. Explicit stuck_count=2 via guided_context also triggers fallback
        s_explicit = infer_guided_state(
            "25%吗？",
            guided_context={"attempt_status": "incorrect", "stuck_count": 2},
        )
        assert s_explicit["action"] == "fallback_full"
        assert s_explicit["fallback_full_explanation"] is True

    def test_extract_quiz_card_parses_and_strips_json_block(self):
        raw = (
            "先检查第一步：溶液质量要包含溶质和溶剂。\n"
            "你觉得 20 克盐加 80 克水，溶液总质量是多少？\n"
            "<<<QUIZ_CARD>>>\n"
            '{"question":"20克盐溶解在80克水中，溶液总质量是多少？",'
            '"options":["A. 80克","B. 100克","C. 120克"],'
            '"answer":"B","explanation":"溶液质量=溶质+溶剂=20+80=100克","kp_id":"浓度问题"}\n'
            "<<<END_QUIZ_CARD>>>"
        )
        clean, card = extract_quiz_card(raw)
        assert "<<<QUIZ_CARD>>>" not in clean
        assert "你觉得 20 克盐加 80 克水" in clean
        assert card == {
            "question": "20克盐溶解在80克水中，溶液总质量是多少？",
            "options": ["A. 80克", "B. 100克", "C. 120克"],
            "answer": "B",
            "explanation": "溶液质量=溶质+溶剂=20+80=100克",
            "kp_id": "浓度问题",
        }

    def test_extract_quiz_card_handles_absent_or_malformed_json(self):
        clean, card = extract_quiz_card("普通引导回复，没有卡片。")
        assert clean == "普通引导回复，没有卡片。"
        assert card is None

        clean_bad, card_bad = extract_quiz_card("正文\n<<<QUIZ_CARD>>>{bad json<<<END_QUIZ_CARD>>>")
        assert clean_bad == "正文"
        assert card_bad is None

    def test_guided_user_prompt_injects_directives_and_optional_quiz_card(self):
        state = infer_guided_state(
            "求自由落体2秒下落距离",
            guided_context={"include_quiz_card": True, "kp_id": "自由落体"},
        )
        prompt = _build_user_prompt(
            "求自由落体2秒下落距离",
            "[1] (来源: phy.txt, 相关度: 0.90)\n自由落体位移 h=1/2 gt^2",
            mode="guided",
            source_count=1,
            guided_state=state,
        )
        assert "初始摸底" in prompt
        assert "100-150字" in prompt
        assert "<<<QUIZ_CARD>>>" in prompt
        assert '"kp_id":"自由落体"' in prompt


# ---------------------------------------------------------------------------
# 4. Orchestrator, FastAPI, and MCP integration + backward compatibility
# ---------------------------------------------------------------------------


class _FakeDetector:
    def analyze(self, question, generator=None):
        return {
            "stage": "初中",
            "subject": "chemistry",
            "knowledge_module": "原电池",
            "reason": "chem",
        }

    def detect(self, question, generator=None):
        return EducationStage.MIDDLE


class _FakeRetriever:
    def retrieve(self, query, stage=None, subject=None):
        return [
            {"text": "原电池负极失去电子发生氧化反应。", "metadata": {"source": "chem_1.txt"}, "score": 0.91},
            {"text": "原电池正极得到电子发生还原反应。", "metadata": {"source": "chem_2.txt"}, "score": 0.84},
        ]


class _FakeStore:
    def __init__(self):
        self.cached_entry = {
            "answer": "直接缓存的完整答案：负极。",
            "similarity": 0.98,
            "faith_score": 1.0,
        }
        self.stored = []

    def count(self):
        return 2

    def cache_lookup(self, query, stage="", threshold=0.95):
        return self.cached_entry

    def cache_store(self, query, answer, stage="", faith_score=1.0):
        self.stored.append({"query": query, "answer": answer})


class _ModeAwareFakeGenerator:
    def __init__(self):
        self.calls: list[dict] = []

    def generate(
        self,
        question,
        context_chunks,
        enrichment=None,
        history=None,
        mode="direct",
        guided_context=None,
    ):
        self.calls.append({
            "question": question,
            "mode": mode,
            "history": history,
            "guided_context": guided_context,
        })
        if mode == "guided":
            return (
                "我们先回忆一下氧化反应和电子得失的关系：失去电子是氧化还是还原？\n"
                "<<<QUIZ_CARD>>>\n"
                '{"question":"失去电子的过程属于？","options":["A. 氧化反应","B. 还原反应"],'
                '"answer":"A","explanation":"失电子化合价升高为氧化反应","kp_id":"原电池"}\n'
                "<<<END_QUIZ_CARD>>>"
            )
        return "负极发生氧化反应 [1]。正极发生还原反应 [2]。"

    def generate_stream(
        self,
        question,
        context_chunks,
        enrichment=None,
        history=None,
        mode="direct",
        guided_context=None,
    ):
        self.calls.append({
            "question": question,
            "mode": mode,
            "stream": True,
            "guided_context": guided_context,
        })
        if mode == "guided":
            yield "先想想：电子是从哪一极流出的？"
        else:
            yield "负极发生氧化反应 [1]。"

    def call(self, system, user, temperature=0.3, max_tokens=800):
        return "called"


class _LegacyFakeGenerator:
    """Legacy generator without mode/history/guided_context kwargs."""

    def generate(self, question, context_chunks, enrichment=None):
        return f"legacy:{question}"

    def call(self, system, user, temperature=0.3, max_tokens=800):
        return "called"


class _FakeVerifier:
    def verify(self, question, answer):
        return {"faith_score": 1.0, "verdict": "HIGH"}


def _make_orchestrator(gen=None, with_cache: bool = False) -> EducationOrchestrator:
    reg = PluginRegistry()
    reg.register("stage-detector", _FakeDetector())
    reg.register("generator", gen or _ModeAwareFakeGenerator())
    reg.register("retriever", _FakeRetriever())
    reg.register("verifier", _FakeVerifier())
    store = _FakeStore()
    if not with_cache:
        store.cached_entry = None
    reg.register("vector-store", store)
    return EducationOrchestrator(reg, EventBus())


class TestOrchestratorApiAndMcpIntegration:
    def test_orchestrator_default_mode_and_citations(self):
        gen = _ModeAwareFakeGenerator()
        orch = _make_orchestrator(gen=gen)
        result = orch.query("原电池中发生氧化反应的是正极还是负极？")
        assert result.mode == "direct"
        assert result.quiz_card is None
        assert result.guided_state is None
        assert [c["marker"] for c in result.citations] == ["[1]", "[2]"]
        assert [c["source"] for c in result.citations] == ["chem_1.txt", "chem_2.txt"]
        assert [s["citation_index"] for s in result.sources] == [1, 2]

    def test_orchestrator_guided_bypasses_cache_reads_mastery_and_extracts_card(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MASTERY_STATE_FILE", str(tmp_path / "mastery.json"))
        gen = _ModeAwareFakeGenerator()
        orch = _make_orchestrator(gen=gen, with_cache=True)
        orch.record_answer("原电池", correct=False)

        result = orch.query(
            "原电池中发生氧化反应的是正极还是负极？",
            mode="guided",
            guided_context={"include_quiz_card": True},
        )
        assert result.mode == "guided"
        assert result.cache_hit is False
        assert "<<<QUIZ_CARD>>>" not in result.answer
        assert result.quiz_card is not None
        assert result.quiz_card["answer"] == "A"
        assert result.quiz_card["kp_id"] == "原电池"
        assert result.guided_state is not None
        assert result.guided_state["action"] == "probe"
        assert "原电池" in result.guided_state["mastery_summary"]
        assert gen.calls[0]["mode"] == "guided"

    def test_orchestrator_legacy_generator_backward_compatible(self):
        orch = _make_orchestrator(gen=_LegacyFakeGenerator())
        res_direct = orch.query("旧调用不传mode")
        assert res_direct.answer == "legacy:旧调用不传mode"
        assert res_direct.mode == "direct"

        res_guided = orch.query("旧生成器兼容guided", mode="guided")
        assert res_guided.answer == "legacy:旧生成器兼容guided"
        assert res_guided.mode == "guided"

    def test_orchestrator_rejects_invalid_mode(self):
        orch = _make_orchestrator()
        with pytest.raises(ValueError, match="Unsupported tutor mode"):
            orch.query("q", mode="invalid_mode")
        with pytest.raises(ValueError, match="Unsupported tutor mode"):
            orch.query_stream("q", mode="invalid_mode")

    def test_fastapi_query_and_stream_modes_and_invalid_mode(self, monkeypatch):
        gen = _ModeAwareFakeGenerator()
        orch = _make_orchestrator(gen=gen)
        monkeypatch.setattr(server, "get_orchestrator", lambda: orch)
        client = TestClient(server.app)

        # 1. Backward compatible: omitting mode defaults to direct
        r_default = client.post("/api/query", json={"question": "原电池中发生氧化反应的是正极还是负极？"})
        assert r_default.status_code == 200
        body_default = r_default.json()
        assert body_default["mode"] == "direct"
        assert len(body_default["citations"]) == 2
        assert body_default["citations"][0]["marker"] == "[1]"
        assert body_default["sources"][0]["citation_index"] == 1

        # 2. Guided mode returns optional structured quiz_card and guided_state
        r_guided = client.post(
            "/api/query",
            json={
                "question": "我觉得是正极？",
                "mode": "guided",
                "guided_context": {"attempt_status": "incorrect", "stuck_count": 1, "include_quiz_card": True},
            },
        )
        assert r_guided.status_code == 200
        body_guided = r_guided.json()
        assert body_guided["mode"] == "guided"
        assert body_guided["is_diagnosis"] is False
        assert body_guided["quiz_card"]["question"] == "失去电子的过程属于？"
        assert body_guided["guided_state"]["action"] == "hint_first_step"

        # 3. Invalid mode returns explicit 400 on both /api/query and /api/query/stream
        r_bad = client.post("/api/query", json={"question": "q", "mode": "bogus"})
        assert r_bad.status_code == 400
        assert "Unsupported tutor mode" in r_bad.json()["detail"]

        r_bad_stream = client.post("/api/query/stream", json={"question": "q", "mode": "bogus"})
        assert r_bad_stream.status_code == 400
        assert "Unsupported tutor mode" in r_bad_stream.json()["detail"]

        # 4. Valid SSE guided stream emits mode & citations in meta
        r_stream = client.post(
            "/api/query/stream",
            json={"question": "原电池负极发生什么反应？", "mode": "guided"},
        )
        assert r_stream.status_code == 200
        assert '"mode": "guided"' in r_stream.text
        assert '"citations":' in r_stream.text

    def test_mcp_query_tool_supports_modes_and_rejects_invalid_mode(self):
        mcp = object.__new__(KAGProMCPServer)
        mcp._orchestrator = _make_orchestrator()
        mcp._indexed = True
        mcp._multimodal_pipeline = None

        # Tool schema exposes mode enum with direct default
        query_tool = next(t for t in mcp.list_tools() if t["name"] == "kag_pro_query")
        mode_schema = query_tool["inputSchema"]["properties"]["mode"]
        assert mode_schema["default"] == "direct"
        assert mode_schema["enum"] == ["direct", "guided"]

        # Backward compatible call without mode
        res_default = mcp.handle_tool_call("kag_pro_query", {"question": "原电池负极发生什么反应？"})
        assert res_default["mode"] == "direct"
        assert [c["marker"] for c in res_default["citations"]] == ["[1]", "[2]"]

        # Guided mode call
        res_guided = mcp.handle_tool_call(
            "kag_pro_query",
            {
                "question": "还是不会",
                "mode": "guided",
                "history": [{"role": "user", "content": "不会做"}],
            },
        )
        assert res_guided["mode"] == "guided"
        assert res_guided["guided_state"]["fallback_full_explanation"] is True
        assert res_guided["quiz_card"]["kp_id"] == "原电池"

        # Invalid mode returns explicit error without crashing
        res_bad = mcp.handle_tool_call(
            "kag_pro_query",
            {"question": "q", "mode": "invalid_mode"},
        )
        assert "error" in res_bad
        assert "Unsupported tutor mode" in res_bad["error"]
        # Ensure JSON serializability for MCP stdio transport
        assert json.loads(json.dumps(res_bad, ensure_ascii=False))["error"]
