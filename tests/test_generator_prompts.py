"""Unit tests locking concise, conclusion-first prompt conventions across Generator and VQA."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from kag_pro.core.generator import (
    _NO_CONTEXT_SYSTEM_PROMPT,
    _REVISE_SYSTEM_PROMPT,
    _SYSTEM_PROMPT,
    Generator,
    _build_user_prompt,
)
from kag_pro.embedding.multimodal import _VQA_PROMPT_TEMPLATE, MultimodalImageEmbedder


def _make_mock_generator() -> tuple[Generator, MagicMock]:
    """Instantiate Generator without network calls and return (gen, mock_create)."""
    gen = object.__new__(Generator)
    gen._model = "mock-model"
    gen._max_tokens = 512

    mock_create = MagicMock()
    mock_create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="mock answer"))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    gen._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
    )
    return gen, mock_create


class TestMainSystemPrompt:
    def test_conclusion_first_and_no_boilerplate(self):
        assert "先给明确结论" in _SYSTEM_PROMPT
        assert "过程" in _SYSTEM_PROMPT
        assert "不要以" in _SYSTEM_PROMPT
        assert "来源声明" in _SYSTEM_PROMPT
        assert "不要逐份罗列" in _SYSTEM_PROMPT
        assert "简短标注一次" in _SYSTEM_PROMPT
        assert "根据现有教材资料无法确认该内容" not in _SYSTEM_PROMPT

    def test_preserves_grounding_latex_and_no_markdown(self):
        assert "只基于提供的资料内容回答" in _SYSTEM_PROMPT
        assert "不要编造" in _SYSTEM_PROMPT
        assert "Markdown" in _SYSTEM_PROMPT
        assert "LaTeX" in _SYSTEM_PROMPT
        assert "$...$" in _SYSTEM_PROMPT
        assert "$$...$$" in _SYSTEM_PROMPT

    def test_user_prompt_avoids_redundant_source_lead_in(self):
        user_prompt = _build_user_prompt("《出师表》的作者是谁？", "[资料1] 测试内容")
        assert "请根据以上参考资料回答学生的问题" not in user_prompt
        assert "直接给出结论" in user_prompt


class TestNoContextSystemPrompt:
    def test_conclusion_first_and_no_opening_disclaimer(self):
        assert "先给明确结论" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "过程" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "不要以来源声明" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "不要逐份罗列" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "仅在回答末尾简短标注一次" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "在回答开头标注" not in _NO_CONTEXT_SYSTEM_PROMPT

    def test_preserves_grounding_latex_and_no_markdown(self):
        assert "不要编造" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "Markdown" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "LaTeX" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "$...$" in _NO_CONTEXT_SYSTEM_PROMPT
        assert "$$...$$" in _NO_CONTEXT_SYSTEM_PROMPT


class TestRevisePrompt:
    def test_revise_system_and_user_prompts_enforce_concise_rules(self):
        gen, mock_create = _make_mock_generator()
        out = gen.revise(
            question="原电池中发生氧化反应的是正极还是负极？",
            context_chunks=[{"text": "原电池负极发生氧化反应。", "metadata": {"source": "chem.txt"}, "score": 0.9}],
            unsupported_claims=[{"claim": "正极发生氧化反应"}],
            previous_answer="根据资料，正极发生氧化反应。",
        )
        assert out == "mock answer"
        mock_create.assert_called_once()
        messages = mock_create.call_args.kwargs["messages"]
        sys_msg = messages[0]["content"]
        user_msg = messages[1]["content"]

        assert sys_msg == _REVISE_SYSTEM_PROMPT
        for text in (sys_msg, user_msg):
            assert "先给明确结论" in text
            assert "过程" in text
            assert "不要编造" in text
            assert "来源声明" in text
            assert "不要逐份罗列" in text
            assert "简短标注一次" in text
            assert "Markdown" in text
            assert "LaTeX" in text
            assert "$...$" in text
            assert "$$...$$" in text

        assert "此为一般知识，未经教材验证" not in user_msg

    def test_generate_and_no_context_wire_expected_system_prompts(self):
        gen, mock_create = _make_mock_generator()
        gen.generate(
            "氧气在空气中的体积占比约为多少？",
            [{"text": "空气中氧气约占21%。", "metadata": {"source": "chem.txt"}, "score": 0.95}],
        )
        first_messages = mock_create.call_args.kwargs["messages"]
        assert first_messages[0]["content"] == _SYSTEM_PROMPT
        assert "直接给出结论" in first_messages[1]["content"]

        gen.generate("氧气在空气中的体积占比约为多少？", [])
        second_messages = mock_create.call_args.kwargs["messages"]
        assert second_messages[0]["content"] == _NO_CONTEXT_SYSTEM_PROMPT


class TestVQAPrompt:
    def test_vqa_prompt_template_enforces_concise_rules(self):
        assert "先给明确结论" in _VQA_PROMPT_TEMPLATE
        assert "过程" in _VQA_PROMPT_TEMPLATE
        assert "不要以来源声明" in _VQA_PROMPT_TEMPLATE
        assert "不要逐份罗列" in _VQA_PROMPT_TEMPLATE
        assert "仅在回答末尾简短标注一次" in _VQA_PROMPT_TEMPLATE
        assert "回答开头请先注明" not in _VQA_PROMPT_TEMPLATE
        assert "只基于图片可见信息" in _VQA_PROMPT_TEMPLATE
        assert "不要编造" in _VQA_PROMPT_TEMPLATE
        assert "Markdown" in _VQA_PROMPT_TEMPLATE
        assert "LaTeX" in _VQA_PROMPT_TEMPLATE
        assert "$...$" in _VQA_PROMPT_TEMPLATE
        assert "$$...$$" in _VQA_PROMPT_TEMPLATE

    def test_vqa_passes_formatted_template_to_backend(self):
        embedder = object.__new__(MultimodalImageEmbedder)
        embedder.model_type = "deepseek-vl"
        captured: list[tuple[str, str]] = []

        def _fake_desc(image_path: str, prompt: str) -> str:
            captured.append((image_path, prompt))
            return "结论：∠C = 70°。"

        embedder._deepseek_vl_generate_description = _fake_desc  # type: ignore[method-assign]
        res = embedder.vqa("/tmp/q.png", "求∠C的度数")
        assert res == "结论：∠C = 70°。"
        assert len(captured) == 1
        img_path, sent_prompt = captured[0]
        assert img_path == "/tmp/q.png"
        assert sent_prompt == _VQA_PROMPT_TEMPLATE.format(question="求∠C的度数")
        assert "回答开头请先注明" not in sent_prompt
