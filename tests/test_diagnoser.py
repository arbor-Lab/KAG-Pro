"""Tests for ErrorDiagnoser (integration with vector store)."""

import hashlib
import tempfile

import pytest

from kag_pro.core.loader import Document
from kag_pro.core.vector_store import VectorStore
from kag_pro.diagnosis.diagnoser import _STAGE_PROMPTS, ErrorDiagnoser, resolve_stage_prompt


class _StubEmbedder:
    """离线替身：确定性字符哈希向量，避免单测依赖外部 Embedding API 或本地模型权重。"""

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * 8
        for ch in text:
            vec[ord(ch) % 8] += 1.0
        if not any(vec):
            vec[0] = 1.0
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]

    @staticmethod
    def text_hash(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()


class _StubGenerator:
    """离线替身：诊断用例只校验返回结构与内容，不依赖外部模型服务。"""

    def __init__(self):
        self.calls: list[dict] = []

    def call(self, system: str, user: str, temperature: float = 0.3, max_tokens: int = 800) -> str:
        self.calls.append({"system": system, "user": user, "temperature": temperature, "max_tokens": max_tokens})
        return "错误分析：只写出了一个根，漏掉了负根。\n知识回顾：正数的平方根有两个，一正一负。"


class TestErrorDiagnoser:

    def test_diagnose_returns_all_fields(self):
        # Setup: create a minimal vector store with math content
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(persist_dir=tmpdir, embedder=_StubEmbedder())
            doc = Document(
                text="一元二次方程的求根公式：x = (-b ± √(b²-4ac)) / 2a。当判别式大于0时有两个不相等的实数根。",
                metadata={"source": "algebra.txt"},
            )
            store.add_documents([doc])

            diagnoser = ErrorDiagnoser(vector_store=store, generator=_StubGenerator())
            result = diagnoser.diagnose(
                question="解方程 x² - 4 = 0",
                student_answer="x=2",
                correct_answer="x=2 或 x=-2",
            )

            assert "error_type" in result
            assert "knowledge_point" in result
            assert "hint" in result
            assert "personalized_feedback" in result
            assert result["personalized_feedback"]

    def test_diagnose_with_empty_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(persist_dir=tmpdir, embedder=_StubEmbedder())
            diagnoser = ErrorDiagnoser(vector_store=store, generator=_StubGenerator())
            result = diagnoser.diagnose(
                question="1+1=?",
                student_answer="3",
                correct_answer="2",
            )
            assert result["error_type"] is not None
            assert len(result["personalized_feedback"]) > 0

    @pytest.mark.parametrize(
        ("stage_input", "expected_key"),
        [
            ("小学", "primary"),
            ("初中", "middle"),
            ("高中", "high"),
            ("大学", "university"),
            ("primary", "primary"),
            ("middle", "middle"),
            ("high", "high"),
            ("university", "university"),
            ("  HIGH  ", "high"),
            (" 小学 ", "primary"),
            ("Primary_School", "primary"),
            ("unknown_stage", "middle"),
            ("", "middle"),
        ],
    )
    def test_diagnose_supports_chinese_and_english_stages(self, stage_input: str, expected_key: str):
        assert resolve_stage_prompt(stage_input) == _STAGE_PROMPTS[expected_key]
        with tempfile.TemporaryDirectory() as tmpdir:
            store = VectorStore(persist_dir=tmpdir, embedder=_StubEmbedder())
            gen = _StubGenerator()
            diagnoser = ErrorDiagnoser(vector_store=store, generator=gen)
            diagnoser.diagnose(
                question="解方程 x² - 4 = 0",
                student_answer="x=2",
                correct_answer="x=2 或 x=-2",
                stage=stage_input,
            )
            assert len(gen.calls) == 1
            assert gen.calls[0]["system"] == _STAGE_PROMPTS[expected_key]
            assert _STAGE_PROMPTS[expected_key] in gen.calls[0]["user"]
