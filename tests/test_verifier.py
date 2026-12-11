"""Tests for FactualVerifier (heuristic + LLM-as-judge + local NLI modes)."""

from unittest.mock import MagicMock

import pytest

from kag_pro.core.verifier import FactualVerifier


@pytest.fixture(autouse=True)
def _use_injected_judge(monkeypatch):
    """A VERIFIER_MODEL in .env would make the verifier build a real judge and ignore fakes."""
    monkeypatch.delenv("VERIFIER_MODEL", raising=False)

ANSWER = "三角形的内角和等于180度，这是欧氏几何的基本定理。勾股定理适用于所有三角形。"


def make_store(hits):
    store = MagicMock()
    store.search.return_value = hits
    return store


class FakeJudgeGenerator:
    """Scripted LLM judge — returns a fixed label for every claim."""

    def __init__(self, label: str):
        self._label = label
        self.calls = 0
        self.prompts: list[str] = []

    def call(self, system, user, temperature=0.0, max_tokens=10):
        self.calls += 1
        self.prompts.append(user)
        return self._label


class ExplodingJudgeGenerator:
    def call(self, system, user, temperature=0.0, max_tokens=10):
        raise RuntimeError("judge unavailable")


class EmptyJudgeGenerator:
    """判官返回空正文（推理模型耗尽 token 预算的典型表现）。"""

    def call(self, system, user, temperature=0.0, max_tokens=10):
        return ""


HITS = [{"text": "三角形内角和为180度。", "metadata": {"source": "geo.txt"}, "score": 0.9}]


class TestHeuristicMode:

    def test_hits_count_as_supported(self):
        verifier = FactualVerifier(make_store(HITS), judge_mode="heuristic")
        result = verifier.verify("q", ANSWER)
        assert result["judge_mode"] == "heuristic"
        assert result["verdict"] == "HIGH"
        assert len(result["supported"]) == result["total_claims"]
        assert result["contradicted"] == []

    def test_no_hits_marks_neutral(self):
        verifier = FactualVerifier(make_store([]), judge_mode="heuristic")
        result = verifier.verify("q", ANSWER)
        assert result["supported"] == []
        assert len(result["unsupported"]) == result["total_claims"]
        # Neutral claims score 0.5 each → MEDIUM
        assert result["verdict"] == "MEDIUM"
        assert result["faith_score"] == 0.5


class TestLLMJudgeMode:

    def test_empty_judge_output_falls_back_to_similarity(self):
        """判官空正文时必须退回启发式，而不是把论断一律判成"中立"。

        回归背景：判官用 64 tokens 时，推理模型会间歇性 finish_reason=length、
        正文为空；原实现把这种情况当作 neutral，导致 8 条论断里 7 条被判中立、
        忠实度恒在 0.5 附近，声明级校验形同虚设。
        """
        verifier = FactualVerifier(
            make_store(HITS), generator=EmptyJudgeGenerator(),
        )
        result = verifier.verify("q", "三角形的内角和等于180度。")
        assert result["judge_mode"] == "llm"
        assert result["verdict"] == "HIGH"
        assert len(result["supported"]) == result["total_claims"]

    def test_contradiction_drives_low_verdict(self):
        verifier = FactualVerifier(
            make_store(HITS), generator=FakeJudgeGenerator("矛盾"),
        )
        result = verifier.verify("q", ANSWER)
        assert result["judge_mode"] == "llm"
        assert len(result["contradicted"]) == result["total_claims"]
        # 0.5 neutral base − 0.2 per contradiction → 0.0 → LOW
        assert result["faith_score"] == 0.0
        assert result["verdict"] == "LOW"

    def test_support_label_gives_high_verdict(self):
        verifier = FactualVerifier(
            make_store(HITS), generator=FakeJudgeGenerator("支持"),
        )
        result = verifier.verify("q", ANSWER)
        assert result["verdict"] == "HIGH"
        assert result["faith_score"] == 1.0

    def test_judge_is_called_per_claim(self):
        judge = FakeJudgeGenerator("支持")
        verifier = FactualVerifier(make_store(HITS), generator=judge, batch_judge=False)
        result = verifier.verify("q", ANSWER)
        assert judge.calls == result["total_claims"]

    def test_judge_failure_degrades_to_heuristic(self):
        verifier = FactualVerifier(
            make_store(HITS), generator=ExplodingJudgeGenerator(), batch_judge=False,
        )
        result = verifier.verify("q", ANSWER)
        # Strong similarity (0.9 ≥ threshold) still counts as support
        assert result["verdict"] == "HIGH"

    def test_empty_answer_needs_no_verification(self):
        verifier = FactualVerifier(make_store([]), generator=FakeJudgeGenerator("支持"))
        result = verifier.verify("q", "短句。")
        assert result["faith_score"] == 1.0
        assert result["details"] == "No claims to verify"


class BatchJudgeGenerator:
    """Returns a JSON labels array, one label per claim."""

    def __init__(self, labels: list[str]):
        self._labels = labels
        self.calls = 0
        self.prompts: list[str] = []

    def call(self, system, user, temperature=0.0, max_tokens=800):
        self.calls += 1
        self.prompts.append(user)
        import json

        return json.dumps({"labels": self._labels}, ensure_ascii=False)


class TestBatchAndTopKEvidence:

    def test_batch_mode_uses_one_judge_call(self):
        judge = BatchJudgeGenerator(["支持", "支持"])
        verifier = FactualVerifier(
            make_store(HITS), generator=judge, batch_judge=True, top_k_evidence=3,
        )
        result = verifier.verify("q", ANSWER)
        assert judge.calls == 1
        assert result["verdict"] == "HIGH"
        assert result["total_claims"] == 2

    def test_malformed_batch_output_falls_back_to_per_claim(self):
        class Garbage:
            def __init__(self):
                self.calls = 0

            def call(self, system, user, temperature=0.0, max_tokens=800):
                self.calls += 1
                return "支持"  # not JSON

        judge = Garbage()
        verifier = FactualVerifier(make_store(HITS), generator=judge, batch_judge=True)
        result = verifier.verify("q", ANSWER)
        # 1 failed batch attempt + one per claim
        assert judge.calls == 1 + result["total_claims"]
        assert result["verdict"] == "HIGH"

    def test_top3_evidence_is_merged_into_the_prompt(self):
        hits = [
            {"text": "定义：三角形的内角和为180度。", "metadata": {"source": "a.txt"}, "score": 0.9},
            {"text": "例题：已知两角求第三角。", "metadata": {"source": "b.txt"}, "score": 0.7},
            {"text": "推论：外角等于不相邻两内角之和。", "metadata": {"source": "c.txt"}, "score": 0.6},
        ]
        judge = FakeJudgeGenerator("支持")
        verifier = FactualVerifier(
            make_store(hits), generator=judge, batch_judge=False, top_k_evidence=3,
        )
        verifier.verify("q", ANSWER)
        prompt = judge.prompts[0]
        assert "a.txt" in prompt and "b.txt" in prompt and "c.txt" in prompt

    def test_verify_reports_phase_timings(self):
        verifier = FactualVerifier(make_store(HITS), generator=FakeJudgeGenerator("支持"))
        result = verifier.verify("q", ANSWER)
        assert set(result["timings"]) == {"retrieval_ms", "judge_ms", "total_ms"}
        assert result["timings"]["total_ms"] >= result["timings"]["judge_ms"]


class TestNLIJudgeMode:

    def test_nli_mode_uses_local_judge_without_llm(self):
        class FakeNLI:
            def __init__(self, label):
                self.label = label
                self.calls = 0

            def judge_blocks(self, blocks, claim):
                self.calls += 1
                return self.label, 0.9, 0

        judge = FakeNLI("contradicted")
        verifier = FactualVerifier(
            make_store(HITS), generator=None, judge_mode="nli", nli_judge=judge,
        )
        result = verifier.verify("q", ANSWER)
        assert judge.calls == result["total_claims"]
        assert len(result["contradicted"]) == result["total_claims"]
        assert result["verdict"] == "LOW"
