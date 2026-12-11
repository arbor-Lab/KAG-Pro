"""Two-tier error classifier tests: deterministic fast path, rule fallback, strict schema."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from kag_pro.diagnosis.classifier import (
    ErrorClassifier,
    ErrorDiagnosis,
    StructuredErrorClassifier,
    _is_blank_or_noise,
)


def test_blank_answer_short_circuits_without_api_call():
    clf = StructuredErrorClassifier(offline=True)
    out = clf.classify("解方程 x²-4=0", "   ", "x=2 或 x=-2")
    assert out["source"] == "fast_path"
    assert out["error_type"] == "concept_confusion"
    assert out["confidence"] <= 0.3
    assert out["usage"]["prompt_tokens"] == 0


def test_single_character_answer_is_not_treated_as_blank():
    # "9" is a real numeric attempt and must reach the model rather than the blank fast path.
    assert _is_blank_or_noise("9") is False
    assert _is_blank_or_noise("，。") is True
    assert _is_blank_or_noise("") is True


def test_missing_client_degrades_to_rule_classifier():
    clf = StructuredErrorClassifier(offline=True)
    out = clf.classify("解方程 x²-4=0", "x=2", "x=2 或 x=-2")
    assert out["source"] == "rule_fallback"
    assert out["fallback_reason"] == "no_llm_client"
    assert out["error_type"] == "missing_root"


def test_llm_valid_payload_is_schema_validated_and_returns_usage():
    payload = {
        "error_type": "force_mass_confusion",
        "confidence": 0.91,
        "knowledge_point": "质量与重力的区别",
        "hint": "G=mg，先换算单位再乘 g。",
        "rationale": "学生把质量数值直接当重力。",
    }
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False)))],
        usage=SimpleNamespace(prompt_tokens=800, completion_tokens=90, total_tokens=890),
    )
    client = MagicMock()
    client.chat.completions.create.return_value = resp
    clf = StructuredErrorClassifier(client=client, model="test-model")
    out = clf.classify("2kg 物体重力是多少？", "2N", "20N")
    assert out["source"] == "llm"
    assert out["error_type"] == "force_mass_confusion"
    assert out["usage"]["prompt_tokens"] == 800
    assert out["rationale"]


def test_out_of_taxonomy_error_type_falls_back_to_rules():
    bad = {
        "error_type": "made_up_type",
        "confidence": 0.9,
        "knowledge_point": "某知识点",
        "hint": "某建议",
        "rationale": "x",
    }
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(bad, ensure_ascii=False)))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    client = MagicMock()
    client.chat.completions.create.return_value = resp
    out = StructuredErrorClassifier(client=client, model="test-model").classify(
        "解方程 x²-4=0", "x=2", "x=2 或 x=-2"
    )
    assert out["source"] == "rule_fallback"
    assert out["fallback_reason"].startswith("schema_error")
    assert out["error_type"] == "missing_root"


def test_schema_rejects_confidence_out_of_range():
    try:
        ErrorDiagnosis.model_validate(
            {"error_type": "sign_error", "confidence": 2.0, "knowledge_point": "符号", "hint": "注意符号"}
        )
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError expected
        assert "confidence" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("confidence=2.0 should have been rejected")


def test_api_exception_falls_back_to_rules():
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    out = StructuredErrorClassifier(client=client, model="m").classify("计算 1+1", "3", "2")
    assert out["source"] == "rule_fallback"
    assert out["fallback_reason"].startswith("api_error")


def test_rule_classifier_unchanged_for_legacy_callers():
    out = ErrorClassifier.classify("解方程 x²-4=0", "x=2", "x=2 或 x=-2")
    assert set(out) == {"error_type", "confidence", "knowledge_point", "hint", "description"}
