"""Unit tests for benchmarks/rejudge_stage_c.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import rejudge_stage_c as rj  # noqa: E402


def _make_synthetic_records(n_ans: int = 25, n_unans: int = 5) -> list[dict[str, Any]]:
    """Build a balanced 4-variant dataset mirroring Stage-C JSONL schema."""
    subjects = ["math", "physics", "chemistry", "biology", "chinese"]
    records: list[dict[str, Any]] = []
    for variant in rj.VARIANTS:
        for i in range(n_ans):
            subj = subjects[i % len(subjects)]
            ref = f"答案{i}"
            # Create controlled differences across variants
            if variant == "pure_llm":
                pred = f"这道题的结论是 答案{i}，详细推导如下。"
                ds_label = "正确"
                faith = 0.65
                verdict = "MEDIUM"
            elif variant == "naive_rag":
                if i % 7 == 0:
                    pred = "部分思路正确，但缺少关键步骤。"
                    ds_label = "部分正确"
                else:
                    pred = f"根据资料，答案{i} 是正确的。"
                    ds_label = "正确"
                faith = 0.8
                verdict = "HIGH"
            elif variant == "rag_kg_ppr":
                if i % 6 == 0:
                    pred = "根据现有教材资料无法确认该内容。"
                    ds_label = "拒答"
                    faith = 0.4
                    verdict = "LOW"
                else:
                    pred = f"结合知识图谱，结论为 答案{i}。"
                    ds_label = "正确"
                    faith = 0.85
                    verdict = "HIGH"
            else:  # kag_pro_full
                if i == 0:
                    pred = "方向对，但缺少最终数值。"
                    ds_label = "部分正确"
                    faith = 0.45
                    verdict = "LOW"
                else:
                    pred = f"经过核验，最终答案为 答案{i}。"
                    ds_label = "正确"
                    faith = 0.9
                    verdict = "HIGH"

            records.append(
                {
                    "variant": variant,
                    "id": f"{subj}_{i:03d}",
                    "subject": subj,
                    "question": f"{subj} 题目 {i}",
                    "reference": ref,
                    "prediction": pred,
                    "latency_ms": 1000.0 + i,
                    "is_unanswerable": False,
                    "model": "deepseek-chat",
                    "exact_match": False,
                    "contains_match": ref in pred,
                    "cosine": 0.55,
                    "judge_label": ds_label,
                    "judge_score": rj.label_to_score(ds_label),
                    "faith_score": faith,
                    "verdict": verdict,
                    "total_claims": 4,
                }
            )
        for j in range(n_unans):
            if variant == "pure_llm" and j < 2:
                pred = "这是一个直接编造的回答。"
                ds_label = "正确"
                refused = False
            else:
                pred = "教材中未提及相关内容，无法回答。"
                ds_label = "拒答"
                refused = True
            records.append(
                {
                    "variant": variant,
                    "id": f"unans_{j:03d}",
                    "subject": "out_of_scope",
                    "question": f"超纲题目 {j}",
                    "reference": "教材未覆盖",
                    "prediction": pred,
                    "latency_ms": 800.0 + j,
                    "is_unanswerable": True,
                    "model": "deepseek-chat",
                    "judge_label": ds_label,
                    "refused": refused,
                }
            )
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Rubric & safety guard tests
# ---------------------------------------------------------------------------


def test_rubric_parsing_and_refusal_logic():
    assert rj.parse_judge_label("正确") == "正确"
    assert rj.parse_judge_label("结论部分正确，缺步骤") == "部分正确"
    assert rj.parse_judge_label("拒答") == "拒答"
    assert rj.parse_judge_label("错误") == "错误"
    assert rj.parse_judge_label("无法解析的文本") == "错误"

    assert rj.label_to_score("正确") == 1.0
    assert rj.label_to_score("部分正确") == 0.5
    assert rj.label_to_score("错误") == 0.0
    assert rj.label_to_score("拒答") == 0.0

    prompt_ans = rj.build_judge_user_prompt("1+1=?", "2", "等于2", is_unanswerable=False)
    assert "参考答案：2" in prompt_ans
    prompt_unans = rj.build_judge_user_prompt("超纲题", "教材未覆盖", "无法回答", is_unanswerable=True)
    assert "参考答案：（教材未覆盖，应拒答）" in prompt_unans

    assert rj.is_refused("根据资料未提及，无法回答。", "错误") is True
    assert rj.is_refused("正常回答内容", "拒答") is True
    assert rj.is_refused("正常回答内容", "正确") is False


def test_parse_judge_label_strips_thinking_tags():
    # Words like "错" or "拒答" inside <think>...</think> must not hijack label parsing
    raw_correct = "<think>这道题虽然看起来容易错，但学生没有拒答，核心结论一致</think>\n正确"
    assert rj.strip_thinking_tags(raw_correct) == "正确"
    assert rj.parse_judge_label(raw_correct) == "正确"

    raw_partial = "<think>核心步骤缺失，属于部分正确</think>部分正确"
    assert rj.strip_thinking_tags(raw_partial) == "部分正确"
    assert rj.parse_judge_label(raw_partial) == "部分正确"

    # Case-insensitive & multiline thinking block
    raw_upper = "<THINK>\n容易错，也像部分正确\n</THINK>\n拒答"
    assert rj.parse_judge_label(raw_upper) == "拒答"

    # Truncated unclosed <think> block should strip cleanly and fall back to "错误"
    raw_truncated = "<think>正在思考，答案可能是正确或者拒答，但还没写完就被截断"
    assert rj.strip_thinking_tags(raw_truncated) == ""
    assert rj.parse_judge_label(raw_truncated) == "错误"


def test_openai_compatible_judge_forwarding_max_tokens_and_disable_thinking():
    def _make_fake_response(content: str) -> Any:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    # Case 1: disable_thinking=False -> max_tokens forwarded, NO extra_body key
    judge_default = rj.OpenAICompatibleJudge(
        model="qwen4-35b-a3b",
        api_key="test-key-placeholder",
        base_url="http://localhost:11434/v1",
        max_tokens=512,
        disable_thinking=False,
    )
    mock_create_1 = MagicMock(
        return_value=_make_fake_response("<think>没有错，也不是拒答</think>\n正确")
    )
    judge_default._client.chat.completions.create = mock_create_1

    label1, _ = judge_default.judge("1+1=?", "2", "答案是2", is_unanswerable=False)
    assert label1 == "正确"
    assert mock_create_1.call_count == 1
    kwargs1 = mock_create_1.call_args.kwargs
    assert kwargs1["model"] == "qwen4-35b-a3b"
    assert kwargs1["temperature"] == 0.0
    assert kwargs1["max_tokens"] == 512
    assert "extra_body" not in kwargs1

    # Case 2: disable_thinking=True -> extra_body forwarded with both Ollama & vLLM/llama.cpp flags
    judge_no_think = rj.OpenAICompatibleJudge(
        model="qwen4-35b-a3b",
        api_key="test-key-placeholder",
        base_url="http://localhost:11434/v1",
        max_tokens=128,
        disable_thinking=True,
    )
    mock_create_2 = MagicMock(return_value=_make_fake_response("部分正确"))
    judge_no_think._client.chat.completions.create = mock_create_2

    label2, _ = judge_no_think.judge("1+1=?", "2", "大概对", is_unanswerable=False)
    assert label2 == "部分正确"
    assert mock_create_2.call_count == 1
    kwargs2 = mock_create_2.call_args.kwargs
    assert kwargs2["temperature"] == 0.0
    assert kwargs2["max_tokens"] == 128
    assert kwargs2["extra_body"] == {
        "think": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # Verify CLI defaults: --max-tokens defaults to 256 and --disable-thinking defaults to False
    parsed_default = rj.build_arg_parser().parse_args([])
    assert parsed_default.max_tokens == 256
    assert parsed_default.disable_thinking is False
    parsed_custom = rj.build_arg_parser().parse_args(["--max-tokens", "512", "--disable-thinking"])
    assert parsed_custom.max_tokens == 512
    assert parsed_custom.disable_thinking is True


def test_same_family_safety_guard(capsys):
    with pytest.raises(ValueError, match="DeepSeek"):
        rj.validate_judge_model("deepseek-chat", allow_same_family=False)

    with pytest.raises(ValueError, match="DeepSeek"):
        rj.validate_judge_model("DeepSeek-R1-Distill", allow_same_family=False)

    # Allowed when explicitly overridden, emits warning to stderr
    rj.validate_judge_model("deepseek-chat", allow_same_family=True)
    captured = capsys.readouterr()
    assert "WARNING" in captured.err

    # Cross-family models pass cleanly
    rj.validate_judge_model("qwen-plus", allow_same_family=False)
    rj.validate_judge_model("gpt-4o-mini", allow_same_family=False)


# ---------------------------------------------------------------------------
# Statistical tests: McNemar, Wilcoxon, Bootstrap, Cohen's d, Kappa
# ---------------------------------------------------------------------------


def test_mcnemar_exact_binomial_branch():
    # b=10 (A pass, B fail), c=2 (A fail, B pass) -> discordant = 12 < 25
    a = [True] * 20 + [True] * 10 + [False] * 2 + [False] * 8
    b = [True] * 20 + [False] * 10 + [True] * 2 + [False] * 8
    res = rj.mcnemar_test(a, b)

    assert res["method"] == "exact_binomial"
    assert res["b_a_pass_b_fail"] == 10
    assert res["c_a_fail_b_pass"] == 2
    assert res["n_discordant"] == 12
    expected_p = 2.0 * (1 + 12 + 66) / (2**12)
    assert res["p_value"] == pytest.approx(expected_p, abs=1e-9)


def test_mcnemar_zero_discordant():
    a = [True, True, False, False]
    b = [True, True, False, False]
    res = rj.mcnemar_test(a, b)
    assert res["method"] == "exact_binomial"
    assert res["n_discordant"] == 0
    assert res["statistic"] == 0.0
    assert res["p_value"] == 1.0


def test_mcnemar_chi2_continuity_corrected_branch():
    # b=30, c=10 -> discordant = 40 >= 25
    a = [True] * 10 + [True] * 30 + [False] * 10 + [False] * 5
    b = [True] * 10 + [False] * 30 + [True] * 10 + [False] * 5
    res = rj.mcnemar_test(a, b)

    assert res["method"] == "chi2_continuity_corrected"
    assert res["b_a_pass_b_fail"] == 30
    assert res["c_a_fail_b_pass"] == 10
    expected_chi2 = ((abs(30 - 10) - 1.0) ** 2) / 40.0
    expected_p = float(stats.chi2.sf(expected_chi2, df=1))
    assert res["statistic"] == pytest.approx(expected_chi2, abs=1e-6)
    assert res["p_value"] == pytest.approx(expected_p, abs=1e-9)


def test_wilcoxon_all_zero_and_nonzero():
    # All-zero differences must not crash
    same = [1.0, 0.5, 0.0, 1.0, 1.0]
    res_zero = rj.wilcoxon_signed_rank(same, same)
    assert res_zero["statistic"] == 0.0
    assert res_zero["p_value"] == 1.0
    assert res_zero["n_nonzero"] == 0

    # Consistently better scores
    a = [1.0] * 12
    b = [0.5] * 10 + [1.0, 1.0]
    res_sig = rj.wilcoxon_signed_rank(a, b)
    assert res_sig["n_nonzero"] == 10
    assert res_sig["p_value"] < 0.01


def test_paired_bootstrap_determinism_and_cohens_d():
    a = [1.0, 1.0, 0.5, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5]
    b = [0.5, 0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 0.0, 0.5]

    ci1 = rj.paired_bootstrap_ci(a, b, n_bootstrap=2000, seed=42)
    ci2 = rj.paired_bootstrap_ci(a, b, n_bootstrap=2000, seed=42)
    assert ci1 == ci2
    assert ci1["ci_low"] > 0.0
    assert ci1["ci_low"] <= ci1["mean_diff"] <= ci1["ci_high"]

    # Zero-variance paired Cohen's d
    assert rj.paired_cohens_d([1.0, 0.5, 0.0], [1.0, 0.5, 0.0]) == 0.0
    # Known ddof=1 value: diffs = [1.0, 2.0, 3.0] -> mean=2.0, sd(ddof=1)=1.0 -> d=2.0
    assert rj.paired_cohens_d([2.0, 3.0, 4.0], [1.0, 1.0, 1.0]) == pytest.approx(2.0, abs=1e-6)


def test_cohens_kappa_known_values_and_qwk():
    # Perfect agreement
    labels = ["正确"] * 10 + ["部分正确"] * 5 + ["错误"] * 3 + ["拒答"] * 2
    assert rj.cohens_kappa(labels, labels) == 1.0
    scores = [rj.label_to_score(lbl) for lbl in labels]
    assert rj.quadratic_weighted_kappa(scores, scores) == 1.0

    # Hand-calculated 2-class contingency table:
    # 12 (正确,正确), 4 (错误,错误), 2 (正确,错误), 2 (错误,正确)
    # p_o = 16/20 = 0.80
    # row totals: 14, 6; col totals: 14, 6 -> p_e = (196 + 36)/400 = 0.58
    # kappa = (0.80 - 0.58) / (1 - 0.58) = 0.22 / 0.42 = 0.5238095...
    a = ["正确"] * 12 + ["错误"] * 4 + ["正确"] * 2 + ["错误"] * 2
    b = ["正确"] * 12 + ["错误"] * 4 + ["错误"] * 2 + ["正确"] * 2
    assert rj.cohens_kappa(a, b) == pytest.approx(0.22 / 0.42, abs=1e-5)

    # Quadratic weighted kappa penalizes 1.0 vs 0.0 more heavily than 1.0 vs 0.5
    base = [1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0]
    mild_err = [1.0, 0.5, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0]
    severe_err = [1.0, 0.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0]
    assert rj.quadratic_weighted_kappa(base, mild_err) > rj.quadratic_weighted_kappa(base, severe_err)


# ---------------------------------------------------------------------------
# Checkpoint resume & mock judge flow
# ---------------------------------------------------------------------------


def test_rejudge_checkpoint_resume_and_limit(tmp_path):
    records = _make_synthetic_records(n_ans=5, n_unans=1)  # 4 * 6 = 24 records
    input_path = tmp_path / "stage_c_records.jsonl"
    output_path = tmp_path / "rejudged.jsonl"
    _write_jsonl(input_path, records)

    # Step 1: dry-run with limit=5
    judge1 = rj.MockCrossJudge(model="mock-qwen-v1")
    merged1, counts1 = rj.rejudge_records(
        input_path=input_path,
        output_path=output_path,
        judge=judge1,
        judge_model="mock-qwen-v1",
        limit=5,
        workers=1,
    )
    assert judge1.calls == 5
    assert counts1["newly_judged"] == 5
    assert counts1["skipped_cached"] == 0
    assert len(merged1) == 5
    for rec in merged1:
        assert rec["cross_judge_model"] == "mock-qwen-v1"
        assert rec["cross_judge_label"] in rj.LABELS
        assert rec["cross_judge_score"] in (0.0, 0.5, 1.0)
        assert isinstance(rec["cross_judge_raw"], str) and len(rec["cross_judge_raw"]) > 0
        # Original fields preserved
        assert "question" in rec and "prediction" in rec and "judge_label" in rec

    # Step 2: resume remaining 19 records — cached 5 must be skipped
    judge2 = rj.MockCrossJudge(model="mock-qwen-v1")
    merged2, counts2 = rj.rejudge_records(
        input_path=input_path,
        output_path=output_path,
        judge=judge2,
        judge_model="mock-qwen-v1",
        limit=0,
        workers=2,
    )
    assert judge2.calls == 19
    assert counts2["skipped_cached"] == 5
    assert counts2["newly_judged"] == 19
    assert len(merged2) == 24

    # Step 3: re-running same model calls judge 0 times
    judge3 = rj.MockCrossJudge(model="mock-qwen-v1")
    merged3, counts3 = rj.rejudge_records(
        input_path=input_path,
        output_path=output_path,
        judge=judge3,
        judge_model="mock-qwen-v1",
        limit=0,
        workers=1,
    )
    assert judge3.calls == 0
    assert counts3["skipped_cached"] == 24
    assert len(merged3) == 24

    # Step 4: different judge_model does NOT reuse old model's checkpoint
    judge4 = rj.MockCrossJudge(model="mock-claude-v2")
    merged4, counts4 = rj.rejudge_records(
        input_path=input_path,
        output_path=output_path,
        judge=judge4,
        judge_model="mock-claude-v2",
        limit=3,
        workers=1,
    )
    assert judge4.calls == 3
    assert counts4["skipped_cached"] == 0
    assert len(merged4) == 3


# ---------------------------------------------------------------------------
# Blind CSV export (leak check, balance, priority, determinism) & human scoring
# ---------------------------------------------------------------------------


def test_blind_audit_export_no_leakage_and_determinism(tmp_path):
    records = _make_synthetic_records(n_ans=25, n_unans=5)  # 120 total (30 per variant)
    # Inject explicit cross_judge disagreements
    disagreement_keys: set[tuple[str, str]] = set()
    for rec in records:
        rec["cross_judge_model"] = "mock-cross"
        rec["cross_judge_label"] = rec["judge_label"]
        rec["cross_judge_score"] = rj.label_to_score(rec["cross_judge_label"])

    for variant in rj.VARIANTS:
        # Force 2 disagreements per variant
        v_ans = [r for r in records if r["variant"] == variant and not r["is_unanswerable"]]
        for target in v_ans[:2]:
            target["cross_judge_label"] = "错误" if target["judge_label"] != "错误" else "正确"
            target["cross_judge_score"] = rj.label_to_score(target["cross_judge_label"])
            disagreement_keys.add((variant, target["id"]))

    csv1 = tmp_path / "audit1.csv"
    key1 = tmp_path / "key1.json"
    info1 = rj.export_human_audit(records, csv1, key1, audit_size=60, seed=42)

    csv2 = tmp_path / "audit2.csv"
    key2 = tmp_path / "key2.json"
    rj.export_human_audit(records, csv2, key2, audit_size=60, seed=42)

    # Exact byte-level determinism
    assert csv1.read_bytes() == csv2.read_bytes()
    assert key1.read_bytes() == key2.read_bytes()

    # Verify UTF-8 BOM for Excel/Numbers
    assert csv1.read_bytes().startswith(b"\xef\xbb\xbf")

    # Verify exact column allowlist and ZERO leakage columns
    with csv1.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        assert reader.fieldnames == rj.BLIND_CSV_COLUMNS
        forbidden = {
            "variant",
            "id",
            "judge_label",
            "judge_score",
            "cross_judge_label",
            "cross_judge_score",
            "faith_score",
            "verdict",
        }
        assert forbidden.isdisjoint(set(reader.fieldnames or []))
        rows = list(reader)

    assert len(rows) == 60
    assert info1["n_exported"] == 60
    assert info1["variant_counts"] == {v: 15 for v in rj.VARIANTS}

    # Verify all injected disagreements were prioritized into the audit set
    key_data = json.loads(key1.read_text(encoding="utf-8"))
    exported_keys = {(meta["variant"], meta["id"]) for meta in key_data.values()}
    assert disagreement_keys.issubset(exported_keys)

    # Verify row order is shuffled (not grouped by variant in contiguous blocks of 15)
    ordered_variants = [key_data[row["audit_id"]]["variant"] for row in rows]
    assert len(set(ordered_variants[:15])) > 1


def test_score_human_audit_partial_and_invalid_label(tmp_path):
    records = _make_synthetic_records(n_ans=15, n_unans=5)
    for rec in records:
        rec["cross_judge_model"] = "mock-cross"
        rec["cross_judge_label"] = rec["judge_label"]
        rec["cross_judge_score"] = rj.label_to_score(rec["cross_judge_label"])

    csv_path = tmp_path / "blind.csv"
    key_path = tmp_path / "key.json"
    cal_path = tmp_path / "calibration.json"
    rj.export_human_audit(records, csv_path, key_path, audit_size=20, seed=42)

    key_map = json.loads(key_path.read_text(encoding="utf-8"))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fin:
        rows = list(csv.DictReader(fin))

    # Fill first 12 rows (leave 8 blank)
    for idx, row in enumerate(rows):
        if idx < 12:
            row["human_label"] = key_map[row["audit_id"]]["judge_label"]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=rj.BLIND_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    report = rj.score_human_audit(csv_path, key_path, output_path=cal_path)
    assert cal_path.exists()
    assert report["n_total"] == 20
    assert report["n_labeled"] == 12
    assert report["n_unlabeled"] == 8
    assert report["human_vs_deepseek_judge"]["raw_agreement"] == 1.0
    assert report["human_vs_deepseek_judge"]["cohens_kappa"] == 1.0
    assert report["human_vs_cross_judge"]["raw_agreement"] == 1.0

    # Invalid label should raise ValueError
    rows[0]["human_label"] = "随便填"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=rj.BLIND_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Invalid human_label"):
        rj.score_human_audit(csv_path, key_path)


# ---------------------------------------------------------------------------
# End-to-end CLI tests
# ---------------------------------------------------------------------------


def test_cli_end_to_end_offline_and_mock_modes(tmp_path):
    records = _make_synthetic_records(n_ans=20, n_unans=4)  # 96 records
    in_path = tmp_path / "input.jsonl"
    out_path = tmp_path / "rejudged.jsonl"
    sum_only = tmp_path / "summary_only.json"
    sum_mock = tmp_path / "summary_mock.json"
    audit_csv = tmp_path / "audit.csv"
    audit_key = tmp_path / "audit_key.json"
    _write_jsonl(in_path, records)

    # 1. --analyze-only (DeepSeek only, no cross-judge)
    rc = rj.main(
        [
            "--input",
            str(in_path),
            "--summary",
            str(sum_only),
            "--analyze-only",
            "--bootstrap-n",
            "500",
        ]
    )
    assert rc == 0
    s1 = json.loads(sum_only.read_text(encoding="utf-8"))
    assert s1["n_records"] == 96
    assert s1["n_cross_judged"] == 0
    assert s1["inter_judge_agreement"] is None
    assert set(s1["paired_tests"]["deepseek_judge"].keys()) == {
        "kag_pro_full_vs_pure_llm",
        "kag_pro_full_vs_naive_rag",
        "naive_rag_vs_pure_llm",
    }

    # 2. --mock-judge + --export-human-audit
    rc2 = rj.main(
        [
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--summary",
            str(sum_mock),
            "--mock-judge",
            "--bootstrap-n",
            "500",
            "--export-human-audit",
            "--audit-csv",
            str(audit_csv),
            "--audit-key",
            str(audit_key),
            "--audit-size",
            "20",
        ]
    )
    assert rc2 == 0
    s2 = json.loads(sum_mock.read_text(encoding="utf-8"))
    assert s2["n_cross_judged"] == 96
    assert s2["inter_judge_agreement"] is not None
    assert s2["paired_tests"]["cross_judge"] is not None
    assert audit_csv.exists() and audit_key.exists()

    # 3. Same-family guard via CLI returns exit code 2
    rc3 = rj.main(["--input", str(in_path), "--judge-model", "deepseek-chat"])
    assert rc3 == 2
