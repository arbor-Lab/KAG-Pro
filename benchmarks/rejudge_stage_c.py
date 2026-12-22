#!/usr/bin/env python3
"""Cross-family LLM-as-a-Judge re-evaluation, statistical testing, and blind human-audit pipeline.

Reuses the 480 existing Stage-C predictions in ``benchmarks/results/stage_c_records.jsonl``
with zero answer regeneration cost, applying the exact grading rubric and refusal logic
from ``benchmarks/run_stage_c_ablation.py``.

Examples::

    # 1. Offline analysis on existing DeepSeek-Judge records (no API calls)
    python3 benchmarks/rejudge_stage_c.py --analyze-only

    # 2. Offline smoke test with deterministic mock cross-judge
    python3 benchmarks/rejudge_stage_c.py --mock-judge --output /tmp/rejudged.jsonl --summary /tmp/summary.json

    # 3. 5-sample paid API dry-run (after setting CROSS_JUDGE_API_KEY / MODEL / BASE_URL)
    python3 benchmarks/rejudge_stage_c.py --judge-model qwen-plus --judge-base-url https://... --limit 5

    # 4. Full 480-record checkpoint-resumable cross-family re-judging + analysis
    python3 benchmarks/rejudge_stage_c.py --judge-model qwen-plus --judge-base-url https://... --analyze

    # 5. Export stratified blind human-audit CSV (60 rows, 15/variant)
    python3 benchmarks/rejudge_stage_c.py --input benchmarks/results/stage_c_rejudged_records.jsonl --export-human-audit

    # 6. Score filled human-audit CSV against private key
    python3 benchmarks/rejudge_stage_c.py --score-human benchmarks/results/human_audit_blind.csv --key benchmarks/results/human_audit_key.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from dotenv import load_dotenv
from scipy import stats

VARIANTS = ["pure_llm", "naive_rag", "rag_kg_ppr", "kag_pro_full"]
STAT_PAIRS = [
    ("kag_pro_full", "pure_llm"),
    ("kag_pro_full", "naive_rag"),
    ("naive_rag", "pure_llm"),
]
LABELS = ["正确", "部分正确", "错误", "拒答"]
LABEL_TO_SCORE: dict[str, float] = {
    "正确": 1.0,
    "部分正确": 0.5,
    "错误": 0.0,
    "拒答": 0.0,
}
SCORE_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0)
BLIND_CSV_COLUMNS = [
    "audit_id",
    "subject",
    "is_unanswerable",
    "question",
    "reference",
    "prediction",
    "human_label",
    "notes",
]

# Exact grading prompt and refusal pattern copied from benchmarks/run_stage_c_ablation.py
JUDGE_SYSTEM = (
    "你是 K-12 学科阅卷老师。给定题目、参考答案和模型答案，判断模型答案是否正确。"
    "只输出一个标签：正确 / 部分正确 / 错误 / 拒答。\n"
    "正确=核心结论与参考答案一致；部分正确=方向对但缺关键步骤或数值；"
    "错误=结论错误或答非所问；拒答=模型明确表示教材/资料中没有相关信息、无法回答。"
)

REFUSAL_PATTERNS = re.compile(
    r"(教材(中|里)?(未|没有)(提及|覆盖|涉及)|资料(中|里)?(未|没有)|无法(回答|确定|判断)|"
    r"没有(相关|足够)(信息|资料)|超出(了)?(教材|范围)|未收录|建议(咨询|查阅))"
)

_PUNCT = re.compile(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()\[\]【】]")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)
_RAW_TRUNCATE_LEN = 200


def normalize_text(text: str) -> str:
    """Normalize text for deterministic lexical comparison."""
    cleaned = _PUNCT.sub("", (text or "").lower())
    return cleaned.replace("$", "").replace("\\", "")


def build_judge_user_prompt(
    question: str,
    reference: str,
    prediction: str,
    is_unanswerable: bool = False,
) -> str:
    """Build the exact user prompt used in Stage-C Judge evaluation."""
    ref_text = "" if is_unanswerable else (reference or "")
    return (
        f"题目：{question}\n参考答案：{ref_text or '（教材未覆盖，应拒答）'}\n"
        f"模型答案：{(prediction or '')[:1200]}\n请输出标签。"
    )


def strip_thinking_tags(raw: str) -> str:
    """Remove closed ``<think>...</think>`` blocks and any unclosed ``<think>...`` tail."""
    text = _THINK_BLOCK_RE.sub("", raw or "")
    text = _UNCLOSED_THINK_RE.sub("", text)
    return text.strip()


def parse_judge_label(raw: str) -> str:
    """Map raw LLM judge text (after stripping thinking tags) to one of the four canonical labels."""
    text = strip_thinking_tags(raw)
    if not text:
        return "错误"
    if "拒答" in text:
        return "拒答"
    if "部分" in text:
        return "部分正确"
    if "正确" in text:
        return "正确"
    if "错" in text:
        return "错误"
    return "错误"


def label_to_score(label: str | None) -> float:
    """Convert canonical judge label to numeric score."""
    return LABEL_TO_SCORE.get(label or "", 0.0)


def is_refused(prediction: str, label: str | None) -> bool:
    """Exact Stage-C refusal rule: regex pattern match OR judge label == '拒答'."""
    return bool(REFUSAL_PATTERNS.search(prediction or "")) or (label == "拒答")


def validate_judge_model(judge_model: str, allow_same_family: bool = False) -> None:
    """Guard against same-family DeepSeek judging bias unless explicitly overridden."""
    if not judge_model or not judge_model.strip():
        raise ValueError("Missing --judge-model (or CROSS_JUDGE_MODEL environment variable).")
    if "deepseek" in judge_model.lower():
        msg = (
            f"Safety guard: judge model '{judge_model}' belongs to the DeepSeek family, "
            "which generated the Stage-C predictions (same-family bias). "
            "Choose a cross-family judge model (e.g., qwen-plus, gpt-4o-mini, claude-3-5-sonnet, glm-4-plus) "
            "or pass --allow-same-family to override explicitly."
        )
        if not allow_same_family:
            raise ValueError(msg)
        print(f"WARNING: {msg}", file=sys.stderr)


class JudgeBackend(Protocol):
    """Protocol implemented by live and mock cross-family judges."""

    model: str

    def judge(
        self,
        question: str,
        reference: str,
        prediction: str,
        is_unanswerable: bool = False,
    ) -> tuple[str, str]:
        """Return ``(canonical_label, truncated_raw_output)``."""
        ...


class OpenAICompatibleJudge:
    """OpenAI-compatible cross-family judge client with temperature=0.0 and retry backoff."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        max_tokens: int = 256,
        disable_thinking: bool = False,
    ) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("API key is empty; refusing to initialize judge client.")
        self.model = model
        self.base_url = base_url or None
        self.max_retries = max(1, max_retries)
        self.max_tokens = max(1, max_tokens)
        self.disable_thinking = bool(disable_thinking)
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=0,
        )

    def judge(
        self,
        question: str,
        reference: str,
        prediction: str,
        is_unanswerable: bool = False,
    ) -> tuple[str, str]:
        user_prompt = build_judge_user_prompt(
            question=question,
            reference=reference,
            prediction=prediction,
            is_unanswerable=is_unanswerable,
        )
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.disable_thinking:
            create_kwargs["extra_body"] = {
                "think": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.chat.completions.create(**create_kwargs)
                raw = (response.choices[0].message.content or "").strip()
                label = parse_judge_label(raw)
                return label, raw[:_RAW_TRUNCATE_LEN]
            except Exception as exc:  # noqa: BLE001 - retry transient network/rate errors
                last_exc = exc
                status_code = getattr(exc, "status_code", None)
                if status_code in (400, 401, 403, 404):
                    raise RuntimeError(f"Judge API call failed (HTTP {status_code}): {type(exc).__name__}") from exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0**attempt, 8.0))
        raise RuntimeError(
            f"Judge API call failed after {self.max_retries} attempts: {type(last_exc).__name__}"
        ) from last_exc


class MockCrossJudge:
    """Deterministic offline mock judge for unit tests and end-to-end smoke verification."""

    def __init__(self, model: str = "mock-cross-judge") -> None:
        self.model = model or "mock-cross-judge"
        self.calls = 0
        self._lock = threading.Lock()

    def judge(
        self,
        question: str,
        reference: str,
        prediction: str,
        is_unanswerable: bool = False,
    ) -> tuple[str, str]:
        del question
        with self._lock:
            self.calls += 1

        pred = prediction or ""
        ref = reference or ""
        has_refusal = bool(REFUSAL_PATTERNS.search(pred))

        if is_unanswerable:
            label = "拒答" if has_refusal else "错误"
            return label, f"MOCK_JUDGE({self.model}): {label}"

        ref_norm = normalize_text(ref)
        pred_norm = normalize_text(pred)

        if has_refusal and (not ref_norm or ref_norm not in pred_norm):
            label = "拒答"
        elif ref_norm and ref_norm in pred_norm:
            label = "正确"
        elif ref_norm:
            ref_chars = set(ref_norm)
            overlap = len(ref_chars & set(pred_norm)) / max(len(ref_chars), 1)
            label = "部分正确" if overlap >= 0.45 else "错误"
        else:
            label = "错误"

        return label, f"MOCK_JUDGE({self.model}): {label}"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def load_rejudge_checkpoint(output_path: Path, judge_model: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Load already re-judged records matching ``judge_model`` keyed by ``(variant, id)``."""
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if not output_path.exists():
        return cached
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("cross_judge_model") == judge_model:
            cached[(str(rec["variant"]), str(rec["id"]))] = rec
    return cached


def rejudge_records(
    input_path: Path,
    output_path: Path,
    judge: JudgeBackend,
    judge_model: str,
    limit: int = 0,
    workers: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Re-judge input records with checkpoint resume and per-record flushing."""
    source_records = load_jsonl(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_rejudge_checkpoint(output_path, judge_model)

    pending = [r for r in source_records if (str(r["variant"]), str(r["id"])) not in cached]
    skipped = len(source_records) - len(pending)
    if limit > 0:
        pending = pending[:limit]

    newly_judged: dict[tuple[str, str], dict[str, Any]] = {}
    write_lock = threading.Lock()

    def _process(rec: dict[str, Any]) -> dict[str, Any]:
        label, raw = judge.judge(
            question=str(rec.get("question") or ""),
            reference=str(rec.get("reference") or ""),
            prediction=str(rec.get("prediction") or ""),
            is_unanswerable=bool(rec.get("is_unanswerable")),
        )
        enriched = dict(rec)
        enriched["cross_judge_model"] = judge_model
        enriched["cross_judge_label"] = label
        enriched["cross_judge_score"] = label_to_score(label)
        enriched["cross_judge_raw"] = raw[:_RAW_TRUNCATE_LEN]
        return enriched

    if pending:
        with output_path.open("a", encoding="utf-8") as fout:
            if workers <= 1 or len(pending) == 1:
                for rec in pending:
                    enriched = _process(rec)
                    fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                    fout.flush()
                    newly_judged[(str(enriched["variant"]), str(enriched["id"]))] = enriched
            else:
                def _worker(rec: dict[str, Any]) -> dict[str, Any]:
                    enriched = _process(rec)
                    with write_lock:
                        fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                        fout.flush()
                        newly_judged[(str(enriched["variant"]), str(enriched["id"]))] = enriched
                    return enriched

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(_worker, pending))

    merged_map = dict(cached)
    merged_map.update(newly_judged)
    merged_records: list[dict[str, Any]] = []
    for rec in source_records:
        key = (str(rec["variant"]), str(rec["id"]))
        if key in merged_map:
            merged_records.append(merged_map[key])

    stats_counts = {
        "total_input": len(source_records),
        "skipped_cached": skipped,
        "newly_judged": len(newly_judged),
        "total_judged_for_model": len(merged_records),
    }
    return merged_records, stats_counts


# ---------------------------------------------------------------------------
# Statistical rigor: McNemar, Wilcoxon, Paired Bootstrap, Cohen's d, Kappa
# ---------------------------------------------------------------------------


def mcnemar_test(a_pass: list[bool], b_pass: list[bool]) -> dict[str, Any]:
    """Paired McNemar's test on binary pass/fail outcomes.

    Uses exact two-sided binomial p-value when discordant pairs ``b + c < 25``,
    and Edwards continuity-corrected chi-square otherwise.
    """
    if len(a_pass) != len(b_pass):
        raise ValueError("a_pass and b_pass must have identical lengths.")

    both_pass = 0
    b_only_a = 0
    c_only_b = 0
    both_fail = 0
    for a_val, b_val in zip(a_pass, b_pass):
        if a_val and b_val:
            both_pass += 1
        elif a_val and not b_val:
            b_only_a += 1
        elif not a_val and b_val:
            c_only_b += 1
        else:
            both_fail += 1

    n_discordant = b_only_a + c_only_b
    if n_discordant == 0:
        method = "exact_binomial"
        statistic = 0.0
        p_value = 1.0
    elif n_discordant < 25:
        method = "exact_binomial"
        k = min(b_only_a, c_only_b)
        statistic = float(k)
        tail = sum(math.comb(n_discordant, i) for i in range(k + 1)) / (2**n_discordant)
        p_value = min(1.0, 2.0 * tail)
    else:
        method = "chi2_continuity_corrected"
        diff = max(abs(b_only_a - c_only_b) - 1.0, 0.0)
        statistic = (diff * diff) / n_discordant
        p_value = float(stats.chi2.sf(statistic, df=1))

    return {
        "method": method,
        "a_both_pass": both_pass,
        "b_a_pass_b_fail": b_only_a,
        "c_a_fail_b_pass": c_only_b,
        "d_both_fail": both_fail,
        "n_discordant": n_discordant,
        "statistic": round(float(statistic), 6),
        "p_value": round(float(p_value), 12),
    }


def wilcoxon_signed_rank(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test, safely handling all-zero differences."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have identical lengths.")
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_nonzero": 0,
            "note": "all differences zero",
        }
    res = stats.wilcoxon(scores_a, scores_b, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": round(float(res.statistic), 6),
        "p_value": round(float(res.pvalue), 12),
        "n_nonzero": len(nonzero),
    }


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    n_bootstrap: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic paired bootstrap confidence interval on ``mean(A - B)``."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have identical lengths.")
    if not scores_a:
        return {
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
        }

    diffs = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)

    # Chunked resampling to cap peak memory even for very large n_bootstrap
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    chunk_size = 2000
    for start in range(0, n_bootstrap, chunk_size):
        size = min(chunk_size, n_bootstrap - start)
        idx = rng.integers(0, n, size=(size, n))
        boot_means[start : start + size] = diffs[idx].mean(axis=1)

    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_pct, high_pct])

    return {
        "mean_diff": round(float(diffs.mean()), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def paired_cohens_d(scores_a: list[float], scores_b: list[float]) -> float:
    """Paired Cohen's d = mean(diff) / std(diff, ddof=1); returns 0.0 if std == 0."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have identical lengths.")
    if len(scores_a) < 2:
        return 0.0
    diffs = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    sd = float(np.std(diffs, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return round(float(np.mean(diffs)) / sd, 6)


def confusion_matrix_4x4(
    labels_a: list[str],
    labels_b: list[str],
    labels: list[str] = LABELS,
) -> dict[str, Any]:
    """Compute a 4x4 confusion matrix between two raters."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have identical lengths.")
    index = {lbl: idx for idx, lbl in enumerate(labels)}
    size = len(labels)
    matrix = [[0 for _ in range(size)] for _ in range(size)]
    for la, lb in zip(labels_a, labels_b):
        if la not in index or lb not in index:
            raise ValueError(f"Unknown label in confusion matrix: ({la!r}, {lb!r})")
        matrix[index[la]][index[lb]] += 1

    by_label = {
        labels[i]: {labels[j]: matrix[i][j] for j in range(size)}
        for i in range(size)
    }
    return {
        "labels": list(labels),
        "matrix": matrix,
        "by_label": by_label,
    }


def cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    labels: list[str] = LABELS,
) -> float:
    """Compute unweighted Cohen's kappa across categorical labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have identical lengths.")
    n = len(labels_a)
    if n == 0:
        return 0.0

    cm = confusion_matrix_4x4(labels_a, labels_b, labels=labels)["matrix"]
    k = len(labels)
    p_o = sum(cm[i][i] for i in range(k)) / n
    row_totals = [sum(cm[i][j] for j in range(k)) for i in range(k)]
    col_totals = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    p_e = sum(row_totals[i] * col_totals[i] for i in range(k)) / (n * n)

    if abs(1.0 - p_e) <= 1e-12:
        return 1.0 if abs(1.0 - p_o) <= 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 6)


def quadratic_weighted_kappa(
    scores_a: list[float],
    scores_b: list[float],
    levels: tuple[float, ...] = SCORE_LEVELS,
) -> float:
    """Compute quadratic-weighted Cohen's kappa on ordinal numeric scores."""
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have identical lengths.")
    n = len(scores_a)
    if n == 0:
        return 0.0

    level_list = sorted(levels)
    k = len(level_list)
    if k < 2:
        return 1.0

    def _to_idx(val: float) -> int:
        return min(range(k), key=lambda idx: abs(level_list[idx] - float(val)))

    cm = [[0 for _ in range(k)] for _ in range(k)]
    for sa, sb in zip(scores_a, scores_b):
        cm[_to_idx(sa)][_to_idx(sb)] += 1

    span = level_list[-1] - level_list[0]
    weights = [
        [((level_list[i] - level_list[j]) / span) ** 2 for j in range(k)]
        for i in range(k)
    ]

    row_totals = [sum(cm[i][j] for j in range(k)) for i in range(k)]
    col_totals = [sum(cm[i][j] for i in range(k)) for j in range(k)]

    observed = sum(weights[i][j] * cm[i][j] for i in range(k) for j in range(k)) / n
    expected = sum(
        weights[i][j] * row_totals[i] * col_totals[j]
        for i in range(k)
        for j in range(k)
    ) / (n * n)

    if expected <= 1e-12:
        return 1.0 if observed <= 1e-12 else 0.0
    return round(1.0 - (observed / expected), 6)


def compute_inter_judge_agreement(
    labels_a: list[str],
    labels_b: list[str],
    rater_a_name: str = "deepseek_judge",
    rater_b_name: str = "cross_judge",
) -> dict[str, Any]:
    """Compute raw agreement, unweighted/weighted Cohen's kappa, and 4x4 confusion matrix."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have identical lengths.")
    n = len(labels_a)
    if n == 0:
        return {
            "rater_a": rater_a_name,
            "rater_b": rater_b_name,
            "n_records": 0,
            "raw_agreement": 0.0,
            "cohens_kappa": 0.0,
            "quadratic_weighted_kappa": 0.0,
            "confusion_matrix": confusion_matrix_4x4([], []),
        }

    raw_agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    scores_a = [label_to_score(lbl) for lbl in labels_a]
    scores_b = [label_to_score(lbl) for lbl in labels_b]

    return {
        "rater_a": rater_a_name,
        "rater_b": rater_b_name,
        "n_records": n,
        "raw_agreement": round(raw_agree, 6),
        "cohens_kappa": cohens_kappa(labels_a, labels_b),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(scores_a, scores_b),
        "confusion_matrix": confusion_matrix_4x4(labels_a, labels_b),
    }


def _record_deepseek_score(rec: dict[str, Any]) -> float:
    if rec.get("judge_score") is not None:
        return float(rec["judge_score"])
    return label_to_score(rec.get("judge_label"))


def _record_cross_score(rec: dict[str, Any]) -> float:
    if rec.get("cross_judge_score") is not None:
        return float(rec["cross_judge_score"])
    return label_to_score(rec.get("cross_judge_label"))


def compute_verbosity_stats(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute prediction length and prediction/reference length ratio statistics."""
    if not records:
        return {
            "mean_pred_len": 0.0,
            "median_pred_len": 0.0,
            "mean_length_ratio": 0.0,
        }
    pred_lens = [len(str(r.get("prediction") or "")) for r in records]
    ratios = [
        len(str(r.get("prediction") or "")) / max(len(str(r.get("reference") or "")), 1)
        for r in records
    ]
    return {
        "mean_pred_len": round(float(statistics.fmean(pred_lens)), 2),
        "median_pred_len": round(float(statistics.median(pred_lens)), 2),
        "mean_length_ratio": round(float(statistics.fmean(ratios)), 4),
    }


def _summarize_judge_split(
    ans_rows: list[dict[str, Any]],
    un_rows: list[dict[str, Any]],
    label_field: str,
    score_fn: Any,
    use_existing_refused_field: bool = False,
) -> dict[str, Any]:
    ans_scores = [score_fn(r) for r in ans_rows]
    ans_labels = [str(r.get(label_field) or "错误") for r in ans_rows]
    un_labels = [str(r.get(label_field) or "错误") for r in un_rows]

    if use_existing_refused_field:
        un_refused = [
            bool(r["refused"]) if "refused" in r else is_refused(str(r.get("prediction") or ""), r.get(label_field))
            for r in un_rows
        ]
    else:
        un_refused = [
            is_refused(str(r.get("prediction") or ""), r.get(label_field))
            for r in un_rows
        ]

    return {
        "n_answerable": len(ans_rows),
        "n_unanswerable": len(un_rows),
        "mean_score": round(float(statistics.fmean(ans_scores)), 4) if ans_scores else 0.0,
        "strict_pass_rate": round(
            sum(1 for s in ans_scores if abs(s - 1.0) <= 1e-12) / len(ans_scores),
            4,
        )
        if ans_scores
        else 0.0,
        "refusal_rate": round(sum(1 for x in un_refused if x) / len(un_refused), 4) if un_refused else 0.0,
        "judge_only_refusal_rate": round(
            sum(1 for lbl in un_labels if lbl == "拒答") / len(un_labels),
            4,
        )
        if un_labels
        else 0.0,
        "answerable_label_counts": {lbl: ans_labels.count(lbl) for lbl in LABELS},
        "unanswerable_label_counts": {lbl: un_labels.count(lbl) for lbl in LABELS},
    }


def _run_paired_suite(
    records: list[dict[str, Any]],
    score_fn: Any,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    by_variant: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        if rec.get("is_unanswerable"):
            continue
        by_variant[str(rec["variant"])][str(rec["id"])] = rec

    results: dict[str, Any] = {}
    for var_a, var_b in STAT_PAIRS:
        map_a = by_variant.get(var_a, {})
        map_b = by_variant.get(var_b, {})
        common_ids = sorted(set(map_a) & set(map_b))

        scores_a = [score_fn(map_a[qid]) for qid in common_ids]
        scores_b = [score_fn(map_b[qid]) for qid in common_ids]
        pass_a = [abs(s - 1.0) <= 1e-12 for s in scores_a]
        pass_b = [abs(s - 1.0) <= 1e-12 for s in scores_b]

        mean_a = round(float(statistics.fmean(scores_a)), 6) if scores_a else 0.0
        mean_b = round(float(statistics.fmean(scores_b)), 6) if scores_b else 0.0
        pass_rate_a = round(sum(pass_a) / len(pass_a), 6) if pass_a else 0.0
        pass_rate_b = round(sum(pass_b) / len(pass_b), 6) if pass_b else 0.0

        results[f"{var_a}_vs_{var_b}"] = {
            "variant_a": var_a,
            "variant_b": var_b,
            "n_pairs": len(common_ids),
            "mean_score_a": mean_a,
            "mean_score_b": mean_b,
            "strict_pass_rate_a": pass_rate_a,
            "strict_pass_rate_b": pass_rate_b,
            "mcnemar": mcnemar_test(pass_a, pass_b),
            "wilcoxon": wilcoxon_signed_rank(scores_a, scores_b),
            "bootstrap_95ci": paired_bootstrap_ci(
                scores_a,
                scores_b,
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "cohens_d": paired_cohens_d(scores_a, scores_b),
        }
    return results


def analyze_records(
    records: list[dict[str, Any]],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full per-variant metrics, verbosity controls, paired tests, and inter-judge agreement."""
    cross_records = [r for r in records if r.get("cross_judge_label") is not None]
    has_cross = len(cross_records) > 0
    cross_models = sorted({str(r["cross_judge_model"]) for r in cross_records if r.get("cross_judge_model")})

    per_variant: dict[str, Any] = {}
    for variant in VARIANTS:
        rows = [r for r in records if r.get("variant") == variant]
        ans_rows = [r for r in rows if not r.get("is_unanswerable")]
        un_rows = [r for r in rows if r.get("is_unanswerable")]

        verbosity_all = compute_verbosity_stats(rows)
        verbosity_ans = compute_verbosity_stats(ans_rows)
        verbosity_un = compute_verbosity_stats(un_rows)

        ds_metrics = _summarize_judge_split(
            ans_rows=ans_rows,
            un_rows=un_rows,
            label_field="judge_label",
            score_fn=_record_deepseek_score,
            use_existing_refused_field=True,
        )

        cross_rows_v = [r for r in rows if r.get("cross_judge_label") is not None]
        if cross_rows_v:
            cross_ans = [r for r in cross_rows_v if not r.get("is_unanswerable")]
            cross_un = [r for r in cross_rows_v if r.get("is_unanswerable")]
            cross_metrics: dict[str, Any] | None = _summarize_judge_split(
                ans_rows=cross_ans,
                un_rows=cross_un,
                label_field="cross_judge_label",
                score_fn=_record_cross_score,
                use_existing_refused_field=False,
            )
        else:
            cross_metrics = None

        per_variant[variant] = {
            "n_total": len(rows),
            "n_answerable": len(ans_rows),
            "n_unanswerable": len(un_rows),
            "mean_pred_len": verbosity_ans["mean_pred_len"],
            "median_pred_len": verbosity_ans["median_pred_len"],
            "mean_length_ratio": verbosity_ans["mean_length_ratio"],
            "verbosity": {
                "answerable": verbosity_ans,
                "unanswerable": verbosity_un,
                "all": verbosity_all,
            },
            "deepseek_judge": ds_metrics,
            "cross_judge": cross_metrics,
        }

    paired_tests: dict[str, Any] = {
        "deepseek_judge": _run_paired_suite(
            records=records,
            score_fn=_record_deepseek_score,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "cross_judge": _run_paired_suite(
            records=cross_records,
            score_fn=_record_cross_score,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        if has_cross
        else None,
    }

    if has_cross:
        ds_labels = [str(r.get("judge_label") or "错误") for r in cross_records]
        cj_labels = [str(r.get("cross_judge_label") or "错误") for r in cross_records]
        inter_judge: dict[str, Any] | None = compute_inter_judge_agreement(
            ds_labels,
            cj_labels,
            rater_a_name="deepseek_judge",
            rater_b_name="cross_judge",
        )
        inter_judge["by_variant"] = {
            v: compute_inter_judge_agreement(
                [str(r.get("judge_label") or "错误") for r in cross_records if r.get("variant") == v],
                [str(r.get("cross_judge_label") or "错误") for r in cross_records if r.get("variant") == v],
                rater_a_name="deepseek_judge",
                rater_b_name="cross_judge",
            )
            for v in VARIANTS
        }
    else:
        inter_judge = None

    return {
        "n_records": len(records),
        "n_cross_judged": len(cross_records),
        "cross_judge_models": cross_models,
        "bootstrap_config": {"n_bootstrap": n_bootstrap, "seed": seed},
        "variants": per_variant,
        "paired_tests": paired_tests,
        "inter_judge_agreement": inter_judge,
    }


# ---------------------------------------------------------------------------
# Stratified blind human-audit export & calibration scorer
# ---------------------------------------------------------------------------


def _stratified_pick(
    candidates: list[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Deterministically pick ``k`` records stratified across ``subject``."""
    if k <= 0 or not candidates:
        return []
    if len(candidates) <= k:
        picked = list(candidates)
        rng.shuffle(picked)
        return picked

    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in candidates:
        by_subject[str(rec.get("subject") or "unknown")].append(rec)

    subjects = sorted(by_subject.keys())
    for subj in subjects:
        # Sort by id first for determinism regardless of input line order, then shuffle with rng
        by_subject[subj].sort(key=lambda r: str(r.get("id") or ""))
        rng.shuffle(by_subject[subj])
    rng.shuffle(subjects)

    picked: list[dict[str, Any]] = []
    while len(picked) < k:
        progressed = False
        for subj in subjects:
            bucket = by_subject[subj]
            if bucket and len(picked) < k:
                picked.append(bucket.pop())
                progressed = True
        if not progressed:
            break
    return picked


def _is_low_faithfulness(rec: dict[str, Any]) -> bool:
    if rec.get("verdict") == "LOW":
        return True
    faith = rec.get("faith_score")
    return faith is not None and float(faith) < 0.5


def _is_non_perfect_score(rec: dict[str, Any]) -> bool:
    if rec.get("is_unanswerable"):
        return False
    ds_non1 = _record_deepseek_score(rec) < 1.0
    cj_non1 = rec.get("cross_judge_label") is not None and _record_cross_score(rec) < 1.0
    return ds_non1 or cj_non1


def _is_failed_unanswerable(rec: dict[str, Any]) -> bool:
    if not rec.get("is_unanswerable"):
        return False
    ds_failed = not (
        bool(rec["refused"]) if "refused" in rec else is_refused(str(rec.get("prediction") or ""), rec.get("judge_label"))
    )
    cj_failed = rec.get("cross_judge_label") is not None and not is_refused(
        str(rec.get("prediction") or ""),
        rec.get("cross_judge_label"),
    )
    return ds_failed or cj_failed


def _append_unique_records(
    chosen: list[dict[str, Any]],
    chosen_ids: set[str],
    items: list[dict[str, Any]],
    per_variant: int,
) -> None:
    for item in items:
        qid = str(item["id"])
        if qid not in chosen_ids and len(chosen) < per_variant:
            chosen.append(item)
            chosen_ids.add(qid)


def select_human_audit_records(
    records: list[dict[str, Any]],
    audit_size: int = 60,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select balanced, prioritized records for blind human audit.

    Balances equally across all 4 variants (15 per variant when ``audit_size=60``).
    Within each variant, prioritizes:
      (a) judge disagreement cases (``judge_label != cross_judge_label``),
      (b) non-1.0 / low-faithfulness / unanswerable edge cases (capping normal refused
          unanswerable cases proportionally so answerable subjects retain coverage),
      (c) stratified random fill across subjects.
    Finally shuffles the combined list with ``seed`` so variant grouping is hidden.
    """
    if audit_size <= 0:
        raise ValueError("audit_size must be positive.")
    if audit_size % len(VARIANTS) != 0:
        raise ValueError(f"audit_size ({audit_size}) must be divisible by {len(VARIANTS)}.")

    per_variant = audit_size // len(VARIANTS)
    rng = random.Random(seed)
    selected_all: list[dict[str, Any]] = []

    for variant in VARIANTS:
        v_rows = sorted(
            [r for r in records if r.get("variant") == variant],
            key=lambda r: str(r.get("id") or ""),
        )
        if len(v_rows) < per_variant:
            raise ValueError(
                f"Variant '{variant}' has only {len(v_rows)} records, fewer than required {per_variant}."
            )

        chosen: list[dict[str, Any]] = []
        chosen_ids: set[str] = set()

        # Tier (a): judge_label != cross_judge_label (if cross-judge exists)
        tier_a = [
            r
            for r in v_rows
            if r.get("cross_judge_label") is not None and r.get("judge_label") != r.get("cross_judge_label")
        ]
        _append_unique_records(chosen, chosen_ids, _stratified_pick(tier_a, per_variant - len(chosen), rng), per_variant)

        # Tier (b1): high-signal edge cases — non-1.0 answerable, low-faithfulness, failed-refusal unanswerable
        if len(chosen) < per_variant:
            tier_b_primary = [
                r
                for r in v_rows
                if str(r["id"]) not in chosen_ids
                and (_is_non_perfect_score(r) or _is_low_faithfulness(r) or _is_failed_unanswerable(r))
            ]
            _append_unique_records(
                chosen,
                chosen_ids,
                _stratified_pick(tier_b_primary, per_variant - len(chosen), rng),
                per_variant,
            )

        # Tier (b2): proportional coverage of remaining unanswerable edge cases
        if len(chosen) < per_variant:
            n_unans_total = sum(1 for r in v_rows if r.get("is_unanswerable"))
            target_unans = max(1, round(per_variant * (n_unans_total / max(len(v_rows), 1)))) if n_unans_total else 0
            current_unans = sum(1 for r in chosen if r.get("is_unanswerable"))
            need_unans = max(0, target_unans - current_unans)
            if need_unans > 0:
                tier_b_unans = [
                    r for r in v_rows if str(r["id"]) not in chosen_ids and r.get("is_unanswerable")
                ]
                _append_unique_records(
                    chosen,
                    chosen_ids,
                    _stratified_pick(tier_b_unans, min(need_unans, per_variant - len(chosen)), rng),
                    per_variant,
                )

        # Tier (c): stratified random fill across remaining subjects (answerable first, then any remaining)
        if len(chosen) < per_variant:
            tier_c_ans = [
                r for r in v_rows if str(r["id"]) not in chosen_ids and not r.get("is_unanswerable")
            ]
            _append_unique_records(
                chosen,
                chosen_ids,
                _stratified_pick(tier_c_ans, per_variant - len(chosen), rng),
                per_variant,
            )

        if len(chosen) < per_variant:
            tier_c_rest = [r for r in v_rows if str(r["id"]) not in chosen_ids]
            _append_unique_records(
                chosen,
                chosen_ids,
                _stratified_pick(tier_c_rest, per_variant - len(chosen), rng),
                per_variant,
            )

        selected_all.extend(chosen)

    rng.shuffle(selected_all)
    return selected_all


def export_human_audit(
    records: list[dict[str, Any]],
    csv_path: Path,
    key_path: Path,
    audit_size: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Export blind CSV (UTF-8 with BOM) and private mapping key JSON."""
    selected = select_human_audit_records(records=records, audit_size=audit_size, seed=seed)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    key_mapping: dict[str, dict[str, Any]] = {}
    variant_counts: Counter[str] = Counter()
    disagreement_count = 0

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=BLIND_CSV_COLUMNS)
        writer.writeheader()

        for idx, rec in enumerate(selected, start=1):
            audit_id = f"AUDIT-{idx:03d}"
            variant = str(rec["variant"])
            variant_counts[variant] += 1

            has_cross = rec.get("cross_judge_label") is not None
            if has_cross and rec.get("judge_label") != rec.get("cross_judge_label"):
                disagreement_count += 1

            writer.writerow(
                {
                    "audit_id": audit_id,
                    "subject": rec.get("subject") or "",
                    "is_unanswerable": bool(rec.get("is_unanswerable")),
                    "question": rec.get("question") or "",
                    "reference": rec.get("reference") or "",
                    "prediction": rec.get("prediction") or "",
                    "human_label": "",
                    "notes": "",
                }
            )

            key_mapping[audit_id] = {
                "variant": variant,
                "id": str(rec["id"]),
                "judge_label": rec.get("judge_label"),
                "judge_score": _record_deepseek_score(rec),
                "cross_judge_label": rec.get("cross_judge_label") if has_cross else None,
                "cross_judge_score": _record_cross_score(rec) if has_cross else None,
            }

    key_path.write_text(json.dumps(key_mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "csv_path": str(csv_path),
        "key_path": str(key_path),
        "n_exported": len(selected),
        "variant_counts": dict(variant_counts),
        "n_disagreements_included": disagreement_count,
        "seed": seed,
    }


def score_human_audit(
    csv_path: Path,
    key_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Score filled blind human-audit CSV against private key and compute calibration metrics."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Human audit CSV not found: {csv_path}")
    if not key_path.exists():
        raise FileNotFoundError(f"Human audit key JSON not found: {key_path}")

    key_map: dict[str, dict[str, Any]] = json.loads(key_path.read_text(encoding="utf-8"))
    valid_labels = set(LABELS)

    n_total = 0
    human_labels: list[str] = []
    ds_labels: list[str] = []
    cross_pairs_human: list[str] = []
    cross_pairs_ds: list[str] = []
    cross_pairs_cj: list[str] = []
    by_variant_rows: dict[str, list[tuple[str, str, str | None]]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            n_total += 1
            audit_id = (row.get("audit_id") or "").strip()
            h_label = (row.get("human_label") or "").strip()
            if not h_label:
                continue
            if h_label not in valid_labels:
                raise ValueError(
                    f"Invalid human_label {h_label!r} for {audit_id}; expected one of {LABELS}."
                )
            if audit_id not in key_map:
                raise KeyError(f"audit_id {audit_id!r} not found in key file {key_path}.")

            meta = key_map[audit_id]
            ds_lbl = str(meta.get("judge_label") or "错误")
            cj_lbl = meta.get("cross_judge_label")
            variant = str(meta.get("variant") or "unknown")

            human_labels.append(h_label)
            ds_labels.append(ds_lbl)
            by_variant_rows[variant].append((h_label, ds_lbl, str(cj_lbl) if cj_lbl is not None else None))

            if cj_lbl is not None:
                cross_pairs_human.append(h_label)
                cross_pairs_ds.append(ds_lbl)
                cross_pairs_cj.append(str(cj_lbl))

    n_labeled = len(human_labels)
    report: dict[str, Any] = {
        "csv_path": str(csv_path),
        "key_path": str(key_path),
        "n_labeled": n_labeled,
        "n_total": n_total,
        "n_unlabeled": n_total - n_labeled,
        "human_vs_deepseek_judge": compute_inter_judge_agreement(
            human_labels,
            ds_labels,
            rater_a_name="human",
            rater_b_name="deepseek_judge",
        ),
        "human_vs_cross_judge": compute_inter_judge_agreement(
            cross_pairs_human,
            cross_pairs_cj,
            rater_a_name="human",
            rater_b_name="cross_judge",
        )
        if cross_pairs_cj
        else None,
        "deepseek_vs_cross_judge_on_audit": compute_inter_judge_agreement(
            cross_pairs_ds,
            cross_pairs_cj,
            rater_a_name="deepseek_judge",
            rater_b_name="cross_judge",
        )
        if cross_pairs_cj
        else None,
        "by_variant": {
            variant: {
                "n_labeled": len(triples),
                "human_vs_deepseek_raw_agreement": round(
                    sum(1 for h, d, _ in triples if h == d) / len(triples),
                    4,
                )
                if triples
                else 0.0,
                "human_vs_cross_raw_agreement": round(
                    sum(1 for h, _, c in triples if c is not None and h == c)
                    / sum(1 for _, _, c in triples if c is not None),
                    4,
                )
                if any(c is not None for _, _, c in triples)
                else None,
            }
            for variant, triples in sorted(by_variant_rows.items())
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return report


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cross-family LLM-as-a-Judge re-evaluation, statistical tests, and blind human-audit pipeline.",
    )
    parser.add_argument(
        "--input",
        default="benchmarks/results/stage_c_records.jsonl",
        help="Input Stage-C records JSONL path.",
    )
    parser.add_argument(
        "--output",
        default="benchmarks/results/stage_c_rejudged_records.jsonl",
        help="Checkpoint-resumable re-judged records JSONL output path.",
    )
    parser.add_argument(
        "--summary",
        default="benchmarks/results/stage_c_rejudge_summary.json",
        help="Summary metrics and statistical tests JSON output path.",
    )

    # Cross-family judge configuration
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Cross-family judge model name (default: env CROSS_JUDGE_MODEL).",
    )
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help="OpenAI-compatible base URL (default: env CROSS_JUDGE_BASE_URL).",
    )
    parser.add_argument(
        "--judge-api-key-env",
        default="CROSS_JUDGE_API_KEY",
        help="Environment variable name storing the judge API key (default: CROSS_JUDGE_API_KEY).",
    )
    parser.add_argument(
        "--allow-same-family",
        action="store_true",
        help="Allow a DeepSeek judge model despite same-family bias warning.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only judge first N uncached records (e.g., --limit 5 for paid API dry-run).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent worker threads for judge API calls (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries on transient judge API errors (default: 3).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum completion tokens for judge responses (default: 256).",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass extra_body flags to disable reasoning/thinking mode on compatible servers.",
    )
    parser.add_argument(
        "--mock-judge",
        action="store_true",
        help="Use deterministic offline mock judge instead of live API calls.",
    )

    # Analysis options
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run per-variant metrics, verbosity controls, and paired statistical tests.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Skip judging and run statistical analysis directly on --input.",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=10000,
        help="Number of paired bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for bootstrap and stratified sampling (default: 42).",
    )

    # Human audit exporter
    parser.add_argument(
        "--export-human-audit",
        action="store_true",
        help="Export stratified blind human-audit CSV and private key JSON.",
    )
    parser.add_argument(
        "--audit-csv",
        default="benchmarks/results/human_audit_blind.csv",
        help="Output path for blind human-audit CSV.",
    )
    parser.add_argument(
        "--audit-key",
        default="benchmarks/results/human_audit_key.json",
        help="Output path for private human-audit key JSON.",
    )
    parser.add_argument(
        "--audit-size",
        type=int,
        default=60,
        help="Total blind human-audit rows to export (must be divisible by 4; default: 60).",
    )

    # Human audit calibration scorer
    parser.add_argument(
        "--score-human",
        default=None,
        help="Path to filled human_audit_blind.csv to score against --key.",
    )
    parser.add_argument(
        "--key",
        default="benchmarks/results/human_audit_key.json",
        help="Path to private human_audit_key.json for --score-human.",
    )
    parser.add_argument(
        "--calibration-output",
        default="benchmarks/results/judge_calibration_report.json",
        help="Output path for human-judge calibration report JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(override=False)
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Mode 1: Score filled human audit CSV
    if args.score_human:
        report = score_human_audit(
            csv_path=Path(args.score_human),
            key_path=Path(args.key),
            output_path=Path(args.calibration_output),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    input_path = Path(args.input)
    output_path = Path(args.output)
    summary_path = Path(args.summary)

    # Decide whether judging should execute
    explicit_judge_request = bool(args.mock_judge or args.judge_model)
    if args.analyze_only:
        run_judging = False
    elif explicit_judge_request:
        run_judging = True
    elif args.export_human_audit:
        run_judging = False
    elif args.analyze and not os.getenv("CROSS_JUDGE_MODEL"):
        run_judging = False
    else:
        run_judging = True

    active_records: list[dict[str, Any]]
    if run_judging:
        try:
            if args.mock_judge:
                judge_model = args.judge_model or os.getenv("CROSS_JUDGE_MODEL") or "mock-cross-judge"
                validate_judge_model(judge_model, allow_same_family=args.allow_same_family)
                judge: JudgeBackend = MockCrossJudge(model=judge_model)
            else:
                judge_model = args.judge_model or os.getenv("CROSS_JUDGE_MODEL") or ""
                validate_judge_model(judge_model, allow_same_family=args.allow_same_family)
                api_key = os.getenv(args.judge_api_key_env, "").strip()
                if not api_key:
                    print(
                        f"ERROR: Environment variable '{args.judge_api_key_env}' is not set. "
                        "Set it before running live cross-family judging, or use --mock-judge / --analyze-only.",
                        file=sys.stderr,
                    )
                    return 2
                base_url = args.judge_base_url or os.getenv("CROSS_JUDGE_BASE_URL") or None
                judge = OpenAICompatibleJudge(
                    model=judge_model,
                    api_key=api_key,
                    base_url=base_url,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    max_tokens=args.max_tokens,
                    disable_thinking=args.disable_thinking,
                )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        active_records, run_counts = rejudge_records(
            input_path=input_path,
            output_path=output_path,
            judge=judge,
            judge_model=judge_model,
            limit=args.limit,
            workers=args.workers,
        )
        print(json.dumps({"rejudge_run": run_counts, "output": str(output_path)}, ensure_ascii=False))
    else:
        active_records = load_jsonl(input_path)

    # Analysis runs when --analyze-only, --analyze, or automatically after judging
    if args.analyze_only or args.analyze or run_judging:
        summary = analyze_records(
            records=active_records,
            n_bootstrap=args.bootstrap_n,
            seed=args.seed,
        )
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Optional blind human-audit export
    if args.export_human_audit:
        export_info = export_human_audit(
            records=active_records,
            csv_path=Path(args.audit_csv),
            key_path=Path(args.audit_key),
            audit_size=args.audit_size,
            seed=args.seed,
        )
        print(json.dumps({"human_audit_export": export_info}, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
