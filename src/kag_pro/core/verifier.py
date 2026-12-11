"""Factual consistency verification — check if generated answer is supported by knowledge base.

Two judge modes:
- "llm": LLM-as-judge entailment per claim (支持/中立/矛盾 three-way), using the top-K
  retrieved evidence. Similarity alone cannot detect contradiction.
- "heuristic": original vector-similarity threshold fallback.

Design notes:
- Evidence is aggregated over the top-3 chunks, not just top-1. A single chunk often covers
  only part of a claim (definition in one chunk, example in another), which caused false
  "中立" verdicts on well-supported claims.
- Claims are judged concurrently, and an optional batch mode puts every claim of one answer
  into a single judge call (JSON labels array). A reasoning-model judge costs ~2 s per call,
  so 6 claims serially would add ~12 s to a response.
- The judge model is configurable (`VERIFIER_MODEL`): the verifier does not need a reasoning
  model — a fast chat model with a strict label prompt matches it on accuracy at a fraction of
  the latency.
- When the judge returns empty content (reasoning models can exhaust the token budget before
  emitting a label) the claim falls back to the similarity heuristic instead of silently
  "neutral".
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

from kag_pro.core.embedder import Embedder
from kag_pro.core.vector_store import VectorStore
from kag_pro.utils.config import get_config

_JUDGE_SYSTEM = (
    "你是事实一致性判定器。根据给定的教材证据判断论断是否成立，"
    "只输出三个词之一：支持、中立、矛盾。不要输出任何其他内容。\n"
    "判定标准：\n"
    "- 支持：教材证据包含或语义等价于论断的核心内容，能推出该论断。\n"
    "- 中立：证据未提及论断相关内容，无法证实也无法证伪。\n"
    "- 矛盾：证据明确否定论断（内容相反、数值不符或因果颠倒）。"
)

_JUDGE_PROMPT_TEMPLATE = """\
论断：{claim}

教材证据：
{evidence}

请判断：教材证据是否支持该论断？只回答：支持、中立 或 矛盾。\
"""

_BATCH_SYSTEM = (
    "你是事实一致性判定器。对给定的一组论断逐条判断，每条只给一个标签。"
    "严格输出 JSON：{{\"labels\": [\"支持\"|\"中立\"|\"矛盾\", ...]}}，"
    "labels 的顺序与论断顺序一致，数量必须相等。不要输出任何解释。\n"
    "判定标准：支持=证据能推出该论断；中立=证据未提及；矛盾=证据明确否定该论断。"
)

_BATCH_PROMPT_TEMPLATE = """\
以下共 {n} 条论断，每条后面附有检索到的教材证据。请逐条判断并输出 JSON。

{items}
"""

_LABELS = {"支持": "supported", "中立": "neutral", "矛盾": "contradicted"}


class FactualVerifier:
    """Verify whether LLM-generated claims are supported by the knowledge base."""

    def __init__(
        self,
        vector_store: VectorStore,
        threshold: float = 0.4,
        generator=None,
        judge_mode: str | None = None,
        top_k_evidence: int | None = None,
        judge_workers: int | None = None,
        batch_judge: bool | None = None,
        judge_model: str | None = None,
        nli_judge=None,
    ):
        config = get_config()
        self._store = vector_store
        self._embedder = Embedder()
        self._threshold = threshold
        self._generator = generator
        self._judge_mode = judge_mode or config["verifier_judge_mode"]
        # 64 tokens 对推理模型太紧：思维链长度不稳，实测同一输入会间歇性
        # finish_reason=length 且正文为空，导致论断全被判"中立"。
        self._judge_max_tokens = config["llm_judge_max_tokens"]
        self._judge_workers = judge_workers or config["verifier_judge_workers"]
        self._top_k = top_k_evidence or config["verifier_evidence_top_k"]
        self._batch = config["verifier_batch_judge"] if batch_judge is None else batch_judge
        # Precedence: an explicitly injected generator wins over VERIFIER_MODEL, otherwise
        # tests/benchmarks would silently talk to a real client instead of their fake judge.
        self._judge_model = judge_model or (
            None if generator is not None else (config.get("verifier_model") or None)
        )
        self._dedicated_generator = None
        # Local NLI judge (plan B): zero API cost, slower per claim.
        self._nli = nli_judge

    @property
    def judge(self):
        """Judge generator: a dedicated fast model when `VERIFIER_MODEL` is set."""
        if self._judge_model:
            if self._dedicated_generator is None:
                from kag_pro.core.generator import Generator

                self._dedicated_generator = Generator(model=self._judge_model)
            return self._dedicated_generator
        return self._generator

    def verify(self, question: str, answer: str) -> dict:
        """Verify an answer against the knowledge base.

        Returns: dict with supported, unsupported, contradicted lists,
        faith_score, verdict, judge_mode, details and phase timings.
        """
        claims = self._extract_claims(answer)
        if not claims:
            return {
                "supported": [], "unsupported": [], "contradicted": [],
                "faith_score": 1.0, "verdict": "HIGH",
                "judge_mode": self._judge_mode, "details": "No claims to verify",
                "timings": {"retrieval_ms": 0.0, "judge_ms": 0.0, "total_ms": 0.0},
            }

        t_start = time.perf_counter()
        supported: list[dict] = []
        unsupported: list[dict] = []  # neutral — no evidence found
        contradicted: list[dict] = []  # evidence actively disagrees

        t_ret = time.perf_counter()
        evidence = [self._collect_evidence(claim) for claim in claims]
        retrieval_ms = (time.perf_counter() - t_ret) * 1000

        t_judge = time.perf_counter()
        judged = self._judge_claims(
            claims, [ev for ev, _ in evidence], [score for _, score in evidence]
        )
        judge_ms = (time.perf_counter() - t_judge) * 1000

        for claim, (label, snippet) in zip(claims, judged):
            entry = {"claim": claim}
            if snippet:
                entry["evidence"] = snippet
            if label == "supported":
                supported.append(entry)
            elif label == "contradicted":
                contradicted.append(entry)
            else:
                unsupported.append(entry)

        total = len(claims)
        raw = (len(supported) + 0.5 * len(unsupported)) / total
        # Contradictions are worse than missing evidence — penalize harder
        faith_score = max(0.0, min(1.0, raw - 0.2 * len(contradicted)))
        faith_score = round(faith_score, 3)

        verdict = "HIGH" if faith_score >= 0.8 else ("MEDIUM" if faith_score >= 0.5 else "LOW")

        return {
            "supported": supported,
            "unsupported": unsupported,
            "contradicted": contradicted,
            "faith_score": faith_score,
            "verdict": verdict,
            "judge_mode": self._judge_mode if self.judge else "heuristic",
            "total_claims": total,
            "details": (
                f"{len(supported)}/{total} supported, "
                f"{len(unsupported)} neutral, {len(contradicted)} contradicted"
            ),
            "timings": {
                "retrieval_ms": round(retrieval_ms, 1),
                "judge_ms": round(judge_ms, 1),
                "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
            },
        }

    # === claim / evidence preparation ===

    def _extract_claims(self, text: str) -> list[str]:
        """Extract factual claims from answer text by splitting on sentences."""
        for sep in ["。", "！", "？", "；", "\n"]:
            text = text.replace(sep, "|||")
        parts = [p.strip() for p in text.split("|||") if p.strip()]
        # Filter: keep sentences with factual content (>10 chars)
        claims = []
        for p in parts:
            if len(p) > 10:
                claims.append(p)
        return claims[:8]  # Limit to avoid excessive API calls

    def _collect_evidence(self, claim: str) -> tuple[str, float]:
        """Retrieve top-K chunks for a claim and merge them into one evidence block."""
        hits = self._store.search(query=claim, top_k=max(1, self._top_k), threshold=self._threshold)
        if not hits:
            return "", 0.0
        blocks = []
        for i, hit in enumerate(hits, start=1):
            blocks.append(f"证据{i}（{hit.get('metadata', {}).get('source', '未知来源')}）：{hit['text'][:400]}")
        return "\n".join(blocks), float(hits[0].get("score", 0.0))

    # === judging ===

    def _judge_claims(
        self, claims: list[str], evidences: list[str], scores: list[float],
    ) -> list[tuple[str, str]]:
        """Judge all claims, batching when enabled; returns [(label, evidence_snippet)]."""
        if self._judge_mode == "nli":
            return [self._nli_verdict(claim, ev) for claim, ev in zip(claims, evidences)]
        if self.judge is None or self._judge_mode != "llm":
            return [
                self._heuristic_verdict(ev, score) for ev, score in zip(evidences, scores)
            ]

        if self._batch and len(claims) > 1:
            batched = self._batch_judge(claims, evidences)
            if batched is not None:
                return [
                    (label, ev[:150] if ev else "") for label, ev in zip(batched, evidences)
                ]

        workers = max(1, min(self._judge_workers, len(claims)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self._judge_one, zip(claims, evidences, scores)))

    def _batch_judge(self, claims: list[str], evidences: list[str]) -> list[str] | None:
        """Single call for all claims; returns labels or None when the judge/parse fails."""
        items = []
        for i, (claim, ev) in enumerate(zip(claims, evidences), start=1):
            items.append(f"[{i}] 论断：{claim}\n证据：{ev or '（无检索结果）'}")
        prompt = _BATCH_PROMPT_TEMPLATE.format(n=len(claims), items="\n\n".join(items))
        text, _usage = self._call_judge(_BATCH_SYSTEM, prompt)
        if not (text or "").strip():
            return None
        labels = self._parse_batch(text, len(claims))
        return labels

    @staticmethod
    def _parse_batch(text: str, n: int) -> list[str] | None:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        raw = payload.get("labels")
        if not isinstance(raw, list) or len(raw) != n:
            return None
        labels = []
        for item in raw:
            if item not in _LABELS:
                return None
            labels.append(_LABELS[item])
        return labels

    def _judge_one(self, item: tuple[str, str, float]) -> tuple[str, str]:
        claim, evidence, score = item
        if not evidence:
            return "neutral", ""
        return self._llm_judge(claim, evidence, score)

    def _call_judge(self, system: str, prompt: str) -> tuple[str, dict]:
        gen = self.judge
        detailed = getattr(gen, "call_with_usage", None)
        if callable(detailed):
            return detailed(system=system, user=prompt, temperature=0.0, max_tokens=self._judge_max_tokens)
        return gen.call(system=system, user=prompt, temperature=0.0, max_tokens=self._judge_max_tokens), {}

    def _llm_judge(self, claim: str, evidence: str, score: float) -> tuple[str, str]:
        """LLM-as-judge entailment: 支持 / 中立 / 矛盾 against the merged top-K evidence."""
        try:
            raw, _usage = self._call_judge(
                _JUDGE_SYSTEM, _JUDGE_PROMPT_TEMPLATE.format(claim=claim, evidence=evidence)
            )
        except Exception:
            return self._heuristic_verdict(evidence, score)
        if not (raw or "").strip():
            # 判官没吐字（推理模型耗尽预算等）——退回相似度启发式，
            # 不要默认判"中立"，那会把可支持的论断也一并抹掉。
            return self._heuristic_verdict(evidence, score)
        return self._parse_label(raw), evidence[:150]

    def _nli_verdict(self, claim: str, evidence: str) -> tuple[str, str]:
        """Local NLI judgement over the merged evidence block."""
        if not evidence:
            return "neutral", ""
        judge = self._nli
        if judge is None:
            from kag_pro.core.nli_judge import NLIJudge

            judge = NLIJudge()
            self._nli = judge
        blocks = [b.split("：", 1)[-1] for b in evidence.split("\n证据")]
        try:
            label, _score, idx = judge.judge_blocks([b.strip() for b in blocks if b.strip()], claim)
        except Exception:
            return "neutral", evidence[:150]
        return label, evidence[:150]

    @staticmethod
    def _parse_label(raw: str) -> str:
        if "矛盾" in raw and "不矛盾" not in raw:
            return "contradicted"
        if "不支持" not in raw and "支持" in raw:
            return "supported"
        # 模型输出可能带解释——按首次出现的标签词判定
        positions = [
            (raw.find(word), word) for word in ("支持", "中立", "矛盾") if raw.find(word) >= 0
        ]
        if positions:
            _, first_word = min(positions)
            return _LABELS[first_word]
        return "neutral"

    def _heuristic_verdict(self, evidence: str, score: float) -> tuple[str, str]:
        """相似度启发式：强相似视为支持，否则中立。判官不可用时使用。"""
        if evidence and score >= self._threshold:
            return "supported", evidence[:150]
        return "neutral", ""
