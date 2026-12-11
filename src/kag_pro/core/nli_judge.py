"""Local Chinese NLI judge — offline entailment scoring for the fact verifier.

Used as an alternative to the LLM judge: a 110M Chinese NLI model labels
(evidence, claim) pairs as ENTAILMENT / NEUTRAL / CONTRADICTION at zero API cost. It is slower
per claim than one fast-model call but has no network dependency and no token bill.

Model: `IDEA-CCNL/Erlangshen-Roberta-110M-NLI` (3-way Chinese NLI). Loaded lazily — importing
this module never requires `transformers`, and a failed load degrades to `None` so the verifier
can fall back to the heuristic/LLM path.
"""

from __future__ import annotations

_MODEL_NAME = "IDEA-CCNL/Erlangshen-Roberta-110M-NLI"


class NLIJudge:
    """Three-way NLI judge over merged evidence blocks."""

    def __init__(self, model_name: str = _MODEL_NAME, max_length: int = 384):
        self._model_name = model_name
        self._max_length = max_length
        self._tok = None
        self._model = None
        self._device = "cpu"
        self._labels: dict[int, str] = {}

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self._model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self._model_name)
            self._model.eval()
            if torch.backends.mps.is_available():
                self._model.to("mps")
                self._device = "mps"
            self._labels = {int(k): str(v).upper() for k, v in self._model.config.id2label.items()}
            return True
        except Exception:
            self._model = None
            return False

    def predict(self, evidence: str, claim: str) -> tuple[str, float]:
        """Return (label, confidence) for one (evidence, claim) pair."""
        if not self._ensure_loaded():
            raise RuntimeError("NLI model unavailable")
        import torch

        inputs = self._tok(
            evidence[:1500], claim, truncation=True, max_length=self._max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        ranked = sorted(
            ((self._labels.get(i, ""), p) for i, p in enumerate(probs)),
            key=lambda x: x[1], reverse=True,
        )
        label, score = ranked[0]
        mapping = {"ENTAILMENT": "supported", "CONTRADICTION": "contradicted", "NEUTRAL": "neutral"}
        return mapping.get(label, "neutral"), float(score)

    def judge_blocks(self, evidence_blocks: list[str], claim: str) -> tuple[str, float, int]:
        """Aggregate over up to 3 evidence chunks: contradiction wins over entailment.

        Returns (label, confidence, supporting_index). A claim is `contradicted` when any chunk
        contradicts it with confidence ≥ 0.5; `supported` when the best entailment ≥ 0.5;
        otherwise `neutral`.
        """
        best_ent, best_con, best_idx = 0.0, 0.0, -1
        for i, block in enumerate(evidence_blocks):
            label, score = self.predict(block, claim)
            if label == "contradicted" and score > best_con:
                best_con, best_idx = score, i
            elif label == "supported" and score > best_ent:
                best_ent, best_idx = score, i
        if best_con >= 0.5 and best_con >= best_ent:
            return "contradicted", best_con, best_idx
        if best_ent >= 0.5:
            return "supported", best_ent, best_idx
        return "neutral", max(best_ent, best_con), best_idx
