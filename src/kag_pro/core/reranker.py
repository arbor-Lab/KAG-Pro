"""Local Cross-Encoder reranker (e.g., BAAI/bge-reranker-base) with sigmoid calibration."""

import logging
import math
from collections.abc import Callable

from kag_pro.utils.config import get_config

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Re-scores (query, passage) candidate pairs with a local Cross-Encoder."""

    _model_cache: dict[str, object] = {}

    def __init__(
        self,
        model_name: str | None = None,
        local_files_only: bool = True,
        score_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    ):
        config = get_config()
        self.model_name = model_name or config.get("reranker_model", "BAAI/bge-reranker-base")
        self._local_files_only = local_files_only
        self._score_fn = score_fn
        self._load_error: str | None = None

    def _get_model(self):
        if self._score_fn is not None:
            return self._score_fn
        if self.model_name in self._model_cache:
            return self._model_cache[self.model_name]
        if self._load_error is not None:
            return None
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(self.model_name, local_files_only=self._local_files_only)
            self._model_cache[self.model_name] = model
            return model
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("CrossEncoder '%s' unavailable (%s); reranking disabled.", self.model_name, exc)
            return None

    def is_available(self) -> bool:
        """Return True if the reranker model (or injected score_fn) is ready."""
        return self._get_model() is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """Rerank candidates by Cross-Encoder relevance and attach sigmoid-calibrated score."""
        if not candidates:
            return []
        model = self._get_model()
        if model is None:
            return candidates[:top_k]

        pairs = [(query, (hit.get("text") or "")[:1500]) for hit in candidates]
        if self._score_fn is not None:
            raw_logits = self._score_fn(pairs)
        else:
            raw_logits = model.predict(pairs, show_progress_bar=False)

        reranked: list[dict] = []
        for hit, logit in zip(candidates, raw_logits):
            logit_f = float(logit)
            prob = _sigmoid(logit_f)
            reranked.append({
                **hit,
                "rerank_logit": round(logit_f, 4),
                "rerank_score": round(prob, 4),
                "score": round(prob, 4),
            })

        reranked.sort(key=lambda h: h["rerank_score"], reverse=True)
        return reranked[:top_k]
