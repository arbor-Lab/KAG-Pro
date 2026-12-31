"""Configuration loader from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_project_root = Path(__file__).resolve().parent.parent.parent.parent
load_dotenv(_project_root / ".env")


def get_config() -> dict:
    """Return a dict of all relevant configuration values."""
    return {
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "openai_base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "llm_model": os.getenv("LLM_MODEL", "gpt-4o"),
        # 视觉任务单独指定模型：主模型（推理型）不接收图片输入，
        # 图像理解/拍题识别走视觉模型，复用同一套 API 凭据。
        "vision_model": os.getenv("VISION_MODEL", "deepseek-flash"),
        # 视觉模型同样是推理型：思维链计入 max_tokens 且长度波动大，
        # 实测 4000 会间歇性截断（finish=length、正文为空），6000 留足余量。
        "vision_max_tokens": int(os.getenv("VISION_MAX_TOKENS", "6000")),
        # Generation budget for answer-producing calls. Reasoning models
        # (e.g. deepseek-v4-pro) count chain-of-thought tokens against
        # max_tokens, so a small budget makes them return empty content
        # (finish_reason=length) before ever emitting the answer.
        "llm_max_tokens": int(os.getenv("LLM_MAX_TOKENS", "4000")),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        "embedding_base_url": os.getenv("EMBEDDING_BASE_URL", ""),
        "embedding_api_key": os.getenv("EMBEDDING_API_KEY", ""),
        "retrieval_top_k": int(os.getenv("RETRIEVAL_TOP_K", "5")),
        "retrieval_threshold": float(os.getenv("RETRIEVAL_THRESHOLD", "0.3")),
        # Below this best-score gate, retrieval is considered too weak to
        # ground an answer — the pipeline takes the clarification path.
        "retrieval_clarify_threshold": float(os.getenv("RETRIEVAL_CLARIFY_THRESHOLD", "0.4")),
        # Hybrid retrieval: weight of vector score in the fused ranking
        # (1 - weight goes to the jieba lexical score).
        "retrieval_vector_weight": float(os.getenv("RETRIEVAL_VECTOR_WEIGHT", "0.7")),
        # Retrieval mode. Default "dense_lexical" (score-level Dense + jieba lexical fusion)
        # because offline ablation on k12_eval_v2 showed it dominates rank-fusion and rerank:
        #   dense_lexical   R@5 0.9000 / MRR 0.8642 / P50 48.9ms
        #   bm25_dense_rrf  R@5 0.9000 / MRR 0.8367 / P50 46.8ms
        #   hybrid_rerank   R@5 0.9100 / MRR 0.8667 / P50 790ms
        # Options: dense_lexical | dense_only | bm25_only | bm25_dense_rrf |
        #          hybrid_rerank | conditional_rerank (confidence-gated, opt-in high-precision).
        "retrieval_mode": os.getenv("RETRIEVAL_MODE", "dense_lexical"),
        "reranker_model": os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        "rerank_trigger_threshold": float(os.getenv("RERANK_TRIGGER_THRESHOLD", "0.65")),
        "rrf_k": int(os.getenv("RRF_K", "60")),
        "rerank_candidates": int(os.getenv("RERANK_CANDIDATES", "20")),
        # Semantic answer cache: minimum query similarity for a cache hit.
        "qa_cache_similarity": float(os.getenv("QA_CACHE_SIMILARITY", "0.95")),
        # QA_CACHE=0 disables the semantic answer cache (latency/压测用，避免缓存命中掩盖真实耗时)
        "qa_cache_enabled": os.getenv("QA_CACHE", "1") != "0",
        # Claim-level fact checking: "llm" = LLM-as-judge entailment,
        # "heuristic" = vector-similarity threshold only.
        "verifier_judge_mode": os.getenv("VERIFIER_JUDGE_MODE", "llm"),
        # Judge budget. Reasoning models emit a label only after their chain of
        # thought, so a tight budget (the old 64) truncates intermittently and
        # every claim silently degrades to "neutral".
        "llm_judge_max_tokens": int(os.getenv("LLM_JUDGE_MAX_TOKENS", "800")),
        # Claims are judged concurrently. Measured on the same question:
        # 4 workers → ~22 s end to end, 8 workers → ~9 s (verdict identical),
        # so 8 keeps a *working* verification inside the 15 s budget.
        "verifier_judge_workers": int(os.getenv("VERIFIER_JUDGE_WORKERS", "8")),
        # Evidence chunks merged per claim. Top-1 leaves the judge blind to claims
        # whose support is split across two chunks (definition + example).
        "verifier_evidence_top_k": int(os.getenv("VERIFIER_EVIDENCE_TOP_K", "3")),
        # One judge call per answer instead of one per claim (latency/cost trade-off).
        "verifier_batch_judge": os.getenv("VERIFIER_BATCH_JUDGE", "0") == "1",
        # Dedicated (fast) judge model; empty = reuse the main generator model.
        "verifier_model": os.getenv("VERIFIER_MODEL", ""),
        # Composite confidence below this marks the answer low-confidence.
        "confidence_low_threshold": float(os.getenv("CONFIDENCE_LOW_THRESHOLD", "0.5")),
        # Majority-vote samples for objective (choice) questions.
        "self_consistency_samples": int(os.getenv("SELF_CONSISTENCY_SAMPLES", "3")),
        # JSONL sink where low-confidence samples are collected for evaluation.
        "low_confidence_log": os.getenv("LOW_CONFIDENCE_LOG", "data/low_confidence_samples.jsonl"),
        # JSON file persisting error history across processes/sessions.
        "error_history_file": os.getenv("ERROR_HISTORY_FILE", "data/error_history.json"),
        # JSON file persisting BKT mastery state across processes/sessions.
        "mastery_state_file": os.getenv("MASTERY_STATE_FILE", "data/knowledge_state.json"),
        # Active textbook edition profile (under textbooks/edition_profiles/, default zhejiang_wenzhou)
        "textbook_edition_profile": os.getenv("TEXTBOOK_EDITION_PROFILE", "zhejiang_wenzhou"),
        "chroma_persist_dir": os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"),
    }


def get_project_root() -> Path:
    return _project_root
