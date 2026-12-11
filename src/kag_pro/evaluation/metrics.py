"""Evaluation metrics for RAG systems: Retrieval (Recall/MRR/NDCG), Generation, Statistics, and Ablation."""

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import jieba

from kag_pro.core.embedder import Embedder

try:
    from scipy import stats as scipy_stats

    SCIPY_AVAILABLE = True
except ImportError:
    scipy_stats = None
    SCIPY_AVAILABLE = False

_REFUSAL_MARKERS = (
    "没有找到",
    "未找到",
    "无法直接找到",
    "不在教材",
    "教材未覆盖",
    "超出",
    "无法回答",
    "资料不足",
    "没有相关",
    "无法确认",
    "请补充",
)


class RetrievalMetrics:
    """Offline retrieval quality metrics (zero LLM API cost): Recall@K, MRR@K, NDCG@K."""

    @staticmethod
    def _is_relevant(hit: dict | str, expected_keywords: list[str], expected_sources: list[str] | None = None) -> bool:
        if isinstance(hit, str):
            text = hit.lower()
            source = ""
        else:
            text = (hit.get("text") or "").lower()
            meta = hit.get("metadata") or {}
            source = str(meta.get("source") or meta.get("path") or "").lower()

        if expected_sources:
            for src in expected_sources:
                if src.lower() in source:
                    return True

        if not expected_keywords:
            return False

        return any(kw.lower() in text or kw.lower() in source for kw in expected_keywords if kw)

    @classmethod
    def recall_at_k(
        cls,
        hits: list[dict | str],
        expected_keywords: list[str],
        k: int = 5,
        expected_sources: list[str] | None = None,
    ) -> float:
        """Hit-rate Recall@K: 1.0 if at least one relevant chunk appears in top-k, else 0.0."""
        top_hits = hits[:k]
        if not top_hits or (not expected_keywords and not expected_sources):
            return 0.0
        for hit in top_hits:
            if cls._is_relevant(hit, expected_keywords, expected_sources):
                return 1.0
        return 0.0

    @classmethod
    def mrr_at_k(
        cls,
        hits: list[dict | str],
        expected_keywords: list[str],
        k: int = 5,
        expected_sources: list[str] | None = None,
    ) -> float:
        """Mean Reciprocal Rank @ K."""
        top_hits = hits[:k]
        if not top_hits or (not expected_keywords and not expected_sources):
            return 0.0
        for rank, hit in enumerate(top_hits, start=1):
            if cls._is_relevant(hit, expected_keywords, expected_sources):
                return round(1.0 / rank, 4)
        return 0.0

    @classmethod
    def ndcg_at_k(
        cls,
        hits: list[dict | str],
        expected_keywords: list[str],
        k: int = 5,
        expected_sources: list[str] | None = None,
    ) -> float:
        """Binary NDCG@K over top-k retrieved chunks."""
        top_hits = hits[:k]
        if not top_hits or (not expected_keywords and not expected_sources):
            return 0.0
        rels = [1.0 if cls._is_relevant(h, expected_keywords, expected_sources) else 0.0 for h in top_hits]
        dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))
        ideal_rels = sorted(rels, reverse=True)
        idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
        if idcg == 0.0:
            return 0.0
        return round(dcg / idcg, 4)

    @staticmethod
    def percentile(values: list[float], p: float) -> float:
        """Compute percentile (0-100) using linear interpolation."""
        if not values:
            return 0.0
        ordered = sorted(values)
        if len(ordered) == 1:
            return round(ordered[0], 3)
        pos = (len(ordered) - 1) * (p / 100.0)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return round(ordered[lo], 3)
        frac = pos - lo
        return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 3)

    @classmethod
    def evaluate_batch(cls, records: list[dict], k: int = 5) -> dict:
        """Evaluate a batch of retrieval outputs.

        Each record: {hits, expected_keywords, expected_sources?, latency_ms?}
        """
        recalls, mrrs, ndcgs, latencies = [], [], [], []
        for rec in records:
            hits = rec.get("hits", [])
            kws = rec.get("expected_keywords", [])
            srcs = rec.get("expected_sources")
            recalls.append(cls.recall_at_k(hits, kws, k=k, expected_sources=srcs))
            mrrs.append(cls.mrr_at_k(hits, kws, k=k, expected_sources=srcs))
            ndcgs.append(cls.ndcg_at_k(hits, kws, k=k, expected_sources=srcs))
            if "latency_ms" in rec and rec["latency_ms"] is not None:
                latencies.append(float(rec["latency_ms"]))

        n = max(len(records), 1)
        summary = {
            f"recall@{k}": round(sum(recalls) / n, 4),
            f"mrr@{k}": round(sum(mrrs) / n, 4),
            f"ndcg@{k}": round(sum(ndcgs) / n, 4),
            "num_samples": len(records),
        }
        if latencies:
            summary["avg_latency_ms"] = round(sum(latencies) / len(latencies), 3)
            summary["p50_latency_ms"] = cls.percentile(latencies, 50)
            summary["p95_latency_ms"] = cls.percentile(latencies, 95)
        return summary


class RAGEvaluator:
    """Evaluate RAG system output quality with multiple metrics."""

    def __init__(self, embedder: Embedder | None = None):
        self._embedder = embedder

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    def evaluate(
        self,
        question: str,
        generated: str,
        reference: str,
        sources: list[dict] | None = None,
        acceptable_answers: list[str] | None = None,
        is_unanswerable: bool = False,
    ) -> dict:
        """Run evaluation metrics on a single QA pair."""
        sem_sim = self.semantic_cosine_sim(generated, reference)
        exact = self.exact_answer_match(
            generated,
            reference,
            acceptable_answers=acceptable_answers,
            is_unanswerable=is_unanswerable,
        )
        return {
            "exact_match": exact,
            "accuracy": self.accuracy(generated, reference),
            "bleu": self.bleu_score(generated, reference),
            "semantic_cosine_sim": sem_sim,
            # Backward-compatible alias for semantic_cosine_sim (NOT token-level BERTScore)
            "bert_score": sem_sim,
            "faithfulness": self.faithfulness(generated, sources) if sources else None,
            "answer_length": len(generated),
        }

    def evaluate_batch(self, test_data: list[dict]) -> dict:
        """Evaluate a batch of QA pairs. Each item: {question, generated, reference, sources?}"""
        results = {
            "exact_match": [],
            "accuracy": [],
            "bleu": [],
            "semantic_cosine_sim": [],
            "faithfulness": [],
        }
        for item in test_data:
            r = self.evaluate(
                question=item.get("question", ""),
                generated=item["generated"],
                reference=item["reference"],
                sources=item.get("sources"),
                acceptable_answers=item.get("acceptable_answers"),
                is_unanswerable=bool(item.get("is_unanswerable", False)),
            )
            results["exact_match"].append(r["exact_match"])
            results["accuracy"].append(r["accuracy"])
            results["bleu"].append(r["bleu"])
            results["semantic_cosine_sim"].append(r["semantic_cosine_sim"])
            if r["faithfulness"] is not None:
                results["faithfulness"].append(r["faithfulness"])

        n = max(len(test_data), 1)
        avg_sem = round(sum(results["semantic_cosine_sim"]) / n, 3)
        return {
            "avg_exact_match": round(sum(results["exact_match"]) / n, 3),
            "avg_accuracy": round(sum(results["accuracy"]) / n, 3),
            "avg_bleu": round(sum(results["bleu"]) / n, 3),
            "avg_semantic_cosine_sim": avg_sem,
            "avg_bert_score": avg_sem,
            "avg_faithfulness": (
                round(sum(results["faithfulness"]) / len(results["faithfulness"]), 3)
                if results["faithfulness"]
                else None
            ),
            "num_samples": len(test_data),
        }

    # ---- Individual metrics ----

    @staticmethod
    def _normalize_answer(text: str) -> str:
        s = (text or "").lower().strip()
        s = (
            s.replace("$", "")
            .replace("\\,", "")
            .replace("\\text{", "")
            .replace("}", "")
            .replace("\\pm", "±")
            .replace("\\times", "*")
            .replace("\\div", "/")
            .replace("\\pi", "π")
        )
        s = s.replace("，", ",").replace("。", ".").replace("；", ";")
        s = s.replace("²", "^2").replace("³", "^3").replace("×", "*").replace("÷", "/")
        s = re.sub(r"\s+", "", s)
        return s

    @classmethod
    def exact_answer_match(
        cls,
        generated: str,
        reference: str,
        acceptable_answers: list[str] | None = None,
        is_unanswerable: bool = False,
    ) -> float:
        """Normalized answer exact-match (handles multi-root math answers & refusal cases).

        For unanswerable questions, returns 1.0 iff the response explicitly refuses/clarifies.
        For multi-part answers containing '或' (e.g. 'x=2或x=-2'), requires ALL parts to appear
        in the generated response so missing-root errors are scored 0.0.
        """
        if is_unanswerable:
            return 1.0 if any(marker in (generated or "") for marker in _REFUSAL_MARKERS) else 0.0

        if not generated or not reference:
            return 0.0

        norm_gen = cls._normalize_answer(generated)
        candidates = [reference, *(acceptable_answers or [])]

        for cand in candidates:
            if not cand:
                continue
            # Multi-root check: e.g., "x=2或x=-2" requires both "x=2" and "x=-2" (or "±2")
            if "或" in cand:
                parts = [cls._normalize_answer(p) for p in cand.split("或") if p.strip()]
                if parts and all(p in norm_gen for p in parts):
                    return 1.0
                continue

            norm_cand = cls._normalize_answer(cand)
            if norm_cand and norm_cand in norm_gen:
                return 1.0

        return 0.0

    def accuracy(self, generated: str, reference: str) -> float:
        """Simple keyword overlap accuracy: ratio of reference 2-grams found in generated."""
        if not reference:
            return 0.0
        ref_ngrams = self._get_ngrams(reference, n=2)
        gen_text = generated.lower()
        matches = sum(1 for ng in ref_ngrams if ng in gen_text)
        return round(matches / len(ref_ngrams), 3) if ref_ngrams else 0.0

    def bleu_score(self, generated: str, reference: str, max_n: int = 2) -> float:
        """BLEU score with jieba word-level tokenization for Chinese."""
        if not reference or not generated:
            return 0.0

        gen_tokens = list(jieba.cut(generated))
        ref_tokens = list(jieba.cut(reference))

        precisions = []
        for n in range(1, max_n + 1):
            gen_ngrams = self._get_word_ngrams(gen_tokens, n)
            ref_ngrams = self._get_word_ngrams(ref_tokens, n)
            if not gen_ngrams:
                precisions.append(0.0)
                continue
            gen_counts = Counter(gen_ngrams)
            ref_counts = Counter(ref_ngrams)
            clipped = sum(min(gen_counts[g], ref_counts[g]) for g in gen_counts)
            precisions.append(clipped / len(gen_ngrams))

        geo_mean = (
            math.exp(sum(math.log(p) for p in precisions if p > 0) / max_n)
            if any(p > 0 for p in precisions)
            else 0.0
        )

        ref_len = len(ref_tokens)
        gen_len = len(gen_tokens)
        bp = min(1.0, math.exp(1 - ref_len / gen_len)) if gen_len > 0 else 0.0

        return round(bp * geo_mean, 3)

    def semantic_cosine_sim(self, generated: str, reference: str) -> float:
        """Dense embedding cosine similarity between generated answer and reference."""
        if not reference or not generated:
            return 0.0
        embedder = self._get_embedder()
        gen_emb = embedder.embed(generated[:2000])
        ref_emb = embedder.embed(reference[:2000])
        return round(self._cosine_sim(gen_emb, ref_emb), 3)

    def bert_score(self, generated: str, reference: str) -> float:
        """Deprecated alias for `semantic_cosine_sim` (kept for backward compatibility)."""
        return self.semantic_cosine_sim(generated, reference)

    def faithfulness(self, generated: str, sources: list[dict]) -> float:
        """Measure how well the generated answer is supported by retrieved sources."""
        if not sources:
            return 1.0
        embedder = self._get_embedder()
        gen_emb = embedder.embed(generated[:2000])
        max_sim = 0.0
        for src in sources:
            src_emb = embedder.embed(src["text"][:2000])
            sim = self._cosine_sim(gen_emb, src_emb)
            max_sim = max(max_sim, sim)
        return round(max_sim, 3)

    # ---- Helpers ----

    @staticmethod
    def _get_word_ngrams(tokens: list[str], n: int) -> list[str]:
        if len(tokens) < n:
            return []
        return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    @staticmethod
    def _get_ngrams(text: str, n: int) -> list[str]:
        chars = list(text)
        if len(chars) < n:
            return []
        return ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


class StatisticalTests:
    """Statistical significance tests for comparing system variants."""

    @staticmethod
    def paired_ttest(scores_a: list[float], scores_b: list[float]) -> dict:
        """Paired t-test: H0 = no difference between two systems."""
        n = len(scores_a)
        if n != len(scores_b) or n < 2:
            return {"error": "Need equal length, at least 2 samples"}

        diffs = [a - b for a, b in zip(scores_a, scores_b)]
        mean_diff = sum(diffs) / n
        var_diff = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
        if var_diff < 1e-12:
            return {
                "t_statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "effect_size": 0.0,
                "effect_label": "none",
                "backend": "exact_zero_var",
            }

        if SCIPY_AVAILABLE:
            res = scipy_stats.ttest_rel(scores_a, scores_b)
            t_stat = float(res.statistic)
            p_value = float(res.pvalue)
            backend = "scipy"
        else:
            se = math.sqrt(var_diff / n)
            t_stat = mean_diff / se
            if n >= 30:
                p_value = 2 * (1 - StatisticalTests._norm_cdf(abs(t_stat)))
            else:
                p_value = 2 * StatisticalTests._t_cdf_approx(abs(t_stat), n - 1)
            backend = "builtin_approx"

        mean_a = sum(scores_a) / n
        mean_b = sum(scores_b) / n
        pooled_sd = math.sqrt(
            (sum((a - mean_a) ** 2 for a in scores_a) + sum((b - mean_b) ** 2 for b in scores_b)) / (2 * n - 2)
        )
        cohens_d = abs(mean_diff) / pooled_sd if pooled_sd > 0 else 0.0
        effect_label = "large" if cohens_d >= 0.8 else ("medium" if cohens_d >= 0.5 else "small")

        return {
            "t_statistic": round(t_stat, 4),
            "p_value": round(p_value, 4),
            "significant": p_value < 0.05,
            "effect_size": round(cohens_d, 3),
            "effect_label": effect_label,
            "backend": backend,
        }

    @staticmethod
    def wilcoxon_test(scores_a: list[float], scores_b: list[float]) -> dict:
        """Wilcoxon signed-rank test (non-parametric, no normality assumption)."""
        n = len(scores_a)
        if n != len(scores_b) or n < 3:
            return {"error": "Need equal length, at least 3 samples"}

        diffs = [a - b for a, b in zip(scores_a, scores_b)]
        non_zero = [(abs(d), 1 if d > 0 else 0, i) for i, d in enumerate(diffs) if abs(d) > 1e-12]
        if not non_zero:
            return {"W_statistic": 0.0, "p_value": 1.0, "significant": False, "n_pairs": 0}

        if SCIPY_AVAILABLE:
            res = scipy_stats.wilcoxon(scores_a, scores_b, zero_method="wilcox")
            p_value = float(res.pvalue)
            return {
                "W_statistic": round(float(res.statistic), 2),
                "p_value": round(p_value, 4),
                "significant": p_value < 0.05,
                "n_pairs": len(non_zero),
                "backend": "scipy",
            }

        non_zero.sort(key=lambda x: x[0])
        n_nz = len(non_zero)
        ranks = [0.0] * n_nz
        i = 0
        while i < n_nz:
            j = i
            while j < n_nz and non_zero[j][0] == non_zero[i][0]:
                j += 1
            avg_rank = (i + j + 1) / 2.0
            for k in range(i, j):
                ranks[k] = avg_rank
            i = j

        W = sum(ranks[k] for k in range(n_nz) if non_zero[k][1] == 1)
        mean_W = n_nz * (n_nz + 1) / 4.0
        std_W = (n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0) ** 0.5
        if std_W == 0:
            return {"W_statistic": W, "p_value": 1.0, "significant": False, "n_pairs": n_nz}

        z = (W - mean_W) / std_W
        p_value = 2 * (1 - StatisticalTests._norm_cdf(abs(z)))
        return {
            "W_statistic": round(W, 2),
            "z_score": round(z, 4),
            "p_value": round(p_value, 4),
            "significant": p_value < 0.05,
            "n_pairs": n_nz,
            "backend": "builtin_approx",
        }

    @staticmethod
    def compare_systems(baseline_scores: dict, improved_scores: dict) -> dict:
        """Full comparison: t-test + Wilcoxon for each metric."""
        results = {}
        for metric in baseline_scores:
            if metric in improved_scores:
                a = baseline_scores[metric]
                b = improved_scores[metric]
                results[metric] = {
                    "ttest": StatisticalTests.paired_ttest(a, b),
                    "wilcoxon": StatisticalTests.wilcoxon_test(a, b),
                }
        return results

    @staticmethod
    def _norm_cdf(x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    @staticmethod
    def _t_cdf_approx(t: float, df: int) -> float:
        if df >= 30:
            return 1 - StatisticalTests._norm_cdf(t)
        return 1 - StatisticalTests._norm_cdf(t * math.sqrt(df / (df + 2)))


class AblationStudy:
    """Framework for reproducible multi-variant ablation experiments.

    Standard 4-way comparison:
    - pure_llm:   Direct LLM without retrieval
    - naive_rag:  Dense vector retrieval only
    - hybrid_rag: BM25 + Dense RRF + Reranker (no KG)
    - full:       Hybrid RAG + KG + Factual Verifier
    """

    VARIANTS = ["pure_llm", "naive_rag", "hybrid_rag", "full"]

    def __init__(
        self,
        pipeline_full=None,
        pipeline_base=None,
        generator=None,
        variants: dict[str, Callable[[str], dict | str]] | None = None,
        evaluator: RAGEvaluator | None = None,
    ):
        self._evaluator = evaluator or RAGEvaluator()
        if variants is not None:
            self._variants = variants
        else:
            self._variants = {}
            if generator is not None:
                self._variants["pure_llm"] = lambda q: {"answer": generator.generate(q, []), "sources": []}
            if pipeline_base is not None:
                self._variants["naive_rag"] = pipeline_base.query
            if pipeline_full is not None:
                self._variants["full"] = pipeline_full.query

    def run(
        self,
        test_questions: list[str | dict],
        reference_answers: list[str] | None = None,
        baseline_variant: str = "pure_llm",
        target_variant: str = "full",
    ) -> dict:
        """Run ablation study across all configured variants and record per-sample logs."""
        metrics_keys = ["exact_match", "accuracy", "bleu", "semantic_cosine_sim"]
        items = self._normalize_items(test_questions, reference_answers)

        summary: dict[str, dict] = {}
        all_scores: dict[str, dict[str, list[float]]] = {}
        per_sample: list[dict] = [
            {
                "id": item.get("id", f"q_{idx + 1}"),
                "question": item["question"],
                "reference": item["answer"],
                "is_unanswerable": item.get("is_unanswerable", False),
                "variants": {},
            }
            for idx, item in enumerate(items)
        ]

        for variant_name, query_fn in self._variants.items():
            v_scores: dict[str, list[float]] = {k: [] for k in metrics_keys}
            for idx, item in enumerate(items):
                out = query_fn(item["question"])
                if isinstance(out, str):
                    answer_text, sources = out, []
                else:
                    answer_text = out.get("answer", "")
                    sources = out.get("sources", [])

                ev = self._evaluator.evaluate(
                    question=item["question"],
                    generated=answer_text,
                    reference=item["answer"],
                    sources=sources,
                    acceptable_answers=item.get("acceptable_answers"),
                    is_unanswerable=bool(item.get("is_unanswerable", False)),
                )
                for k in metrics_keys:
                    v_scores[k].append(ev[k])

                per_sample[idx]["variants"][variant_name] = {
                    "answer": answer_text,
                    "scores": {k: ev[k] for k in metrics_keys},
                }

            n = max(len(items), 1)
            avg_sem = round(sum(v_scores["semantic_cosine_sim"]) / n, 3)
            summary[variant_name] = {
                "exact_match": round(sum(v_scores["exact_match"]) / n, 3),
                "accuracy": round(sum(v_scores["accuracy"]) / n, 3),
                "bleu": round(sum(v_scores["bleu"]) / n, 3),
                "semantic_cosine_sim": avg_sem,
                "bert_score": avg_sem,
            }
            all_scores[variant_name] = v_scores

        # Statistical comparisons: target vs every other variant
        stats: dict[str, dict] = {}
        if target_variant in all_scores:
            for other_name, other_scores in all_scores.items():
                if other_name == target_variant:
                    continue
                for m in metrics_keys:
                    stats[f"{m}_{target_variant}_vs_{other_name}"] = {
                        "ttest": StatisticalTests.paired_ttest(all_scores[target_variant][m], other_scores[m]),
                        "wilcoxon": StatisticalTests.wilcoxon_test(all_scores[target_variant][m], other_scores[m]),
                    }

        improvement = {}
        if target_variant in summary and baseline_variant in summary:
            improvement = {
                "exact_match_gain": round(
                    summary[target_variant]["exact_match"] - summary[baseline_variant]["exact_match"], 3
                ),
                "accuracy_gain": round(summary[target_variant]["accuracy"] - summary[baseline_variant]["accuracy"], 3),
                "bleu_gain": round(summary[target_variant]["bleu"] - summary[baseline_variant]["bleu"], 3),
                "semantic_sim_gain": round(
                    summary[target_variant]["semantic_cosine_sim"] - summary[baseline_variant]["semantic_cosine_sim"], 3
                ),
            }

        return {
            "timestamp": datetime.now().isoformat(),
            "num_samples": len(items),
            "summary": summary,
            "improvement": improvement,
            "statistical_tests": stats,
            "per_sample": per_sample,
        }

    @staticmethod
    def _normalize_items(test_questions: list[str | dict], reference_answers: list[str] | None) -> list[dict]:
        items: list[dict] = []
        for idx, q in enumerate(test_questions):
            if isinstance(q, dict):
                ans = q.get("answer")
                if ans is None and reference_answers and idx < len(reference_answers):
                    ans = reference_answers[idx]
                items.append({**q, "answer": ans or ""})
            else:
                ans = reference_answers[idx] if reference_answers and idx < len(reference_answers) else ""
                items.append({"id": f"q_{idx + 1}", "question": q, "answer": ans})
        return items

    @staticmethod
    def save_results(study_result: dict, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(study_result, f, ensure_ascii=False, indent=2)
        return path

    def report(self, study_result: dict) -> str:
        """Generate a formatted ablation study report."""
        lines = [
            "=" * 72,
            "消融实验报告 (Ablation Study Report)",
            f"样本数: {study_result.get('num_samples', 0)} | 时间: {study_result.get('timestamp', 'N/A')}",
            "=" * 72,
            "",
            f"{'系统变体':<14} {'ExactMatch':>10} {'Accuracy':>10} {'BLEU':>10} {'SemSim':>10}",
            "-" * 58,
        ]

        summary = study_result.get("summary", {})
        ordered_names = [v for v in self.VARIANTS if v in summary] + [v for v in summary if v not in self.VARIANTS]
        for variant in ordered_names:
            s = summary[variant]
            lines.append(
                f"{variant:<14} {s['exact_match']:>10.3f} {s['accuracy']:>10.3f} "
                f"{s['bleu']:>10.3f} {s['semantic_cosine_sim']:>10.3f}"
            )
        lines.append("")

        imp = study_result.get("improvement", {})
        if imp:
            lines.append("核心提升 (Target vs Baseline):")
            for k, v in imp.items():
                lines.append(f"  {k}: {v:+.3f}")
            lines.append("")

        stats = study_result.get("statistical_tests", {})
        if stats:
            lines.append("统计显著性检验 (Paired t-test / Wilcoxon):")
            for comp_name, test_pair in stats.items():
                tt = test_pair.get("ttest", test_pair)
                if "p_value" not in tt:
                    continue
                sig = "显著 ✅" if tt.get("significant") else "不显著"
                lines.append(
                    f"  {comp_name}: p={tt['p_value']:.4f} {sig} "
                    f"(d={tt.get('effect_size', 0.0)}, {tt.get('effect_label', 'n/a')})"
                )

        return "\n".join(lines)
