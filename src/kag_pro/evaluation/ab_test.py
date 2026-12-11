"""A/B testing framework for RAG algorithm comparison."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from kag_pro.evaluation.metrics import RAGEvaluator, StatisticalTests


@dataclass
class TestExperiment:
    """Represents a single A/B test experiment."""

    __test__ = False

    name: str
    variant_a: str = "baseline"  # Control group
    variant_b: str = "improved"  # Treatment group
    metrics: list[str] = field(default_factory=lambda: ["exact_match", "accuracy", "bleu", "semantic_cosine_sim"])
    min_sample_size: int = 30  # Minimum samples for statistical power
    significance_level: float = 0.05  # Alpha level

    # Runtime state
    results: dict = field(default_factory=dict)

    def run(
        self,
        test_data: list[dict],
        query_func_a: Callable,
        query_func_b: Callable,
        reference_answers: list[str],
        evaluator: RAGEvaluator | None = None,
    ) -> dict:
        """Run A/B test comparing two variants and preserve per-sample logs."""
        evaluator = evaluator or RAGEvaluator()

        scores_a: dict[str, list[float]] = {metric: [] for metric in self.metrics}
        scores_b: dict[str, list[float]] = {metric: [] for metric in self.metrics}
        per_sample: list[dict] = []

        for i, item in enumerate(test_data):
            if i >= len(reference_answers):
                break

            ref_answer = reference_answers[i]
            out_a = query_func_a(item["question"])
            out_b = query_func_b(item["question"])
            answer_a = out_a.get("answer", "") if isinstance(out_a, dict) else str(out_a)
            answer_b = out_b.get("answer", "") if isinstance(out_b, dict) else str(out_b)

            eval_a = evaluator.evaluate(
                question=item["question"],
                generated=answer_a,
                reference=ref_answer,
                sources=item.get("sources", []),
                acceptable_answers=item.get("acceptable_answers"),
                is_unanswerable=bool(item.get("is_unanswerable", False)),
            )
            eval_b = evaluator.evaluate(
                question=item["question"],
                generated=answer_b,
                reference=ref_answer,
                sources=item.get("sources", []),
                acceptable_answers=item.get("acceptable_answers"),
                is_unanswerable=bool(item.get("is_unanswerable", False)),
            )

            for metric in self.metrics:
                if metric in eval_a and metric in eval_b:
                    scores_a[metric].append(eval_a[metric])
                    scores_b[metric].append(eval_b[metric])

            per_sample.append(
                {
                    "id": item.get("id", f"q_{i + 1}"),
                    "question": item["question"],
                    "reference": ref_answer,
                    self.variant_a: {"answer": answer_a, "scores": {m: eval_a.get(m) for m in self.metrics}},
                    self.variant_b: {"answer": answer_b, "scores": {m: eval_b.get(m) for m in self.metrics}},
                }
            )

        stats_results = {}
        significant_wins = 0
        total_comparisons = 0

        for metric in self.metrics:
            if len(scores_a[metric]) >= self.min_sample_size:
                ttest_result = StatisticalTests.paired_ttest(scores_a[metric], scores_b[metric])
                wilcoxon_result = StatisticalTests.wilcoxon_test(scores_a[metric], scores_b[metric])

                stats_results[metric] = {
                    "t_statistic": ttest_result["t_statistic"],
                    "p_value": ttest_result["p_value"],
                    "significant": ttest_result["significant"],
                    "effect_size": ttest_result["effect_size"],
                    "effect_label": ttest_result["effect_label"],
                    "wilcoxon_p_value": wilcoxon_result.get("p_value"),
                }

                total_comparisons += 1
                if ttest_result["significant"]:
                    mean_a = sum(scores_a[metric]) / len(scores_a[metric])
                    mean_b = sum(scores_b[metric]) / len(scores_b[metric])
                    if mean_b > mean_a:
                        stats_results[metric]["winner"] = self.variant_b
                        significant_wins += 1
                    else:
                        stats_results[metric]["winner"] = self.variant_a

        first_metric = self.metrics[0] if self.metrics else ""
        sample_count = len(scores_a.get(first_metric, []))
        summary = {
            "experiment_name": self.name,
            "timestamp": datetime.now().isoformat(),
            "sample_size": sample_count,
            "variants": {
                self.variant_a: {
                    metric: round(sum(scores_a[metric]) / len(scores_a[metric]), 4)
                    for metric in self.metrics
                    if scores_a[metric]
                },
                self.variant_b: {
                    metric: round(sum(scores_b[metric]) / len(scores_b[metric]), 4)
                    for metric in self.metrics
                    if scores_b[metric]
                },
            },
            "statistical_tests": stats_results,
            "overall_result": {
                "significant_improvements": significant_wins,
                "total_comparisons": total_comparisons,
                "recommendation": (
                    f"Use {self.variant_b}" if total_comparisons > 0 and significant_wins > total_comparisons / 2 else "No clear winner"
                ),
            },
            "per_sample": per_sample,
        }

        self.results = summary
        return summary

    def save_report(self, output_dir: str = "ab_test_reports") -> tuple[Path, Path]:
        """Save experiment report to JSON and human-readable text files."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        json_file = out_path / f"{self.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

        text_report = self._generate_text_report()
        text_file = out_path / f"{self.name}_report.txt"
        with open(text_file, "w", encoding="utf-8") as f:
            f.write(text_report)

        return json_file, text_file

    def _generate_text_report(self) -> str:
        """Generate human-readable A/B test report."""
        lines = [
            "=" * 70,
            f"A/B 测试报告 - {self.name}",
            f"执行时间：{self.results.get('timestamp', 'N/A')}",
            "=" * 70,
            "",
            f"实验变体对比：{self.variant_a} vs {self.variant_b}",
            f"样本数量：{self.results.get('sample_size', 0)} 个问题",
            "",
            "--- 指标得分 ---",
        ]

        # Fixed: `variants` is stored at top-level of `self.results` (not nested under `summary`).
        variants = self.results.get("variants", {})

        lines.append(f"{'指标':<20} {'Baseline':>14} {'Treatment':>14} {'提升率':>14}")
        lines.append("-" * 64)

        for metric in self.metrics:
            baseline_val = variants.get(self.variant_a, {}).get(metric, 0.0)
            treatment_val = variants.get(self.variant_b, {}).get(metric, 0.0)
            improvement = ((treatment_val - baseline_val) / baseline_val * 100.0) if baseline_val > 0 else 0.0

            lines.append(f"{metric:<20} {baseline_val:>14.4f} {treatment_val:>14.4f} {improvement:>13.2f}%")

        lines.extend(["", "--- 统计显著性检验 ---"])
        for metric, test in self.results.get("statistical_tests", {}).items():
            sig_str = "✅ 显著" if test.get("significant") else "⚠️ 不显著"
            lines.append(f"{metric}: p={test['p_value']:.4f} {sig_str}")
            if "effect_size" in test:
                lines.append(f"   效应量：{test['effect_size']} ({test['effect_label']})")
            if "winner" in test:
                lines.append(f"   胜者：{test['winner']}")

        overall = self.results.get("overall_result", {})
        lines.extend(
            [
                "",
                "--- 总体结论 ---",
                f"显著提升数：{overall.get('significant_improvements', 0)}/{overall.get('total_comparisons', 0)}",
                f"建议：{overall.get('recommendation', 'N/A')}",
                "=" * 70,
            ]
        )

        return "\n".join(lines)


class ABTestManager:
    """Manager for running multiple A/B experiments."""

    def __init__(self, base_pipeline, improved_pipeline):
        self.base_pipeline = base_pipeline
        self.improved_pipeline = improved_pipeline
        self.experiments: list[TestExperiment] = []

    def create_experiment(
        self,
        name: str,
        variant_a_name: str = "baseline_RAG",
        variant_b_name: str = "KG_enhanced_RAG",
        metrics: list[str] | None = None,
        min_sample_size: int = 30,
    ) -> TestExperiment:
        exp = TestExperiment(
            name=name,
            variant_a=variant_a_name,
            variant_b=variant_b_name,
            metrics=metrics or ["exact_match", "accuracy", "bleu", "semantic_cosine_sim"],
            min_sample_size=min_sample_size,
        )
        self.experiments.append(exp)
        return exp

    def run_all_experiments(
        self,
        test_data: list[dict],
        reference_answers: list[str],
        output_dir: str = "ab_test_reports",
    ) -> list[dict]:
        all_results = []
        for exp in self.experiments:
            result = exp.run(
                test_data=test_data,
                query_func_a=self.base_pipeline.query,
                query_func_b=self.improved_pipeline.query,
                reference_answers=reference_answers,
            )
            all_results.append(result)
            exp.save_report(output_dir)

        self._generate_master_report(all_results, output_dir)
        return all_results

    def _generate_master_report(self, experiment_results: list[dict], output_dir: str) -> Path:
        lines = [
            "=" * 70,
            "KAG-Pro A/B 测试汇总报告",
            f"生成时间：{datetime.now().isoformat()}",
            "=" * 70,
            "",
            f"共运行 {len(experiment_results)} 个实验",
            "",
        ]

        for result in experiment_results:
            lines.append(f"## 实验：{result['experiment_name']}")
            lines.append(f"推荐方案：{result['overall_result']['recommendation']}")
            lines.append("")

        lines.append("=" * 70)
        lines.append("End of Report")

        output_file = Path(output_dir) / "master_report.txt"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return output_file
