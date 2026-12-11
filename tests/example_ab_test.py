"""Example A/B test: Compare RAG vs KG-enhanced RAG."""

from kag_pro.core.bootstrap import create_default_registry
from kag_pro.core.event_bus import EventBus
from kag_pro.evaluation.ab_test import ABTestManager


def run_example_ab_test():
    """Run a complete A/B testing example.

    Compares:
    - Baseline: Pure RAG (no knowledge graph)
    - Improved: KG-enhanced RAG

    Uses sample test questions and ground truth answers.
    """

    # Setup two pipelines
    registry_no_kg = create_default_registry(use_kg=False)
    bus_no_kg = EventBus()
    baseline_pipeline = __import__("kag_pro.orchestration.orchestrator", fromlist=["EducationOrchestrator"]).EducationOrchestrator(registry_no_kg, bus_no_kg)

    registry_with_kg = create_default_registry(use_kg=True)
    bus_with_kg = EventBus()
    improved_pipeline = __import__("kag_pro.orchestration.orchestrator", fromlist=["EducationOrchestrator"]).EducationOrchestrator(registry_with_kg, bus_with_kg)

    # Initialize test manager
    manager = ABTestManager(baseline_pipeline, improved_pipeline)

    # Create experiment
    exp = manager.create_experiment(
        name="KG_vs_RAG_Math_Physics",
        variant_a_name="RAG_only",
        variant_b_name="KG_enhanced_RAG",
        metrics=["accuracy", "bleu", "bert_score"],
    )

    # Sample test data (replace with real dataset)
    test_questions = [
        {"question": "三角形的内角和是多少度？"},
        {"question": "欧姆定律的公式是什么？"},
        {"question": "二次函数的顶点坐标如何计算？"},
        {"question": "光合作用的基本过程包括哪两个阶段？"},
        {"question": "牛顿第一定律描述了什么样的运动状态？"},
    ]

    reference_answers = [
        "180 度",
        "U = IR，其中 U 为电压，I 为电流，R 为电阻",
        "顶点坐标为 (-b/2a, f(-b/2a))",
        "光反应和暗反应（或 Calvin 循环）",
        "物体在不受外力时将保持静止或匀速直线运动状态",
    ]

    print("开始运行 A/B 测试...")
    print(f"基准模型：{exp.variant_a}")
    print(f"改进模型：{exp.variant_b}")
    print(f"样本数：{len(test_questions)}")
    print("-" * 70)

    # Run experiment
    results = exp.run(
        test_data=test_questions,
        query_func_a=lambda q: baseline_pipeline.query(q),
        query_func_b=lambda q: improved_pipeline.query(q),
        reference_answers=reference_answers,
    )

    # Print summary
    print("\n实验结果摘要:")
    print(f"样本数量：{results['sample_size']}")
    print("\n指标对比:")

    variants = results.get("summary", {}).get("variants", {})
    for metric in exp.metrics:
        val_a = variants.get(exp.variant_a, {}).get(metric, 0)
        val_b = variants.get(exp.variant_b, {}).get(metric, 0)
        improvement = ((val_b - val_a) / val_a * 100) if val_a > 0 else 0

        print(f"{metric}: {exp.variant_a}={val_a:.4f}, {exp.variant_b}={val_b:.4f}, 提升={improvement:.2f}%")

    print("\n统计显著性检验:")
    for metric, test in results.get("statistical_tests", {}).items():
        sig_str = "✅ 显著" if test.get("significant") else "⚠️ 不显著"
        winner = test.get("winner", "无胜者")
        print(f"  {metric}: p={test['p_value']:.4f} {sig_str}, 胜者={winner}")

    # Save reports
    print("\n保存报告...")
    exp.save_report("ab_test_reports")

    print("\n✅ 实验完成!")
    print(f"推荐方案：{results['overall_result']['recommendation']}")

    return results


if __name__ == "__main__":
    results = run_example_ab_test()
