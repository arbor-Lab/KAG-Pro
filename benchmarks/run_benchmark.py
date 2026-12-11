#!/usr/bin/env python3
"""运行基准测试的主脚本。"""

import json
import time
from pathlib import Path


def load_questions(dataset_path: str = "benchmarks/datasets/k12_test_questions.json") -> list[dict]:
    """加载测试问题集。"""
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("questions", [])
    except FileNotFoundError:
        print(f"Dataset not found: {dataset_path}")
        return get_sample_questions()


def get_sample_questions():
    """使用示例问题集。"""
    return [
        {"id": "math_001", "subject": "math", "difficulty": "easy", 
         "question": "计算：2 + 3 × 4 = ?", "answer": "14"},
        {"id": "chinese_001", "subject": "chinese", "difficulty": "easy",
         "question": "《春》的作者是谁？", "answer": "朱自清"},
        {"id": "english_001", "subject": "english", "difficulty": "easy",
         "question": "What is the past tense of go?", "answer": "went"}
    ]


class SimpleEvaluator:
    """简易答案评估器。"""
    
    @staticmethod
    def evaluate(expected, actual):
        exp = expected.lower().strip()
        act = actual.lower().strip()
        exp_words = set(exp.split())
        act_words = set(act.split())
        common = exp_words & act_words
        prec = len(common) / max(len(act_words), 1)
        rec = len(common) / max(len(exp_words), 1)
        acc = 2 * prec * rec / max(prec + rec, 0.001)
        clarity = min(1.0, len(actual) / 50) if len(actual) > 10 else 0.1
        return round(acc, 2), round(clarity, 2)


def run_benchmark(rag_pipeline=None, questions=None, output_file="benchmark_results.json"):
    """运行完整基准测试。"""
    from kag_pro.core.pipeline import RAGPipeline
    
    rag = rag_pipeline or RAGPipeline(use_kg=True)
    questions = questions or load_questions()
    
    results = []
    print(f"\n{'='*70}")
    print(f"Starting benchmark: {len(questions)} questions")
    print(f"{'='*70}\n")
    
    for i, q in enumerate(questions, 1):
        start_t = time.time()
        print(f"[{i}/{len(questions)}] Question: {q['id']} ({q['subject']}-{q['difficulty']})")
        
        try:
            result = rag.query(q["question"])
            response_time = round(time.time() - start_t, 3)
            answer_text = result.get("answer", "")
            
            acc, clarity = SimpleEvaluator.evaluate(q["answer"], answer_text)
            
            print(f"  Time: {response_time}s | Quality: {acc} | Clarity: {clarity}")
            
            results.append({
                "question_id": q["id"],
                "subject": q["subject"],
                "difficulty": q["difficulty"],
                "question": q["question"],
                "expected_answer": q["answer"],
                "model_name": "kag-pro",
                "response_time_s": response_time,
                "answer_preview": answer_text[:200],
                "quality_score": acc,
                "explanation_clarity": clarity,
                "success": True
            })
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            results.append({
                "question_id": q["id"],
                "subject": q["subject"],
                "difficulty": q["difficulty"],
                "question": q["question"],
                "expected_answer": q["answer"],
                "model_name": "kag-pro",
                "error_message": str(e),
                "success": False
            })
    
    # Generate summary
    successful = [r for r in results if r["success"]]
    summary = {
        "total_questions": len(results),
        "successful": len(successful),
        "failed": len(results) - len(successful),
        "avg_response_time": round(sum(r["response_time_s"] for r in successful) / max(len(successful), 1), 3),
        "avg_quality_score": round(sum(r["quality_score"] for r in successful) / max(len(successful), 1), 2),
        "results": results
    }
    
    # Save results
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n✓ Results saved to: {output_file}")
    
    print(f"\n{'='*70}")
    print(f"Benchmark complete!")
    print(f"Total: {summary['total_questions']} | Success: {summary['successful']} | Failed: {summary['failed']}")
    print(f"Avg Response Time: {summary['avg_response_time']}s")
    print(f"Avg Quality Score: {summary['avg_quality_score']}")
    print(f"{'='*70}\n")
    
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="KAG-Pro 回归基准测试")
    parser.add_argument("--dataset", default="benchmarks/datasets/k12_test_questions.json",
                        help="测试数据集路径")
    parser.add_argument("--output", default="benchmark_results.json",
                        help="结果输出路径")
    parser.add_argument("--max-questions", type=int, default=0,
                        help="最多测试题数（0=全部）")
    args = parser.parse_args()

    questions = load_questions(args.dataset)
    if args.max_questions > 0:
        questions = questions[:args.max_questions]
    run_benchmark(questions=questions, output_file=args.output)
