#!/usr/bin/env python3
"""KAG-Pro Benchmark Harness - 教育 AI 模型对比测试框架。"""

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from kag_pro.core.pipeline import RAGPipeline


@dataclass  
class TestResult:
    question_id: str
    subject: str
    difficulty: str
    question: str
    expected_answer: str
    model_name: str
    response_time: float = 0.0
    answer: str = ""
    quality_score: float = 0.0
    explanation_clarity: float = 0.0
    success: bool = False
    error_message: str = ""
    
    def to_dict(self):
        return {
            "question_id": self.question_id, "subject": self.subject,
            "difficulty": self.difficulty, "question": self.question,
            "expected_answer": self.expected_answer, "model_name": self.model_name,
            "response_time": self.response_time,
            "answer": self.answer[:500] if len(self.answer) > 500 else self.answer,
            "quality_score": self.quality_score, "explanation_clarity": self.explanation_clarity,
            "success": self.success, "error_message": self.error_message,
            "timestamp": datetime.now().isoformat()
        }


class BenchmarkHarness:
    """Benchmark execution engine."""
    
    def __init__(self, rag_pipeline: Optional[RAGPipeline] = None):
        self.rag = rag_pipeline or RAGPipeline(use_kg=True)
        self.completed_runs = []
    
    def evaluate_answer(self, expected, actual):
        exp_lower = expected.lower().strip()
        act_lower = actual.lower().strip()
        exp_words = set(exp_lower.split())
        act_words = set(act_lower.split())
        common = exp_words & act_words
        precision = len(common) / max(len(act_words), 1)
        recall = len(common) / max(len(exp_words), 1)
        accuracy = 2 * precision * recall / max(precision + recall, 0.001)
        clarity = min(1.0, len(actual) / 50) if len(actual) > 10 else 0.1
        return accuracy, clarity
    
    def run_single_question(self, question, model_name="kag-pro"):
        start_time = time.time()
        result = TestResult(
            question_id=question["id"],
            subject=question["subject"],
            difficulty=question["difficulty"],
            question=question["question"],
            expected_answer=question["answer"],
            model_name=model_name
        )
        
        try:
            rag_result = self.rag.query(question["question"])
            answer_text = rag_result.get("answer", "")
            
            result.response_time = time.time() - start_time
            result.answer = answer_text
            result.success = True
            
            # Evaluate
            acc, clarity = self.evaluate_answer(question["answer"], answer_text)
            result.quality_score = acc
            result.explanation_clarity = clarity
            
        except Exception as e:
            result.error_message = str(e)
            result.response_time = time.time() - start_time

        self.completed_runs.append(result.to_dict())
        return result

    def run_batch_questions(self, questions: list[dict], model_name: str = "kag-pro") -> list[TestResult]:
        """Run a batch of questions through the pipeline."""
        results = []
        total = len(questions)
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{total}] {q.get('id', 'unknown')}: {q.get('question', '')[:40]}")
            results.append(self.run_single_question(q, model_name=model_name))
        return results

    def save_results(self, output_path: str = "data/benchmark_results.json") -> None:
        """Persist completed runs to a JSON file."""
        from datetime import datetime

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_timestamp": datetime.now().isoformat(),
            "total_tests": len(self.completed_runs),
            "successful": sum(1 for r in self.completed_runs if r.get("success")),
            "results": self.completed_runs,
        }
        path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Results saved to {output_path}")
        return summary