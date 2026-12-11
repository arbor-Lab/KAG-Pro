"""Comparative benchmark metrics and evaluation rubrics.

Defines scoring criteria for six dimensions: question understanding, answer quality,
teaching clarity, response speed, error diagnosis, and personalized recommendations.
"""


class BenchmarkMetrics:
    """Evaluation metrics system for AI education agent comparison."""

    # Dimension weights for composite scoring
    DIMENSION_WEIGHTS = {
        "question_understanding": 0.15,
        "answer_quality": 0.25,
        "teaching_clarity": 0.20,
        "response_speed": 0.10,
        "error_diagnosis": 0.20,
        "personalized_recommendation": 0.10,
    }

    @classmethod
    def calculate_overall_score(cls, dimension_scores: dict) -> float:
        """Calculate weighted overall score from individual dimensions.

        Args:
            dimension_scores: dict mapping dimension name to 1-5 score

        Returns:
            Weighted average score (1-5 scale)
        """
        total = 0.0
        total_weight = 0.0

        for dimension, weight in cls.DIMENSION_WEIGHTS.items():
            score = dimension_scores.get(dimension, 0)
            total += score * weight
            total_weight += weight

        return round(total / total_weight, 2) if total_weight > 0 else 0.0

    @classmethod
    def parse_dimension_description(cls, dimension: str) -> str:
        """Return human-readable description of each dimension."""
        descriptions = {
            "question_understanding": "问题理解准确性",
            "answer_quality": "答案质量与正确性",
            "teaching_clarity": "教学解释的清晰度和适龄性",
            "response_speed": "响应速度",
            "error_diagnosis": "错误诊断与纠正能力",
            "personalized_recommendation": "个性化推荐效果",
        }
        return descriptions.get(dimension, dimension)
