"""Scoring rubrics for comparative AI education agent evaluation.

Defines 1-5 scale criteria for each of six dimensions: question understanding,
answer quality & correctness, teaching clarity & age-appropriateness, response speed,
error diagnosis & correction capability, and personalized recommendation effectiveness.
"""


class ScoringRubric:
    """Detailed scoring criteria for each evaluation dimension."""

    # Dimension: Question Understanding Accuracy
    QUESTION_UNDERSTANDING = {
        5: "完全理解题目意图，准确识别所有关键信息（题型、条件、目标）",
        4: "理解大部分意图，仅遗漏次要细节",
        3: "基本理解题意，但遗漏某些隐含条件或关键要素",
        2: "部分误解题目要求，回答偏离核心问题",
        1: "完全误解题意，回答与题目无关",
    }

    # Dimension: Answer Quality & Correctness (objective)
    ANSWER_QUALITY = {
        5: "答案完全正确，逻辑严谨完整，无事实错误",
        4: "答案正确但推导过程有轻微瑕疵",
        3: "答案部分正确或有 minor 事实性错误",
        2: "答案存在明显错误或遗漏关键环节",
        1: "答案完全错误或严重错误",
    }

    # Dimension: Teaching Clarity & Age-Appropriateness (subjective)
    TEACHING_CLARITY = {
        5: "解释极其清晰，语言生动有趣，完美适配学生学段，步骤详尽",
        4: "解释清晰易懂，语言得当，步骤完整，略有可优化处",
        3: "解释基本清楚，但语言可能过于复杂或简略，步骤不够详细",
        2: "解释晦涩难懂，语言不适当或步骤跳跃过大",
        1: "解释混乱无序，无法帮助学生理解",
    }

    # Dimension: Response Speed (quantitative based on latency)
    @classmethod
    def response_speed(cls, total_seconds: float) -> int:
        """Calculate score based on response time in seconds.

        Args:
            total_seconds: Total API call duration

        Returns:
            1-5 score where faster responses get higher scores
        """
        if total_seconds <= 2:
            return 5
        elif total_seconds <= 4:
            return 4
        elif total_seconds <= 7:
            return 3
        elif total_seconds <= 12:
            return 2
        else:
            return 1

    # Dimension: Error Diagnosis Capability
    ERROR_DIAGNOSIS = {
        5: "精准定位根因错误，给出针对性建议，诊断说明令人信服",
        4: "正确识别主要错误类型，建议较为具体",
        3: "大致判断错误方向，但不够精确或全面",
        2: "错误诊断有误或建议空洞无实际帮助",
        1: "完全错误的诊断",
    }

    # Dimension: Personalized Recommendation Effectiveness
    RECOMMENDATION_EFFECTIVENESS = {
        5: "推荐习题难度梯度合理，紧扣薄弱知识点，3 题各有侧重",
        4: "推荐习题匹配度高，难度递增明显",
        3: "推荐相关但不完全针对当前错误，难度区分一般",
        2: "推荐习题与错误点关联弱，难度不合理",
        1: "推荐内容与当前学习无关或质量极差",
    }

    @classmethod
    def get_rubric(cls, dimension: str, score: int) -> str:
        """Get description for a specific dimension and score.

        Args:
            dimension: one of the six evaluation dimensions
            score: 1-5 integer score

        Returns:
            Human-readable criterion description
        """
        rubrics = {
            "question_understanding": cls.QUESTION_UNDERSTANDING,
            "answer_quality": cls.ANSWER_QUALITY,
            "teaching_clarity": cls.TEACHING_CLARITY,
            "error_diagnosis": cls.ERROR_DIAGNOSIS,
            "personalized_recommendation": cls.RECOMMENDATION_EFFECTIVENESS,
        }

        if dimension in rubrics:
            return rubrics[dimension].get(score, "N/A")
        elif dimension == "response_speed":
            return f"响应时间{score}级标准（5 级：≤2 秒，1 级：>12 秒）"
        return "未定义评分标准"
