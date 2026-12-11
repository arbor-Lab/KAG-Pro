"""Error type classifier for student answers across K-12 stages."""

import json
import os
import re
import time
from enum import Enum

from pydantic import BaseModel, Field


class ErrorClassifier:
    """Classify student error types and map them to knowledge points."""

    ERROR_PATTERNS = {
        "missing_root": {
            "keywords": ["x²", "x^2", "二次方程", "平方"],
            "patterns": [],
            "knowledge_point": "一元二次方程求根",
            "hint": "一元二次方程通常有两个根，开平方时注意正负号都要考虑。",
        },
        "discriminant_error": {
            "keywords": ["判别式", "Δ", "delta", "b²-4ac"],
            "patterns": [],
            "knowledge_point": "判别式Δ=b²-4ac",
            "hint": "先计算判别式Δ=b²-4ac：Δ>0两个实根，Δ=0一个重根，Δ<0无实根。",
        },
        "sign_error": {
            "keywords": ["移项", "变号", "去括号变号"],
            "patterns": [],
            "knowledge_point": "代数运算符号规则",
            "hint": "移项时要变号（加变减、减变加），括号前有负号时去括号每一项都要变号。",
        },
        "calculation_error": {
            "keywords": ["计算", "等于多少", "得数", "+", "-", "×", "÷"],
            "patterns": [],
            "knowledge_point": "四则运算与代数计算",
            "hint": "请检查计算步骤：先乘除后加减，有括号先算括号内，注意移项变号。",
        },
        "formula_misapplication": {
            "keywords": ["a=F/m", "求加速度", "F=ma", "求根公式", "顶点公式", "S=", "C="],
            "patterns": [],
            "knowledge_point": "公式应用",
            "hint": "请确认公式中每个符号的含义，特别注意正负号和分母。",
        },
        "incomplete_factorization": {
            "keywords": ["因式分解", "分解", "提取公因式"],
            "patterns": [],
            "knowledge_point": "因式分解",
            "hint": "因式分解要分解到不能再分为止，检查是否有公因式未提取或可用公式未用。",
        },
        "distribution_error": {
            "keywords": ["分配律", "括号", "乘法分配", "去括号"],
            "patterns": [],
            "knowledge_point": "乘法分配律",
            "hint": "a×(b+c)=a×b+a×c，括号外的数要分别乘以括号内的每一项。",
        },
        "force_mass_confusion": {
            "keywords": ["重力是多少", "重量", "G=mg", "地球引力"],
            "patterns": [],
            "knowledge_point": "质量与重力的区别",
            "hint": "质量(kg)和重力(N)是不同的物理量。G=mg，g≈10N/kg。",
        },
        "equation_not_balanced": {
            "keywords": ["化学方程式", "配平", "反应", "→"],
            "patterns": [],
            "knowledge_point": "化学方程式配平",
            "hint": "配平化学方程式时先数反应前后各原子个数，通过调整系数使两边相等。不能改化学式只能改系数。",
        },
        "reaction_type_error": {
            "keywords": ["化合", "分解", "置换", "复分解", "反应类型"],
            "patterns": [],
            "knowledge_point": "化学反应类型判断",
            "hint": "化合:A+B→AB，分解:AB→A+B，置换:单质+化合物→新单质+新化合物，复分解:两种化合物交换成分。",
        },
        "circuit_analysis_error": {
            "keywords": ["串联", "并联", "电路", "短路", "电流", "电压"],
            "patterns": [],
            "knowledge_point": "电路分析",
            "hint": "串联电路电流处处相等，并联电路电压相等。先判断串并联关系再计算。",
        },
        "force_analysis_error": {
            "keywords": ["受力", "摩擦力", "重力", "弹力", "支持力"],
            "patterns": [],
            "knowledge_point": "受力分析",
            "hint": "受力分析按顺序：重力→弹力→摩擦力→其他力。不遗漏、不多画。",
        },
        "chemical_formula_error": {
            "keywords": ["化学式", "化合价", "分子式", "元素符号"],
            "patterns": [],
            "knowledge_point": "化学式书写与化合价",
            "hint": "书写化学式：正价在前负价在后，化合价代数和为零。注意大小写和角标。",
        },
        "equilibrium_error": {
            "keywords": ["平衡移动", "勒夏特列", "催化剂", "平衡"],
            "patterns": [],
            "knowledge_point": "化学平衡移动",
            "hint": "催化剂只改变速率不改变平衡位置。压强只影响有气体且分子数变化的反应。",
        },
        "trigonometric_error": {
            "keywords": ["sin", "cos", "tan", "三角函数", "诱导公式"],
            "patterns": [],
            "knowledge_point": "三角函数运算",
            "hint": "注意诱导公式中的符号变化：奇变偶不变，符号看象限。",
        },
                "concept_confusion": {
            "keywords": ["定义", "概念", "区别", "是什么"],
            "patterns": [],
            "knowledge_point": "基础概念",
            "hint": "请回顾相关定义，区分相似概念的关键差异。",
        },
        "missing_condition": {
            "keywords": ["条件", "当", "若", "已知", "设"],
            "patterns": [],
            "knowledge_point": "解题条件分析",
            "hint": "解题前先明确已知条件和隐含条件，特别是一元二次方程中a≠0的限制。",
        },
    }

    @classmethod
    def classify(
        cls,
        question: str,
        student_answer: str,
        correct_answer: str,
    ) -> dict:
        """Classify the error type and return diagnostic info."""
        best_match = None
        best_score = 0

        # Quadratic equation context detection
        is_quadratic = bool(re.search(r"x[²^2]|二次方程|平方", question))

        for error_type, config in cls.ERROR_PATTERNS.items():
            score = 0

            for kw in config["keywords"]:
                if kw in question or kw in student_answer:
                    score += 1

            # missing_root only applies to quadratic equations
            if error_type == "missing_root" and not is_quadratic:
                score = 0

            if len(student_answer) < len(correct_answer) * 0.5:
                # 缺失型错误的加权必须同样受 is_quadratic 约束：否则上面刚被清零的
                # missing_root 会被这里重新加分，导致任何"答案偏短"的诊断（物理、
                # 化学、英语……）都被误判成漏根。
                if error_type == "missing_root" and is_quadratic:
                    score += 2
                elif error_type == "missing_condition":
                    score += 1

            if score > best_score:
                best_score = score
                best_match = error_type

        if best_match is None or best_score == 0:
            best_match = "concept_confusion"

        config = cls.ERROR_PATTERNS[best_match]
        confidence = min(best_score / 5.0, 1.0)

        return {
            "error_type": best_match,
            "confidence": round(confidence, 2),
            "knowledge_point": config["knowledge_point"],
            "hint": config["hint"],
            "description": f"{config['hint'][:30]}...",
        }


# ---------------------------------------------------------------------------
# Two-tier classifier: deterministic fast path -> LLM Structured Output -> rule fallback
#
# The legacy rule classifier above stays untouched: it is the offline fallback, the
# regression baseline and the source of the 17-type taxonomy.
# ---------------------------------------------------------------------------

ErrorType = Enum("ErrorType", {name: name for name in ErrorClassifier.ERROR_PATTERNS}, type=str)


class ErrorDiagnosis(BaseModel):
    """Schema-validated diagnosis; `error_type` is constrained to the 17-type taxonomy."""

    error_type: ErrorType
    confidence: float = Field(ge=0.0, le=1.0)
    knowledge_point: str = Field(min_length=2, max_length=60)
    hint: str = Field(min_length=4, max_length=200)
    rationale: str = Field(default="", max_length=160)


_TAXONOMY_LINES = "\n".join(
    f"- {name}: 知识点「{cfg['knowledge_point']}」；典型纠正「{cfg['hint']}」"
    for name, cfg in ErrorClassifier.ERROR_PATTERNS.items()
)

_SYSTEM_PROMPT = f"""你是 K-12 错题诊断专家。给定题目、学生答案和参考答案，判断学生犯了哪一类错误。

可选错误类型（必须从中选择唯一一个，用英文标识符输出）：
{_TAXONOMY_LINES}

判断规则：
1. 先看学生答案与参考答案的差异性质，不要只看题目学科；
2. 学生答案为空或完全无有效内容时，error_type 取 concept_confusion，confidence 不高于 0.3；
3. 只有学生确实漏掉方程的一个根时才用 missing_root，不要因为“答案比参考答案短”就用它；
4. knowledge_point 写具体知识点（不要写“基础概念”这类泛化词），hint 给出可执行的纠正方法，rationale 一句话说明判定依据。

只输出 JSON：
{{"error_type": "...", "confidence": 0.0, "knowledge_point": "...", "hint": "...", "rationale": "..."}}"""

_FEW_SHOT = [
    {
        "question": "解方程 x² - 5x + 6 = 0",
        "correct": "x=2 或 x=3",
        "student": "x=3",
        "answer": {
            "error_type": "missing_root",
            "confidence": 0.92,
            "knowledge_point": "一元二次方程求根",
            "hint": "因式分解得(x-2)(x-3)=0，两个因式分别为零，两个根都要写。",
            "rationale": "只写出一个根，遗漏 x=2。",
        },
    },
    {
        "question": "一个 2kg 的物体受到的重力是多少？(g 取 10N/kg)",
        "correct": "G=mg=2×10=20N",
        "student": "2N",
        "answer": {
            "error_type": "force_mass_confusion",
            "confidence": 0.9,
            "knowledge_point": "质量与重力的区别",
            "hint": "质量单位是 kg，重力单位是 N，二者差一个 g 因子：G=mg。",
            "rationale": "学生直接拿质量数值当重力，漏乘 g。",
        },
    },
    {
        "question": "配平化学方程式：Fe + O2 → Fe3O4",
        "correct": "3Fe + 2O2 → Fe3O4",
        "student": "Fe + 2O2 → Fe3O4",
        "answer": {
            "error_type": "equation_not_balanced",
            "confidence": 0.93,
            "knowledge_point": "化学方程式配平",
            "hint": "先数 Fe：右边 3 个，左边就要 3；再数 O：右边 4 个，左边 2O2 正好 4 个。",
            "rationale": "铁原子左右数目不等，方程式未配平。",
        },
    },
]


def _is_blank_or_noise(answer: str) -> bool:
    """Deterministic fast path: blank answer or punctuation/whitespace only.

    A single character like "9" or "8" is a legitimate numeric attempt and must go to the model,
    so only answers with no word characters at all short-circuit.
    """
    text = (answer or "").strip()
    if not text:
        return True
    return len(re.sub(r"[\W_]+", "", text)) == 0


class StructuredErrorClassifier:
    """Two-tier error classifier.

    Tier 1 (deterministic): blank / punctuation-only answers short-circuit to `concept_confusion`
    with low confidence — no API call, no hallucinated specificity.
    Tier 2 (LLM Structured Output): schema-validated diagnosis constrained to the 17-type taxonomy.
    Any API or validation failure falls back to the legacy rule classifier, so offline tests and
    degraded deployments keep working.
    """

    def __init__(
        self,
        client=None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 400,
        fallback: type[ErrorClassifier] | None = None,
        offline: bool = False,
    ):
        from kag_pro.utils.config import get_config

        config = get_config()
        # DIAGNOSIS_MODEL lets deployments pick a cheap non-reasoning model for classification
        # instead of inheriting a long-CoT LLM_MODEL.
        self._model = model or os.getenv("DIAGNOSIS_MODEL") or config["llm_model"]
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._fallback = fallback or ErrorClassifier
        self._client = client
        if offline:
            self._client = None
        elif self._client is None and config.get("openai_api_key"):
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=config["openai_api_key"],
                    base_url=config["openai_base_url"],
                )
            except Exception:  # noqa: BLE001 - missing dependency must not break construction
                self._client = None

    # -- public API ---------------------------------------------------------
    def classify(self, question: str, student_answer: str, correct_answer: str) -> dict:
        if _is_blank_or_noise(student_answer):
            base = self._fallback.classify(question, student_answer, correct_answer)
            return {
                **base,
                "error_type": "concept_confusion",
                "confidence": 0.2,
                "hint": "学生未作答或答案无有效内容，先确认是否理解题意，再判断具体错因。",
                "rationale": "空答/无意义答案，走确定性快路径。",
                "source": "fast_path",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0},
            }
        if self._client is None:
            return self._rule_fallback(question, student_answer, correct_answer, "no_llm_client")

        t0 = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": self._user_prompt(question, student_answer, correct_answer)},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:  # noqa: BLE001 - degrade instead of failing the request
            return self._rule_fallback(question, student_answer, correct_answer, f"api_error:{exc}")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage = getattr(response, "usage", None)
        raw = (response.choices[0].message.content or "").strip()
        try:
            payload = json.loads(self._strip_fence(raw))
            diagnosis = ErrorDiagnosis.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - schema violation => rule fallback
            return self._rule_fallback(question, student_answer, correct_answer, f"schema_error:{exc}")

        return {
            "error_type": diagnosis.error_type.value,
            "confidence": round(diagnosis.confidence, 2),
            "knowledge_point": diagnosis.knowledge_point,
            "hint": diagnosis.hint,
            "description": f"{diagnosis.hint[:30]}...",
            "rationale": diagnosis.rationale,
            "source": "llm",
            "usage": {
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "latency_ms": latency_ms,
            },
        }

    def get_enrichment(self, query: str) -> dict:  # pragma: no cover - interface parity only
        return {"prerequisites": [], "related": [], "mistakes": []}

    # -- internals ----------------------------------------------------------
    @staticmethod
    def _strip_fence(text: str) -> str:
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        return text

    @staticmethod
    def _user_prompt(question: str, student: str, correct: str) -> str:
        shots = "\n\n".join(
            f"题目：{s['question']}\n参考答案：{s['correct']}\n学生答案：{s['student']}\n"
            f"正确诊断：{json.dumps(s['answer'], ensure_ascii=False)}"
            for s in _FEW_SHOT
        )
        return (
            f"以下是三个已确认的示例：\n\n{shots}\n\n"
            f"现在诊断这一条：\n题目：{question}\n参考答案：{correct}\n学生答案：{student}"
        )

    def _rule_fallback(self, question: str, student: str, correct: str, reason: str) -> dict:
        base = self._fallback.classify(question, student, correct)
        return {
            **base,
            "source": "rule_fallback",
            "fallback_reason": reason,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0},
        }
