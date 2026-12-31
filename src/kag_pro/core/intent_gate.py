"""Pre-retrieval intent gate and referential follow-up helper.

Separates non-study conversational turns (greetings, chitchat, system-meta
questions) from study questions BEFORE stage detection and retrieval, so
utterances like "你好" never trigger textbook retrieval, citations, or
inherited stage/subject badges.

Pure stdlib module so it can be shared by EducationOrchestrator,
frontend/server.py, and Cloud Run's cloudrun_entry.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentType = Literal["study", "greeting", "chitchat", "meta"]


@dataclass(frozen=True)
class IntentResult:
    """Result of pre-retrieval intent classification."""

    intent: IntentType
    reply: str = ""

    @property
    def is_study(self) -> bool:
        return self.intent == "study"


_GREETING_REPLY = (
    "你好！今天想一起弄懂什么知识点？你可以直接发一道题目，或者告诉我你卡住的概念。"
)
_META_REPLY = (
    "我是 KAG-Pro 智能学科助教，覆盖小学到高中的主要学科。"
    "你可以直接发一道题目或概念，用「速答」获取结论与教材依据，"
    "或切换「引导」一步步理清思路。现在想先学哪一科、哪道题？"
)
_THANKS_REPLY = "不客气！还有其他题目或知识点想一起弄懂吗？"
_BYE_REPLY = "再见！下次遇到想弄懂的题目或知识点，随时来找我。"
_ACK_REPLY = "收到！如果有想弄懂的学科题目或知识点，直接发给我就可以。"
_CHITCHAT_REPLY = (
    "哈哈，我更擅长陪你一起攻克学习难题～"
    "今天想看哪一科的知识点，或者发一道题目我们一起来拆解？"
)

# Leading/trailing punctuation stripped during lightweight normalization
_EDGE_PUNCT_RE = re.compile(
    r"^[\s\.,!?;:，。！？；：、~～·…\-—_\"'“”‘’()（）\[\]【】]+|"
    r"[\s\.,!?;:，。！？；：、~～·…\-—_\"'“”‘’()（）\[\]【】]+$"
)
_INNER_SPACE_RE = re.compile(r"\s+")

# Strong academic / study cues — if any appear, never hijack as greeting/chitchat
_STUDY_CUES: tuple[str, ...] = (
    # Language / translation / grammar study asks (e.g. "你好用英语怎么说？")
    "怎么说", "什么意思", "翻译", "用法", "造句", "语法", "时态", "过去式", "过去分词",
    "拼写", "读音", "发音", "默写", "背诵", "古诗", "文言文", "作文", "阅读理解", "成语",
    # Subjects & stages
    "数学", "语文", "英语", "物理", "化学", "生物", "历史", "地理", "政治", "道法",
    "道德与法治", "科学", "信息技术", "通用技术", "小学", "初中", "高中",
    # Core math/science concepts
    "方程", "函数", "导数", "积分", "几何", "三角", "勾股", "因式", "配方", "分数",
    "小数", "面积", "周长", "体积", "概率", "统计", "数列", "向量", "不等式", "公式",
    "定理", "证明", "求解", "计算", "化简", "配平", "浓度", "盐水", "压强", "浮力",
    "电流", "电阻", "电压", "功率", "牛顿", "力学", "光学", "电磁", "光合", "呼吸作用",
    "细胞", "核酸", "基因", "遗传", "氧化", "还原", "酸碱", "溶液", "分子", "原子",
    "离子", "质量", "密度", "速度", "加速度", "能量", "动量", "化学式", "元素",
    # Problem-solving / tutoring phrasing
    "题目", "例题", "练习", "作业", "考试", "答案", "解析", "步骤", "思路", "知识点",
    "概念", "原理", "区别", "比较", "联系", "原因", "为什么", "怎么算", "怎么解",
    "怎么做", "怎么求", "如何解", "如何算", "多少", "等于",
)

# Math / science symbolic cues (equations, units, LaTeX, Latin identifiers like DNA/RNA/H2O)
_STUDY_SYMBOL_RE = re.compile(
    r"[\$=^√±×÷≤≥≠]|"
    r"\b(?:dna|rna|atp|ph|co2|h2o|o2|nacl|sin|cos|tan|log)\b|"
    r"[a-zA-Z]\s*[\^=+\-*/]\s*\d|\d+\s*[+\-*/=]\s*\d+|"
    r"\d+(?:\.\d+)?\s*(?:%|克|千克|米|厘米|千米|秒|小时|分钟|升|毫升|度|牛|帕|伏|安|欧|瓦|焦|mol|kg|cm|km|m/s)",
    re.IGNORECASE,
)

# Guided-mode student attempts, short choice answers, or stuck signals -> must stay study
_GUIDED_ATTEMPT_EXACT: frozenset[str] = frozenset({
    "a", "b", "c", "d", "对", "错", "正确", "错误", "是", "不是",
    "选a", "选b", "选c", "选d", "我选a", "我选b", "我选c", "我选d",
    "不会", "不知道", "不懂", "没思路", "卡住了", "卡住", "卡壳", "忘了", "忘记了",
    "不太懂", "看不懂", "不确定", "提示", "提示一下", "给点提示", "再提示一下",
    "看解析", "完整解析", "查看完整解析", "直接告诉我", "告诉我答案",
})

_GUIDED_ATTEMPT_SUBSTRINGS: tuple[str, ...] = (
    "不会做", "没思路", "卡住", "不懂", "听不懂", "看不懂", "给点提示", "提示一下",
    "完整解析", "我选", "我觉得", "应该是", "是不是", "因为", "所以",
)

# Pure numeric / fraction / short algebraic answer (e.g., "42", "-3.5", "3/4", "x=2")
_NUMERIC_ANSWER_RE = re.compile(
    r"^(?:[a-zA-Z]\s*=\s*)?[-+]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?(?:%|°|克|米|秒|元|个|只|次)?$"
)

# Referential follow-ups that rely on conversation history to locate the topic
_FOLLOWUP_EXACT: frozenset[str] = frozenset({
    "继续", "然后呢", "接着呢", "后面呢", "下一步呢", "下一步", "那下一步呢",
    "第一步呢", "第二步呢", "第三步呢", "那第一步呢", "那第二步呢", "那第三步呢",
    "上一步呢", "这一步呢", "那一步呢", "再讲一遍", "再说一遍", "没听懂",
    "展开说说", "详细说说", "能展开讲讲吗", "举个例子", "能举个例子吗",
    "换个方法", "还有别的方法吗", "为什么呢", "为什么呀", "怎么来的",
})

_FOLLOWUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:(?:好的|好|谢谢|嗯|明白|明白了|懂了)[,，\s]*)?(?:那|这)?第[一二三四五六七八九十\d]+步"),
    re.compile(r"^(?:(?:好的|好|谢谢|嗯|明白|明白了|懂了)[,，\s]*)?(?:那|这)?(?:下一|上一|后面|接着|然后)(?:步|呢|怎么|怎么算|怎么做|是什么|要干嘛)"),
    re.compile(r"^(?:(?:好的|好|谢谢|嗯|明白|明白了|懂了)[,，\s]*)?(?:那|这|它|这个|那个|上面|刚才|前面)(?:个|步|题|公式|结论|步骤)?(?:呢|吗|怎么|为啥|为什么|是什么|不对|对吗)"),
    re.compile(r"^(?:(?:好的|好|谢谢|嗯|明白|明白了|懂了)[,，\s]*)?(?:再|能再|可以再)?(?:讲一遍|说一遍|解释一下|展开|详细|举个例子|换一种方法|换个方法)"),
)

# Explicit domain/stage cues used to decide whether a follow-up itself names a subject/stage
_EXPLICIT_SUBJECT_STAGE_CUES: tuple[str, ...] = (
    "小学", "初中", "高中", "大学",
    "数学", "语文", "英语", "物理", "化学", "生物", "历史", "地理", "政治", "道法",
    "科学", "信息", "通用技术",
    "方程", "函数", "导数", "积分", "勾股", "三角", "因式", "配方", "概率", "数列",
    "牛顿", "压强", "浮力", "欧姆", "电路", "光学", "电磁", "化学方程式", "配平",
    "溶液", "盐水", "浓度", "氧化", "酸碱", "细胞", "光合", "核酸", "基因", "遗传",
    "古诗", "文言文", "时态", "过去式", "语法",
)

# Non-study intent match tables
_GREETING_EXACT: frozenset[str] = frozenset({
    "你好", "您好", "你好呀", "你好啊", "你好哇", "您好呀", "你好你好",
    "哈喽", "哈罗", "嗨", "嗨喽", "喂", "在吗", "在不在", "在么", "有人吗",
    "早", "早安", "早上好", "上午好", "中午好", "下午好", "晚上好",
    "老师好", "助教好", "同学好", "你好老师", "老师你好", "助教你好",
    "hi", "hello", "hey", "yo", "nihao", "hi there", "hello there",
    "good morning", "good afternoon", "good evening",
})

_GREETING_REGEX = re.compile(
    r"^(?:(?:你好|您好|哈喽|嗨|老师好|助教好|早上好|下午好|晚上好|hi|hello|hey)"
    r"[\s,，!！~～]*){1,3}(?:呀|啊|哇|吗|在吗|请问在吗|there)?$",
    re.IGNORECASE,
)

_META_EXACT: frozenset[str] = frozenset({
    "你是谁", "你是谁呀", "你是谁啊", "你叫什么", "你叫什么名字", "你是什么",
    "你是哪个模型", "你是什么模型", "你是什么ai", "你是ai吗", "你是机器人吗",
    "你能做什么", "你能干什么", "你都能做什么", "你可以做什么", "你有什么功能",
    "你会什么", "你会干什么", "怎么用", "怎么使用", "如何使用", "使用说明",
    "介绍一下你自己", "介绍一下你", "自我介绍", "介绍一下功能", "功能介绍",
    "who are you", "what are you", "what can you do", "help",
})

_META_REGEX = re.compile(
    r"^(?:(?:你好|您好|嗨|hi|hello)[,，\s]*)?(?:请问)?"
    r"(?:你是谁|你叫什么(?:名字)?|你是(?:什么|哪个)(?:模型|ai|助手|助教|机器人)?|"
    r"你(?:能|可以|都能)(?:做什么|干什么|帮我做什么)|你有什么功能|"
    r"(?:这个|你)(?:怎么用|怎么使用|如何使用)|介绍一下你自己|自我介绍)$",
    re.IGNORECASE,
)

_THANKS_EXACT: frozenset[str] = frozenset({
    "谢谢", "谢谢你", "谢谢啦", "谢谢啊", "谢谢老师", "感谢", "多谢", "非常感谢",
    "太感谢了", "辛苦了", "thanks", "thank you", "thx", "ty",
})

_BYE_EXACT: frozenset[str] = frozenset({
    "再见", "拜拜", "拜", "回头见", "下次见", "晚安",
    "bye", "goodbye", "see you", "good night",
})

_ACK_EXACT: frozenset[str] = frozenset({
    "哈哈", "哈哈哈", "哈哈哈哈", "呵呵", "嘻嘻", "嘿嘿",
    "嗯", "嗯嗯", "哦", "哦哦", "好的", "好哒", "好滴", "好吧", "行", "行吧",
    "知道了", "了解了", "收到", "明白", "ok", "okay", "测试", "test", "testing",
})

_CASUAL_CHITCHAT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:今天|明天|现在)?天气(?:怎么样|好吗|好不好|如何)$"),
    re.compile(r"^(?:你)?(?:吃饭了吗|吃了吗|吃了没|在干嘛|在干什么|忙吗)$"),
    re.compile(r"^(?:你)?(?:几岁|多大了|在哪里|在哪儿)$"),
    re.compile(r"^(?:好无聊|无聊|好累|好困|讲个笑话|说个笑话|聊聊天|陪我聊天|随便聊聊)$"),
)


def _normalize_text(text: str) -> str:
    """Trim whitespace and outer punctuation, collapse internal whitespace."""
    cleaned = _INNER_SPACE_RE.sub(" ", (text or "").strip())
    return _EDGE_PUNCT_RE.sub("", cleaned).strip()


def is_referential_followup(question: str) -> bool:
    """Return True when ``question`` is a short contextual follow-up (e.g. '那第二步呢')."""
    norm = _normalize_text(question)
    if not norm or len(norm) > 40:
        return False
    low = norm.lower()
    if low in _FOLLOWUP_EXACT:
        return True
    return any(pat.search(norm) for pat in _FOLLOWUP_PATTERNS)


def has_explicit_subject_or_stage(question: str) -> bool:
    """Return True if the question itself names an explicit stage, subject, or domain term."""
    text = question or ""
    return any(cue in text for cue in _EXPLICIT_SUBJECT_STAGE_CUES) or bool(
        _STUDY_SYMBOL_RE.search(text)
    )


def _has_study_signal(question: str, norm: str) -> bool:
    """Guard against ever intercepting real academic questions, follow-ups, or attempts."""
    low = norm.lower()
    if is_referential_followup(question):
        return True
    if low in _GUIDED_ATTEMPT_EXACT:
        return True
    if _NUMERIC_ANSWER_RE.fullmatch(norm):
        return True
    if any(cue in norm for cue in _GUIDED_ATTEMPT_SUBSTRINGS):
        return True
    if any(cue in norm for cue in _STUDY_CUES):
        return True
    if _STUDY_SYMBOL_RE.search(question or ""):
        return True
    return False


def classify_query_intent(question: str) -> IntentResult:
    """Classify the current question BEFORE stage detection or retrieval.

    Only inspects ``question`` itself (never conversation history).
    Defaults conservatively to ``study`` whenever uncertain.
    """
    norm = _normalize_text(question)
    if not norm:
        return IntentResult(intent="greeting", reply=_GREETING_REPLY)

    # Guardrail first: never intercept academic questions, follow-ups, or guided attempts
    if _has_study_signal(question, norm):
        return IntentResult(intent="study")

    low = norm.lower()

    # System-meta questions (identity / capabilities / usage)
    if len(norm) <= 32 and (low in _META_EXACT or _META_REGEX.fullmatch(norm)):
        return IntentResult(intent="meta", reply=_META_REPLY)

    # Pure greetings
    if len(norm) <= 24 and (low in _GREETING_EXACT or _GREETING_REGEX.fullmatch(norm)):
        return IntentResult(intent="greeting", reply=_GREETING_REPLY)

    # Short social / chitchat turns
    if len(norm) <= 24:
        if low in _THANKS_EXACT:
            return IntentResult(intent="chitchat", reply=_THANKS_REPLY)
        if low in _BYE_EXACT:
            return IntentResult(intent="chitchat", reply=_BYE_REPLY)
        if low in _ACK_EXACT:
            return IntentResult(intent="chitchat", reply=_ACK_REPLY)
        if any(pat.fullmatch(norm) for pat in _CASUAL_CHITCHAT_PATTERNS):
            return IntentResult(intent="chitchat", reply=_CHITCHAT_REPLY)

    return IntentResult(intent="study")


def build_retrieval_query(
    question: str,
    history: list[dict] | None = None,
) -> str:
    """Build the retrieval query for a study turn.

    - For standalone questions: returns ``question`` unchanged.
    - For referential follow-ups (e.g. "那第二步呢"): prepends the most recent
      anchor study question from ``history`` (skipping greetings/chitchat) so
      retrieval can locate the relevant textbook chunks without inheriting the
      previous turn's stage/subject onto unrelated questions.
    """
    if not history or not is_referential_followup(question):
        return question

    anchor: str | None = None
    fallback_study: str | None = None
    for turn in reversed(history):
        if not isinstance(turn, dict):
            continue
        if turn.get("role") != "user":
            continue
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        if not classify_query_intent(content).is_study:
            continue
        if fallback_study is None:
            fallback_study = content
        if not is_referential_followup(content):
            anchor = content
            break

    context_q = anchor or fallback_study
    if not context_q:
        return question
    return f"{context_q} {question}"
