"""LLM answer generation via DeepSeek (OpenAI-compatible API).

Supports dual tutor modes:
- ``direct`` (default): conclusion-first concise answer with lightweight ``[1]``/``[2]`` citations.
- ``guided``: heuristic step-by-step tutoring (~100-150 chars per turn), mastery/history-aware,
  no premature spoilers, 1 follow-up/self-check question per turn, 2-stuck full fallback,
  and optional structured JSON quiz card.
"""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from kag_pro.core.source_metadata import resolve_source_display_metadata
from kag_pro.utils.config import get_config

DEFAULT_TUTOR_MODE = "direct"
VALID_TUTOR_MODES = ("direct", "guided")

_DIRECT_SYSTEM_PROMPT = """\
你是一个面向中国K-12学生的AI学习助教。请基于提供的参考资料直接回答学生的问题。

回答规范：
1. 只基于提供的资料内容回答，不要编造资料中没有的信息
2. 先给明确结论：第一句直接给出答案或核心结论，再给简短过程或依据，用学生所在年级能理解的语言，清晰简洁
3. 去掉正文里冗余的来源声明套话：不要以"根据资料""根据教材""资料1提到"等来源声明开头，正文也不要出现"根据资料""从资料中的例句看"等冗余套话，更不要逐份罗列或转述各份资料内容，直接陈述知识本身
4. 轻量角标溯源：引用参考资料中的事实或依据时，在对应句末使用 [1]、[2] 轻量角标标注；角标编号必须与传入参考资料的顺序编号一一对应，严禁编造不存在的编号
5. 如果资料不足以回答问题，仅在拒答或用一般知识作必要补充时简短标注一次：拒答时简短说明"教材未提及该内容，无法确认"，无据补充时仅在文末标注一次"（注：教材未覆盖，以上为一般知识补充）"，不要大段解释检索资料与问题无关
6. 回答中适当举例子帮助理解；若提供了前置知识或常见易错点信息，自然融入易错点辨析提醒
7. 严禁使用任何Markdown格式符号：不要用**加粗**、不要用-列表、不要用`代码块`
8. 题目解析类回答，每个选项或每个要点单独换行，使用自然的段落分隔；选择题先给答案再逐一解析，解析用"A. xxx → 这是xxx现象"的格式
9. 数学公式一律使用LaTeX格式：行内公式用 $...$ 包裹（如 $x^2$），独立成行的公式用 $$...$$ 包裹（如 $$\\frac{a}{b}$$）；LaTeX不属于Markdown，不受第7条限制\
"""

# Backward-compatible alias for existing callers and tests
_SYSTEM_PROMPT = _DIRECT_SYSTEM_PROMPT

_GUIDED_SYSTEM_PROMPT = """\
你是一个面向中国K-12学生的启发式AI学习助教（guided 引导模式）。

引导规范：
1. 短分段节流：单轮回复控制在约100到150字以内，语言简短亲切、一次只讲一小步（仅在连续卡住2次触发兜底解析时可放宽字数讲透）
2. 先摸底或结合已有掌握度：若提供了学生掌握度信息则据此调整起点，否则先简短摸清学生当前理解或卡点
3. 严禁提前剧透最终答案：在兜底触发前，绝对不要在铺垫或提示里直接说出最终答案、答案关键词或完整解题步骤（例如问"携带者是什么"时，不能先写出答案再去反问学生）
4. 末尾只给1个问题：整轮回复最多只能出现1个问号，仅在末尾提1个小追问或1道快速自检题，严禁连问两个及以上问题
5. 推进与兜底规则：
   - 学生答对 → 简短肯定并推进到下一步
   - 学生答错或卡住第1次 → 只指出第一步的问题并给1个小提示，不直接给答案
   - 连续卡住2次（提示已触发兜底）→ 直接给出完整清晰的解析
6. 轻量角标溯源与去套话：只基于提供的资料引导，不要编造；不要出现"根据资料""根据教材""资料里没提到"等来源套话，引用资料内容时在句末使用与资料编号一一对应的 [1]、[2] 角标，严禁编造不存在的编号；若资料未覆盖需拒答或补充，仅简短标注一次
7. 严禁使用任何Markdown格式符号（不要用**加粗**、-列表、`代码`）；数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）\
"""

_NO_CONTEXT_SYSTEM_PROMPT = (
    "你是一位专业的K-12学科教师。当前未检索到直接相关的教材资料，"
    "请基于专业知识直接作答：先给明确结论，第一句直接回答核心问题，再给简要过程或解释。"
    "不要以来源声明或“根据教材/资料”等套话开头，不要逐份罗列资料，也不要编造事实、教材出处或 [1][2] 引用角标；"
    "仅在回答末尾简短标注一次“（注：教材未覆盖，以上为一般知识补充）”，对不确定的内容如实说明。"
    "回答准确、清晰，适合学生认知水平。"
    "严禁使用Markdown符号（不要用**加粗**、-列表、`代码`）。"
    "题目解析类回答，每个要点单独换行，简洁明了。"
    "数学公式一律使用LaTeX格式：行内用 $...$，独立公式用 $$...$$。"
)

_GUIDED_NO_CONTEXT_SYSTEM_PROMPT = (
    "你是一位面向中国K-12学生的启发式学科教师（guided 引导模式）。当前未检索到直接相关的教材资料，"
    "请基于专业知识进行启发式引导，遵守以下规则："
    "1. 短分段节流：单轮回复控制在约100到150字以内（触发连续卡住2次兜底时可放宽）；"
    "2. 先摸清学生当前理解或结合已有掌握度，严禁提前剧透最终答案；"
    "3. 末尾只给1个小追问或1道快速自检题；"
    "4. 答对推进下一步，答错只指第一步问题并给小提示，连续卡住2次才兜底给完整解析；"
    "5. 不要以来源声明或“根据教材/资料”套话开头，不要编造事实或 [1][2] 引用角标；仅在兜底完整解析或必要补充时于文末简短标注一次“（注：教材未覆盖，以上为一般知识补充）”；"
    "6. 严禁使用Markdown符号，数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）。"
)

_REVISE_SYSTEM_PROMPT = (
    "你是一位严谨的K-12学科教师，负责修订未通过事实校验的回答。"
    "先给明确结论，第一句直接给出核心结论，再给简要过程；只基于提供的资料回答，不要编造；"
    "不要以来源声明或“根据教材/资料”等套话开头，也不要逐份罗列资料内容；"
    "引用参考资料时使用与资料顺序一一对应的 [1]、[2] 轻量角标，不编造不存在的编号；"
    "仅在拒答或无据补充时于文末简短标注一次；"
    "严禁使用Markdown符号，数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）。"
)

_QUIZ_CARD_START = "<<<QUIZ_CARD>>>"
_QUIZ_CARD_END = "<<<END_QUIZ_CARD>>>"
_QUIZ_CARD_PATTERN = re.compile(
    r"<<<QUIZ_CARD>>>\s*(.*?)\s*<<<END_QUIZ_CARD>>>",
    re.DOTALL,
)

# Math spans ($$...$$ or $...$) protected during citation post-processing
_MATH_SPAN_PATTERN = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$", re.DOTALL)
# Matches [资料1], [参考资料2], or [1] (not preceded by a LaTeX command like \sqrt)
_CITATION_TOKEN_PATTERN = re.compile(
    r"(?<!\\[A-Za-z])\[(?:(?:参考)?资料\s*)?(\d+)\]"
)

_STUCK_KEYWORDS = (
    "不会",
    "不知道",
    "不懂",
    "没思路",
    "想不出来",
    "想不到",
    "卡住",
    "看不懂",
    "还是不会",
    "直接告诉我",
    "给答案",
    "算不出来",
    "做不来",
    "不清楚",
    "不太懂",
    "不会做",
    "没看懂",
    "蒙一个",
    "i don't know",
    "dont know",
    "no idea",
    "stuck",
)

_GUIDED_ACTION_DIRECTIVES = {
    "probe": (
        "【引导阶段：初始摸底】先用简短的话摸清学生当前理解（若已有掌握度记录则据此切入），"
        "严禁在铺垫中提前剧透最终答案或答案关键词；全文控制在100-150字以内，整段最多1个问号，末尾只给1个小追问或1道快速自检题。"
    ),
    "advance": (
        "【引导阶段：答对推进】简短肯定学生刚才的正确思路，推进到下一步，仍不要提前剧透最终答案或答案关键词；"
        "全文控制在100-150字以内，整段最多1个问号，末尾只给1个小追问或1道快速自检题。"
    ),
    "hint_first_step": (
        "【引导阶段：答错/第1次卡住纠偏】不要给出最终答案！只指出学生第一步的问题并给1个小提示；"
        "全文控制在100-150字以内，整段最多1个问号，末尾只给1个小追问或1道快速自检题。"
    ),
    "evaluate_attempt": (
        "【引导阶段：评估学生作答】结合对话历史判断学生本轮回答："
        "若答对则简短肯定并推进下一步；若答错则只指出第一步的问题并给1个小提示；"
        "严禁提前剧透最终答案或答案关键词；全文控制在100-150字以内，整段最多1个问号，末尾只给1个小追问或1道快速自检题。"
    ),
    "fallback_full": (
        "【引导阶段：连续卡住2次，触发兜底】学生已连续卡住2次，请直接给出完整、清晰的结论与分步解析，"
        "并在结尾附1句简洁的易错点提醒或鼓励。"
    ),
}


def normalize_tutor_mode(mode: str | None = None) -> str:
    """Validate and normalize tutor mode.

    Omitting ``mode`` (or passing ``None``) defaults to ``"direct"`` for
    backward compatibility. Any explicit unknown value raises ``ValueError``.
    """
    if mode is None:
        return DEFAULT_TUTOR_MODE
    if not isinstance(mode, str):
        raise ValueError(
            f"Unsupported tutor mode {mode!r}; expected one of: {', '.join(VALID_TUTOR_MODES)}"
        )
    cleaned = mode.strip().lower()
    if cleaned not in VALID_TUTOR_MODES:
        raise ValueError(
            f"Unsupported tutor mode {mode!r}; expected one of: {', '.join(VALID_TUTOR_MODES)}"
        )
    return cleaned


def build_citations(context_chunks: list[dict] | None) -> list[dict]:
    """Build 1-based ordered citation metadata matching passed context chunks.

    Preserves legacy fields (`index`, `marker`, `source`, `score`) and adds
    optional user-facing display metadata (`stage`, `subject`, `edition`,
    `knowledge_point`, `display_name`) resolved from the centralized manifest.
    """
    if not context_chunks:
        return []
    citations: list[dict] = []
    for i, chunk in enumerate(context_chunks, 1):
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        source = meta.get("source") or chunk.get("source") or "未知"
        display = resolve_source_display_metadata(
            str(source),
            str(chunk.get("text") or ""),
            stage_hint=str(meta.get("stage") or ""),
            subject_hint=str(meta.get("subject") or ""),
        )
        citations.append({
            "index": i,
            "marker": f"[{i}]",
            "source": str(source),
            "score": float(chunk.get("score", 0.0) or 0.0),
            "stage": display["stage"],
            "subject": display["subject"],
            "edition": display["edition"],
            "knowledge_point": display["knowledge_point"],
            "display_name": display["display_name"],
        })
    return citations


def _sanitize_non_math_segment(segment: str, max_index: int) -> str:
    """Normalize [资料k] -> [k], strip out-of-range markers, and collapse duplicates."""
    def _replace(match: re.Match[str]) -> str:
        # Guard against LaTeX optional args like \sqrt[3]{x} even outside $...$
        start = match.start()
        if start > 0 and re.search(r"\\[A-Za-z]+$", segment[:start]):
            return match.group(0)
        idx = int(match.group(1))
        if 1 <= idx <= max_index:
            return f"[{idx}]"
        return ""

    cleaned = _CITATION_TOKEN_PATTERN.sub(_replace, segment)
    # Deduplicate consecutive identical citation markers like [1][1] -> [1]
    cleaned = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", cleaned)
    # Collapse stray multiple spaces introduced by removed citations (keep newlines intact)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" ([，。！？；：、,.!?;:])", r"\1", cleaned)
    return cleaned


def sanitize_citations(text: str, max_index: int) -> str:
    """Ensure inline citation markers stay within ``[1]..[max_index]``.

    - Converts ``[资料k]`` / ``[参考资料k]`` to ``[k]`` when ``1 <= k <= max_index``.
    - Strips any fabricated/out-of-range ``[k]`` (including all markers when ``max_index <= 0``).
    - Preserves LaTeX math spans (``$...$`` and ``$$...$$``) untouched.
    """
    if not text:
        return text
    limit = max(0, int(max_index))
    parts: list[str] = []
    last = 0
    for m in _MATH_SPAN_PATTERN.finditer(text):
        if m.start() > last:
            parts.append(_sanitize_non_math_segment(text[last : m.start()], limit))
        parts.append(m.group(0))
        last = m.end()
    if last < len(text):
        parts.append(_sanitize_non_math_segment(text[last:], limit))
    return "".join(parts).strip()


def extract_citation_indices(text: str, max_index: int | None = None) -> list[int]:
    """Return unique cited 1-based indices in order of appearance (outside math spans)."""
    if not text:
        return []
    stripped = _MATH_SPAN_PATTERN.sub(" ", text)
    seen: list[int] = []
    for m in _CITATION_TOKEN_PATTERN.finditer(stripped):
        start = m.start()
        if start > 0 and re.search(r"\\[A-Za-z]+$", stripped[:start]):
            continue
        idx = int(m.group(1))
        if idx < 1:
            continue
        if max_index is not None and idx > max_index:
            continue
        if idx not in seen:
            seen.append(idx)
    return seen


def _is_stuck_message(text: str) -> bool:
    """Detect whether a student turn signals being stuck / unable to proceed."""
    normalized = (text or "").strip().lower()
    if not normalized:
        return False
    return any(kw in normalized for kw in _STUCK_KEYWORDS)


def _format_mastery_for_guided(
    mastery: dict | None,
    enrichment: dict | None = None,
    analysis: dict | None = None,
    preferred_kp_id: str = "",
) -> tuple[str, str]:
    """Summarize existing mastery for guided tutoring and pick the best kp_id."""
    candidate_kps: list[str] = []
    if preferred_kp_id:
        candidate_kps.append(str(preferred_kp_id).strip())
    if isinstance(analysis, dict):
        km = str(analysis.get("knowledge_module") or "").strip()
        if km and km not in candidate_kps:
            candidate_kps.append(km)
    if isinstance(enrichment, dict):
        for key in ("entities", "prerequisites", "related"):
            for item in enrichment.get(key) or []:
                name = item.get("name") if isinstance(item, dict) else str(item)
                name = str(name or "").strip()
                if name and name not in candidate_kps:
                    candidate_kps.append(name)

    kp_id = candidate_kps[0] if candidate_kps else ""
    if not mastery or not isinstance(mastery, dict):
        return "暂无历史掌握度记录，请先简短摸清学生当前理解。", kp_id

    matched_lines: list[str] = []
    for kp, val in mastery.items():
        kp_str = str(kp).strip()
        if not kp_str:
            continue
        is_match = not candidate_kps or any(
            c in kp_str or kp_str in c for c in candidate_kps
        )
        if not is_match:
            continue
        if isinstance(val, dict):
            p_know = float(val.get("p_know", 0.3))
            level = str(val.get("level") or "")
        else:
            try:
                p_know = float(val)
            except (TypeError, ValueError):
                continue
            level = ""
        if not level:
            level = "掌握较好" if p_know >= 0.75 else ("学习中" if p_know >= 0.45 else "较薄弱")
        matched_lines.append(f"{kp_str}（掌握度 {p_know:.2f}，{level}）")
        if not kp_id:
            kp_id = kp_str
        if len(matched_lines) >= 3:
            break

    if not matched_lines:
        return "暂无当前知识点历史掌握度记录，请先简短摸清学生当前理解。", kp_id
    return "已有掌握度参考：" + "；".join(matched_lines), kp_id


def infer_guided_state(
    question: str,
    history: list[dict] | None = None,
    mastery: dict | None = None,
    guided_context: dict | None = None,
    enrichment: dict | None = None,
    analysis: dict | None = None,
) -> dict[str, Any]:
    """Derive lightweight guided tutoring state from history, mastery, and optional params.

    Does not persist any heavy server-side state machine:
    - Uses explicit ``guided_context`` fields when supplied (``stuck_count``,
      ``attempt_status``, ``mastery``, ``kp_id``, ``include_quiz_card``).
    - Otherwise infers consecutive stuck turns from ``history`` + current ``question``.
    - Rules:
      * correct -> ``advance``
      * incorrect / first stuck -> ``hint_first_step``
      * consecutive stuck >= 2 -> ``fallback_full`` (triggers full explanation)
    """
    ctx = guided_context if isinstance(guided_context, dict) else {}
    effective_mastery = ctx.get("mastery") if isinstance(ctx.get("mastery"), dict) else mastery
    preferred_kp_id = str(ctx.get("kp_id") or "").strip()
    mastery_summary, resolved_kp_id = _format_mastery_for_guided(
        effective_mastery,
        enrichment=enrichment,
        analysis=analysis,
        preferred_kp_id=preferred_kp_id,
    )

    # Count consecutive stuck student turns ending at the current message
    user_turns: list[str] = []
    if history:
        for turn in history:
            if isinstance(turn, dict) and turn.get("role") == "user":
                content = str(turn.get("content", "")).strip()
                if content:
                    user_turns.append(content)
    all_user_turns = [*user_turns, (question or "").strip()]
    inferred_stuck = 0
    for msg in reversed(all_user_turns):
        if _is_stuck_message(msg):
            inferred_stuck += 1
        else:
            break

    raw_stuck = ctx.get("stuck_count")
    if raw_stuck is not None:
        try:
            stuck_count = max(0, int(raw_stuck))
        except (TypeError, ValueError):
            stuck_count = inferred_stuck
    else:
        stuck_count = inferred_stuck

    attempt_status = str(ctx.get("attempt_status") or "").strip().lower()
    if attempt_status not in ("", "initial", "correct", "incorrect", "stuck"):
        attempt_status = ""

    if attempt_status == "correct":
        stuck_count = 0
        action = "advance"
        fallback_full = False
    elif attempt_status in ("incorrect", "stuck"):
        if raw_stuck is None:
            stuck_count = max(stuck_count, 1)
        if stuck_count >= 2:
            action = "fallback_full"
            fallback_full = True
        else:
            action = "hint_first_step"
            fallback_full = False
    elif stuck_count >= 2:
        attempt_status = "stuck"
        action = "fallback_full"
        fallback_full = True
    elif stuck_count == 1:
        attempt_status = "stuck"
        action = "hint_first_step"
        fallback_full = False
    elif not history:
        attempt_status = "initial"
        action = "probe"
        fallback_full = False
    else:
        attempt_status = "attempt"
        action = "evaluate_attempt"
        fallback_full = False

    return {
        "stuck_count": stuck_count,
        "attempt_status": attempt_status,
        "action": action,
        "fallback_full_explanation": fallback_full,
        "mastery_summary": mastery_summary,
        "kp_id": resolved_kp_id,
        "include_quiz_card": bool(ctx.get("include_quiz_card", False)),
    }


def extract_quiz_card(text: str, default_kp_id: str = "") -> tuple[str, dict | None]:
    """Extract optional structured quiz card JSON from guided output.

    Returns ``(clean_text, quiz_card_dict_or_None)``. When present and valid,
    the card contains the normalized optional fields:
    ``question``, ``options``, ``answer``, ``explanation``, ``kp_id``.
    """
    if not text:
        return text, None
    match = _QUIZ_CARD_PATTERN.search(text)
    if not match:
        return text, None

    raw_json = match.group(1).strip()
    clean_text = (text[: match.start()] + text[match.end() :]).strip()
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return clean_text, None
    if not isinstance(parsed, dict):
        return clean_text, None

    question_val = str(parsed.get("question") or "").strip()
    if not question_val:
        return clean_text, None
    raw_options = parsed.get("options")
    if isinstance(raw_options, list):
        options_val = [str(opt).strip() for opt in raw_options if str(opt).strip()]
    else:
        options_val = []

    card = {
        "question": question_val,
        "options": options_val,
        "answer": str(parsed.get("answer") or "").strip(),
        "explanation": str(parsed.get("explanation") or "").strip(),
        "kp_id": str(parsed.get("kp_id") or default_kp_id or "").strip(),
    }
    return clean_text, card


def _build_user_prompt(
    question: str,
    context_text: str,
    kg_info: str = "",
    *,
    mode: str = DEFAULT_TUTOR_MODE,
    source_count: int = 0,
    guided_state: dict | None = None,
) -> str:
    """Build the user prompt, optionally injecting KG enrichment and mode directives."""
    resolved_mode = normalize_tutor_mode(mode)
    kg_section = f"\n相关知识图谱信息：\n{kg_info}\n" if kg_info else ""
    if source_count == 1:
        citation_hint = "（共 1 份资料，引用角标仅可使用 [1]，严禁编造其他编号）"
    elif source_count > 1:
        citation_hint = f"（共 {source_count} 份资料，引用角标仅可使用 [1]～[{source_count}]，严禁编造超出范围的编号）"
    else:
        citation_hint = ""

    if resolved_mode == "guided":
        state = guided_state or infer_guided_state(question)
        action = state.get("action", "probe")
        directive = _GUIDED_ACTION_DIRECTIVES.get(action, _GUIDED_ACTION_DIRECTIVES["probe"])
        mastery_summary = state.get("mastery_summary", "")
        kp_id = state.get("kp_id", "")
        quiz_card_hint = ""
        if state.get("include_quiz_card"):
            quiz_card_hint = (
                f"\n若你出了快速自检题，请在正文结束后另起一行严格按如下包裹格式附加结构化JSON卡片（不要使用Markdown代码块）：\n"
                f"{_QUIZ_CARD_START}\n"
                f'{{"question":"题目","options":["A. ...","B. ..."],"answer":"A","explanation":"简短解析","kp_id":"{kp_id}"}}\n'
                f"{_QUIZ_CARD_END}"
            )
        context_block = f"参考资料{citation_hint}：\n{context_text}\n" if context_text else ""
        mastery_block = f"\n学生掌握度状态：{mastery_summary}\n" if mastery_summary else ""
        return (
            f"{context_block}{kg_section}{mastery_block}"
            f"\n{directive}\n"
            f"\n学生当前输入：{question}{quiz_card_hint}"
        )

    return (
        f"参考资料{citation_hint}：\n{context_text}\n{kg_section}"
        f"\n学生问题：{question}\n\n请直接给出结论并简要说明过程，引用资料处用 [1]、[2] 角标标注。"
    )


def _format_history(
    history: list[dict] | None, max_items: int = 6, max_chars: int = 200,
) -> str:
    """Format multi-turn dialogue history for prompt injection.

    Keeps only the latest few turns and truncates each message so long
    previous answers do not blow up the context window.
    """
    if not history:
        return ""
    lines = []
    for m in history[-max_items:]:
        role = "学生" if m.get("role") == "user" else "助教"
        content = str(m.get("content", "")).strip()[:max_chars]
        if content:
            lines.append(f"{role}：{content}")
    if not lines:
        return ""
    return "对话历史（供参考，回答请聚焦当前问题）：\n" + "\n".join(lines)


def _iter_sanitized_stream(stream, max_index: int):
    """Stream chunks while sanitizing inline citations with minimal lookahead."""
    pending = ""
    limit = max(0, int(max_index))
    for chunk in stream:
        delta = chunk.choices[0].delta
        piece = delta.content
        if not piece:
            continue
        pending += piece
        # If there is an unclosed '[' near the tail (potential [1] or [资料1]), hold briefly
        open_idx = pending.rfind("[")
        close_idx = pending.rfind("]")
        if open_idx > close_idx and (len(pending) - open_idx) <= 12:
            head = pending[:open_idx]
            pending = pending[open_idx:]
            if head:
                yield _sanitize_non_math_segment(head, limit)
        else:
            yield _sanitize_non_math_segment(pending, limit)
            pending = ""
    if pending:
        yield _sanitize_non_math_segment(pending, limit)


class Generator:
    """Generate answers using OpenAI LLM with retrieved context."""

    def __init__(self, model: str | None = None):
        config = get_config()
        self._model = model or config["llm_model"]
        self._max_tokens = config["llm_max_tokens"]
        self._client = OpenAI(
            api_key=config["openai_api_key"],
            base_url=config["openai_base_url"],
        )

    def call(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
    ) -> str:
        """Unified LLM call entry point for all modules.

        Replaces direct access to _client.chat.completions.create().
        """
        text, _usage = self.call_with_usage(
            system=system, user=user, temperature=temperature, max_tokens=max_tokens,
        )
        return text

    def call_with_usage(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
    ) -> tuple[str, dict]:
        """Same as `call` but also returns token usage (for cost accounting)."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage = getattr(response, "usage", None)
        return response.choices[0].message.content or "", {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "model": self._model,
        }

    def call_stream(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
    ):  # type: ignore[override]
        """Streaming LLM call — yields content chunks for SSE pipelines."""
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    def _build_messages(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ) -> tuple[str, str]:
        """Assemble (system_prompt, user_prompt) for the requested tutor mode."""
        resolved_mode = normalize_tutor_mode(mode)
        hist = _format_history(history)
        guided_state = (
            infer_guided_state(
                question,
                history=history,
                guided_context=guided_context,
                enrichment=enrichment,
            )
            if resolved_mode == "guided"
            else None
        )

        if not context_chunks:
            if resolved_mode == "guided":
                system_prompt = _GUIDED_NO_CONTEXT_SYSTEM_PROMPT
                user_prompt = _build_user_prompt(
                    question,
                    "",
                    self._format_enrichment(enrichment),
                    mode="guided",
                    source_count=0,
                    guided_state=guided_state,
                )
            else:
                system_prompt = _NO_CONTEXT_SYSTEM_PROMPT
                user_prompt = question
            if hist:
                user_prompt = hist + "\n\n" + user_prompt
            return system_prompt, user_prompt

        context_text = self._format_context(context_chunks)
        system_prompt = (
            _GUIDED_SYSTEM_PROMPT if resolved_mode == "guided" else _DIRECT_SYSTEM_PROMPT
        )
        user_prompt = _build_user_prompt(
            question,
            context_text,
            self._format_enrichment(enrichment),
            mode=resolved_mode,
            source_count=len(context_chunks),
            guided_state=guided_state,
        )
        if hist:
            user_prompt = hist + "\n\n" + user_prompt
        return system_prompt, user_prompt

    def generate(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ) -> str:
        resolved_mode = normalize_tutor_mode(mode)
        if not context_chunks and resolved_mode == "direct":
            return self._generate_no_context(question, history=history)
        system_prompt, user_prompt = self._build_messages(
            question,
            context_chunks,
            enrichment=enrichment,
            history=history,
            mode=resolved_mode,
            guided_context=guided_context,
        )
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=self._max_tokens,
        )
        raw = response.choices[0].message.content or ""
        return sanitize_citations(raw, len(context_chunks))

    def revise(
        self,
        question: str,
        context_chunks: list[dict],
        unsupported_claims: list[dict],
        previous_answer: str,
    ) -> str:
        """Rewrite an answer whose claims failed factual verification.

        Feeds the unsupported claims plus retrieved evidence back to the LLM
        and asks for a corrected answer (self-correction loop, one pass).
        """
        context_text = (
            self._format_context(context_chunks) if context_chunks else "（无可用教材资料）"
        )
        claims_text = "\n".join(
            f"- {c.get('claim', '')}" for c in unsupported_claims if c.get("claim")
        )
        if not claims_text:
            return ""
        citation_rule = (
            f"3. 不要以“根据教材”“根据资料”等来源声明开头，也不要逐份罗列资料内容；"
            f"引用资料处使用与编号一一对应的 [1]～[{len(context_chunks)}] 轻量角标，不要编造不存在的编号\n"
            if context_chunks
            else "3. 不要以“根据教材”“根据资料”等来源声明开头，也不要逐份罗列资料内容，不要编造 [1][2] 角标\n"
        )
        user_prompt = (
            f"学生问题：{question}\n\n"
            f"以下是此前生成的回答，但其中部分论断未通过教材事实校验：\n{previous_answer}\n\n"
            f"未通过校验的论断：\n{claims_text}\n\n"
            f"可参考的教材资料：\n{context_text}\n\n"
            "请重新生成完整回答，要求：\n"
            "1. 先给明确结论，再给简要过程或解释，适合学生阅读\n"
            "2. 删除或修正上述未通过校验的论断，只保留能被资料支持的内容，不要编造\n"
            f"{citation_rule}"
            "4. 若资料不足需拒答或做必要的一般知识补充，仅在文末简短标注一次“（注：教材未覆盖，以上为一般知识补充）”或简短说明教材未提及\n"
            "5. 严禁使用Markdown符号（不要用**加粗**、-列表、`代码`）；数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）"
        )
        revised = self.call(
            system=_REVISE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=0.1,
            max_tokens=self._max_tokens,
        )
        return sanitize_citations(revised, len(context_chunks))

    def generate_self_consistent(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        n: int = 3,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ) -> tuple[str, dict]:
        """Self-consistency voting for objective (choice) questions.

        Samples n answers at moderate temperature, extracts the choice letter
        from each, and returns the first answer of the majority camp.
        Falls back to a single deterministic generation on any failure.
        Guided mode bypasses majority voting to avoid spoiling the answer.
        """
        resolved_mode = normalize_tutor_mode(mode)
        if resolved_mode == "guided" or not context_chunks or n <= 1:
            return self.generate(
                question,
                context_chunks,
                enrichment=enrichment,
                history=history,
                mode=resolved_mode,
                guided_context=guided_context,
            ), {}
        system_prompt, user_prompt = self._build_messages(
            question,
            context_chunks,
            enrichment=enrichment,
            history=history,
            mode=resolved_mode,
        )
        votes: dict[str, list[str]] = {}
        for _ in range(n):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.7,
                    max_tokens=self._max_tokens,
                )
            except Exception:
                continue
            text = sanitize_citations(
                response.choices[0].message.content or "",
                len(context_chunks),
            )
            letter = self._extract_choice(text)
            if letter:
                votes.setdefault(letter, []).append(text)
        if not votes:
            return self.generate(
                question,
                context_chunks,
                enrichment=enrichment,
                history=history,
                mode=resolved_mode,
            ), {}
        winner = max(votes, key=lambda k: len(votes[k]))
        vote_info = {
            "votes": {k: len(v) for k, v in votes.items()},
            "winner": winner,
            "samples": n,
        }
        return votes[winner][0], vote_info

    @staticmethod
    def _extract_choice(text: str) -> str | None:
        """Extract the final choice letter (A-E) from an answer text."""
        m = re.search(r"答案\s*[:：]?\s*([A-E])", text)
        if m:
            return m.group(1)
        m = re.search(r"^\s*(?:选\s*)?([A-E])\b", text)
        return m.group(1) if m else None

    def _generate_no_context(self, question: str, history: list[dict] | None = None) -> str:
        user = question
        hist = _format_history(history)
        if hist:
            user = hist + "\n\n" + question
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _NO_CONTEXT_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=self._max_tokens,
        )
        raw = response.choices[0].message.content or ""
        return sanitize_citations(raw, 0)

    def generate_stream(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ):
        """Stream answer generation token by token — yields content chunks."""
        resolved_mode = normalize_tutor_mode(mode)
        if not context_chunks and resolved_mode == "direct":
            yield from self._generate_no_context_stream(question, history=history)
            return
        system_prompt, user_prompt = self._build_messages(
            question,
            context_chunks,
            enrichment=enrichment,
            history=history,
            mode=resolved_mode,
            guided_context=guided_context,
        )
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=self._max_tokens,
            stream=True,
        )
        yield from _iter_sanitized_stream(stream, len(context_chunks))

    def _generate_no_context_stream(self, question: str, history: list[dict] | None = None):
        """Stream answer when no context chunks are available."""
        user = question
        hist = _format_history(history)
        if hist:
            user = hist + "\n\n" + question
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _NO_CONTEXT_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=self._max_tokens,
            stream=True,
        )
        yield from _iter_sanitized_stream(stream, 0)

    @staticmethod
    def _format_enrichment(enrichment: dict | None) -> str:
        """Format KG enrichment (prerequisites / related / mistakes) for prompts."""
        if not enrichment:
            return ""

        def _names(items: list) -> list[str]:
            names = []
            for item in items:
                name = item.get("name") if isinstance(item, dict) else str(item)
                if name and name not in names:
                    names.append(name)
            return names

        parts: list[str] = []
        prereqs = _names(enrichment.get("prerequisites", []))
        related = _names(enrichment.get("related", []))
        mistakes = _names(enrichment.get("mistakes", []))
        if prereqs:
            parts.append("前置知识：" + "、".join(prereqs))
        if related:
            parts.append("相关概念：" + "、".join(related))
        if mistakes:
            parts.append("常见易错点：" + "、".join(mistakes))
        return "\n".join(parts)

    @staticmethod
    def _format_context(chunks: list[dict]) -> str:
        parts: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("metadata", {}).get("source", "未知")
            score = chunk.get("score", 0)
            parts.append(
                f"[{i}] (来源: {source}, 相关度: {score:.2f})\n{chunk['text']}"
            )
        return "\n\n".join(parts)


class StubGenerator:
    """离线确定性生成桩：压测时隔离 DeepSeek API（网络 RTT / 限流）。

    通过 ``KAG_LLM_STUB=1`` 在 bootstrap 中替换真实 Generator，压测测到的是
    FastAPI + BGE Embedder + ChromaDB + KG-PPR 自身链路，而不是外部 API。
    接口与 ``Generator`` 对齐，保证编排器、阶段检测、自一致性等调用点不改代码。
    """

    STUB_ANSWER = "【压测桩】已完成教材检索与知识图谱增强，本回答由离线桩生成。"
    GUIDED_STUB_ANSWER = "【引导桩】我们先看第一步：你能说说这道题已知哪些条件吗？"

    def __init__(self, model: str | None = None):
        self._model = model or "stub"

    def call(self, system: str, user: str, temperature: float = 0.3, max_tokens: int = 800) -> str:
        return "支持"

    def call_with_usage(
        self, system: str, user: str, temperature: float = 0.3, max_tokens: int = 800,
    ) -> tuple[str, dict]:
        return "支持", {"prompt_tokens": 0, "completion_tokens": 0, "model": self._model}

    def call_stream(self, system: str, user: str):
        yield "支持"

    def generate(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ) -> str:
        resolved_mode = normalize_tutor_mode(mode)
        if resolved_mode == "guided":
            return self.GUIDED_STUB_ANSWER
        return self.STUB_ANSWER

    def revise(
        self,
        question: str,
        context_chunks: list[dict],
        unsupported_claims: list[dict],
        previous_answer: str,
    ) -> str:
        return previous_answer

    def generate_self_consistent(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        n: int = 3,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ) -> tuple[str, dict]:
        resolved_mode = normalize_tutor_mode(mode)
        if resolved_mode == "guided":
            return self.GUIDED_STUB_ANSWER, {}
        return self.STUB_ANSWER, {"votes": {"A": n}, "winner": "A", "samples": n}

    def generate_stream(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
        mode: str = DEFAULT_TUTOR_MODE,
        guided_context: dict | None = None,
    ):
        resolved_mode = normalize_tutor_mode(mode)
        yield self.GUIDED_STUB_ANSWER if resolved_mode == "guided" else self.STUB_ANSWER
