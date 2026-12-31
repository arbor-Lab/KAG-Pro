"""LLM answer generation via DeepSeek (OpenAI-compatible API)."""


import re

from openai import OpenAI

from kag_pro.utils.config import get_config

_SYSTEM_PROMPT = """\
你是一个面向中国K-12学生的AI学习助教。请基于提供的参考资料直接回答学生的问题。

回答规范：
1. 只基于提供的资料内容回答，不要编造资料中没有的信息
2. 先给明确结论，再给推导过程或原理解释，用学生所在年级能理解的语言，清晰简洁
3. 不要以"根据资料""根据教材""资料1提到"等来源声明开头，也不要逐份罗列或转述各份资料内容，直接陈述知识本身
4. 如果资料不足以回答问题，仅在拒答或用一般知识作必要补充时简短标注一次：拒答时简短说明"教材未提及该内容，无法确认"，无据补充时仅在文末标注一次"（注：教材未覆盖，以上为一般知识补充）"，不要大段解释检索资料与问题无关
5. 回答中适当举例子帮助理解；若提供了前置知识或常见易错点信息，自然融入易错点辨析提醒
6. 严禁使用任何Markdown格式符号：不要用**加粗**、不要用-列表、不要用`代码块`
7. 题目解析类回答，每个选项或每个要点单独换行，使用自然的段落分隔；选择题先给答案再逐一解析，解析用"A. xxx → 这是xxx现象"的格式
8. 数学公式一律使用LaTeX格式：行内公式用 $...$ 包裹（如 $x^2$），独立成行的公式用 $$...$$ 包裹（如 $$\\frac{a}{b}$$）；LaTeX不属于Markdown，不受第6条限制\
"""

_NO_CONTEXT_SYSTEM_PROMPT = (
    "你是一位专业的K-12学科教师。当前未检索到直接相关的教材资料，"
    "请基于专业知识直接作答：先给明确结论，再给简要过程或解释。"
    "不要以来源声明或“根据教材/资料”等套话开头，不要逐份罗列资料，也不要编造事实或教材出处；"
    "仅在回答末尾简短标注一次“（注：教材未覆盖，以上为一般知识补充）”，对不确定的内容如实说明。"
    "回答准确、清晰，适合学生认知水平。"
    "严禁使用Markdown符号（不要用**加粗**、-列表、`代码`）。"
    "题目解析类回答，每个要点单独换行，简洁明了。"
    "数学公式一律使用LaTeX格式：行内用 $...$，独立公式用 $$...$$。"
)

_REVISE_SYSTEM_PROMPT = (
    "你是一位严谨的K-12学科教师，负责修订未通过事实校验的回答。"
    "先给明确结论，再给简要过程；只基于提供的资料回答，不要编造；"
    "不要以来源声明或“根据教材/资料”等套话开头，也不要逐份罗列资料内容；"
    "仅在拒答或无据补充时于文末简短标注一次；"
    "严禁使用Markdown符号，数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）。"
)


def _build_user_prompt(question: str, context_text: str, kg_info: str = "") -> str:
    """Build the user prompt, optionally injecting KG enrichment info."""
    kg_section = f"\n相关知识图谱信息：\n{kg_info}\n" if kg_info else ""
    return (
        f"参考资料：\n{context_text}\n{kg_section}"
        f"\n学生问题：{question}\n\n请直接给出结论并简要说明过程。"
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

    def generate(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
    ) -> str:
        if not context_chunks:
            return self._generate_no_context(question, history=history)
        context_text = self._format_context(context_chunks)
        user_prompt = _build_user_prompt(
            question, context_text, self._format_enrichment(enrichment),
        )
        hist = _format_history(history)
        if hist:
            user_prompt = hist + "\n\n" + user_prompt
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=self._max_tokens,
        )
        return response.choices[0].message.content or ""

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
        user_prompt = (
            f"学生问题：{question}\n\n"
            f"以下是此前生成的回答，但其中部分论断未通过教材事实校验：\n{previous_answer}\n\n"
            f"未通过校验的论断：\n{claims_text}\n\n"
            f"可参考的教材资料：\n{context_text}\n\n"
            "请重新生成完整回答，要求：\n"
            "1. 先给明确结论，再给简要过程或解释，适合学生阅读\n"
            "2. 删除或修正上述未通过校验的论断，只保留能被资料支持的内容，不要编造\n"
            "3. 不要以“根据教材”“根据资料”等来源声明开头，也不要逐份罗列资料内容\n"
            "4. 若资料不足需拒答或做必要的一般知识补充，仅在文末简短标注一次“（注：教材未覆盖，以上为一般知识补充）”或简短说明教材未提及\n"
            "5. 严禁使用Markdown符号（不要用**加粗**、-列表、`代码`）；数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）"
        )
        return self.call(
            system=_REVISE_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=0.1,
            max_tokens=self._max_tokens,
        )

    def generate_self_consistent(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        n: int = 3,
        history: list[dict] | None = None,
    ) -> tuple[str, dict]:
        """Self-consistency voting for objective (choice) questions.

        Samples n answers at moderate temperature, extracts the choice letter
        from each, and returns the first answer of the majority camp.
        Falls back to a single deterministic generation on any failure.
        """
        if not context_chunks or n <= 1:
            return self.generate(
                question, context_chunks, enrichment=enrichment, history=history,
            ), {}
        context_text = self._format_context(context_chunks)
        user_prompt = _build_user_prompt(
            question, context_text, self._format_enrichment(enrichment),
        )
        hist = _format_history(history)
        if hist:
            user_prompt = hist + "\n\n" + user_prompt
        votes: dict[str, list[str]] = {}
        for _ in range(n):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.7,
                    max_tokens=self._max_tokens,
                )
            except Exception:
                continue
            text = response.choices[0].message.content or ""
            letter = self._extract_choice(text)
            if letter:
                votes.setdefault(letter, []).append(text)
        if not votes:
            return self.generate(
                question, context_chunks, enrichment=enrichment, history=history,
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
        return response.choices[0].message.content or ""

    def generate_stream(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
    ):
        """Stream answer generation token by token — yields content chunks."""
        if not context_chunks:
            yield from self._generate_no_context_stream(question, history=history)
            return
        context_text = self._format_context(context_chunks)
        user_prompt = _build_user_prompt(
            question, context_text, self._format_enrichment(enrichment),
        )
        hist = _format_history(history)
        if hist:
            user_prompt = hist + "\n\n" + user_prompt
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=self._max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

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
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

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
                f"[资料{i}] (来源: {source}, 相关度: {score:.2f})\n{chunk['text']}"
            )
        return "\n\n".join(parts)


class StubGenerator:
    """离线确定性生成桩：压测时隔离 DeepSeek API（网络 RTT / 限流）。

    通过 ``KAG_LLM_STUB=1`` 在 bootstrap 中替换真实 Generator，压测测到的是
    FastAPI + BGE Embedder + ChromaDB + KG-PPR 自身链路，而不是外部 API。
    接口与 ``Generator`` 对齐，保证编排器、阶段检测、自一致性等调用点不改代码。
    """

    STUB_ANSWER = "【压测桩】已完成教材检索与知识图谱增强，本回答由离线桩生成。"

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
    ) -> str:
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
    ) -> tuple[str, dict]:
        return self.STUB_ANSWER, {"votes": {"A": n}, "winner": "A", "samples": n}

    def generate_stream(
        self,
        question: str,
        context_chunks: list[dict],
        enrichment: dict | None = None,
        history: list[dict] | None = None,
    ):
        yield self.STUB_ANSWER
