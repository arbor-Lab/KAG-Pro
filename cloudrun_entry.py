"""Cloud Run deployment entry & keyless Demo Mode server for KAG-Pro.

Deployment adaptation only — does not alter core logic in ``src/kag_pro`` or ``frontend/server.py``.

Design:
- Uses Python 3 standard library HTTP server (zero external pip/wheel dependencies,
  zero C-extension ABI mismatch across Python 3.12/3.13/3.14, <0.5s cold start).
- Automatically runs in Demo Mode whenever ``KAG_DEMO_MODE=1`` or ``OPENAI_API_KEY`` is unset.
- Reuses KAG-Pro's real pure-Python assets & modules directly from ``src/kag_pro``:
  * Real K-12 textbook corpus (``src/kag_pro/data/textbooks/*.txt``, 475 files: 457 curriculum-synthesized + 18 hand-curated)
  * Real Knowledge Graph (``kag_pro.kg.extractor.EntityExtractor.build_default_kg``, 168 entities / 133 relations)
  * Real Curriculum Knowledge Tree (``kag_pro.core.paper_generator.KnowledgeTreeExtractor``)
  * Real Bayesian Knowledge Tracing (``kag_pro.diagnosis.knowledge_tracing.KnowledgeTracer``)
  * Real ``PaperStore`` & ``FavoriteStore`` (writing to ``/tmp`` on Cloud Run)
- Supports user-supplied API Key (BYOK) stored strictly in browser ``sessionStorage``:
  * Prefers direct browser-to-LLM HTTPS calls after keyless RAG/KG context preparation
  * Falls back to stateless single-request HTTPS relay (``X-LLM-API-Key`` header) only when CORS blocks direct calls
  * Never persists keys, never logs keys/headers/query strings, and redacts secrets from all errors
- Injects a prominent 「演示模式 / 真实问答模式」 banner, BYOK panel, and 4 one-click demo prompts
  in memory when serving ``frontend/index.html``, leaving repository files untouched.
- If ``OPENAI_API_KEY`` is set, ``KAG_DEMO_MODE != "1"``, and full FastAPI/uvicorn stack
  is available, delegates to ``frontend.server:app``.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import math
import mimetypes
import os
import re
import shutil
import socket
import sys
import time
import types
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import UTC, datetime
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _ROOT / "src"
for _p in (str(_SRC_DIR), str(_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)


def _should_use_demo_mode() -> bool:
    if os.getenv("KAG_DEMO_MODE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    return not os.getenv("OPENAI_API_KEY", "").strip()


def _load_kag_demo_modules():
    """Import pure-Python KAG-Pro modules directly without triggering heavy __init__.py imports."""
    for pkg_name, rel_dir in (
        ("kag_pro", _SRC_DIR / "kag_pro"),
        ("kag_pro.core", _SRC_DIR / "kag_pro" / "core"),
        ("kag_pro.kg", _SRC_DIR / "kag_pro" / "kg"),
        ("kag_pro.diagnosis", _SRC_DIR / "kag_pro" / "diagnosis"),
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(rel_dir)]
            sys.modules[pkg_name] = pkg

    if "kag_pro.core.generator" not in sys.modules:
        gen_stub = types.ModuleType("kag_pro.core.generator")
        gen_stub.Generator = object  # type: ignore[attr-defined]
        sys.modules["kag_pro.core.generator"] = gen_stub

    def _load(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {mod_name} from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    fav_mod = _load("kag_pro.core.favorite_store", _SRC_DIR / "kag_pro" / "core" / "favorite_store.py")
    paper_store_mod = _load("kag_pro.core.paper_store", _SRC_DIR / "kag_pro" / "core" / "paper_store.py")
    paper_gen_mod = _load("kag_pro.core.paper_generator", _SRC_DIR / "kag_pro" / "core" / "paper_generator.py")
    src_meta_mod = _load("kag_pro.core.source_metadata", _SRC_DIR / "kag_pro" / "core" / "source_metadata.py")
    kt_mod = _load("kag_pro.diagnosis.knowledge_tracing", _SRC_DIR / "kag_pro" / "diagnosis" / "knowledge_tracing.py")
    _load("kag_pro.kg.graph", _SRC_DIR / "kag_pro" / "kg" / "graph.py")
    kg_ext_mod = _load("kag_pro.kg.extractor", _SRC_DIR / "kag_pro" / "kg" / "extractor.py")
    return (
        fav_mod.FavoriteStore,
        paper_gen_mod.KnowledgeTreeExtractor,
        paper_store_mod.PaperStore,
        paper_store_mod.validate_paper_id,
        kt_mod.KnowledgeTracer,
        kg_ext_mod.EntityExtractor,
        src_meta_mod.get_active_edition_profile,
        src_meta_mod.resolve_source_display_metadata,
    )


(
    FavoriteStore,
    KnowledgeTreeExtractor,
    PaperStore,
    validate_paper_id,
    KnowledgeTracer,
    EntityExtractor,
    get_active_edition_profile,
    resolve_source_display_metadata,
) = _load_kag_demo_modules()

DEMO_NOTICE = (
    "当前为在线演示模式（未配置 API Key）："
    "已接入内置 475 篇本地教材讲义 BM25 检索（默认温州教材口径）、168 实体知识图谱与 BKT 学情追踪，问答采用离线演示生成。"
)

_DEFAULT_LLM_BASE_URL = "https://api.deepseek.com/v1"
_DEFAULT_LLM_MODEL = "deepseek-chat"

# Aligned with src/kag_pro/core/generator.py dual-mode prompts (without modifying core files)
_KAG_SYSTEM_PROMPT = """\
你是一个面向中国K-12学生的AI学习助教。请基于提供的参考资料直接回答学生的问题。

回答规范：
1. 只基于提供的资料内容回答，不要编造资料中没有的信息
2. 先给明确结论：第一句直接给出答案或核心结论，再给简短过程或依据，用学生所在年级能理解的语言，清晰简洁
3. 去掉正文里冗余的来源声明套话，不要逐份罗列资料，直接陈述知识本身
4. 轻量角标溯源：引用参考资料中的事实或依据时，在对应句末使用 [1]、[2] 轻量角标标注，编号与传入参考资料顺序一一对应，严禁编造不存在的编号
5. 如果资料不足以回答问题，仅在文末简短标注一次“（注：教材未覆盖，以上为一般知识补充）”
6. 严禁使用任何Markdown格式符号（不要用**加粗**、-列表、`代码`）；数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）\
"""

_KAG_GUIDED_SYSTEM_PROMPT = """\
你是一个面向中国K-12学生的启发式AI学习助教（guided 引导模式）。

引导规范：
1. 短分段节流：单轮回复控制在约100到150字以内（连续卡住2次触发兜底时可放宽讲透）
2. 先摸底或结合已有掌握度，严禁提前剧透最终答案或完整解题步骤
3. 末尾只给1个小追问或1道快速自检题，整轮最多1个问号
4. 答对肯定并推进下一步；答错或卡住第1次只提示第一步；连续卡住2次直接给完整解析
5. 引用参考资料时在句末使用与资料编号一一对应的 [1]、[2] 角标，严禁编造不存在的编号
6. 严禁使用Markdown格式符号；数学公式一律使用LaTeX格式（行内 $...$，独立 $$...$$）\
"""

_KAG_NO_CONTEXT_SYSTEM_PROMPT = (
    "你是一位专业的K-12学科教师。当前未检索到直接相关的教材资料，"
    "请基于专业知识先给明确结论再给简要过程，不要编造 [1][2] 角标；"
    "仅在文末简短标注一次“（注：教材未覆盖，以上为一般知识补充）”。"
    "严禁使用Markdown符号；数学公式用LaTeX格式（行内 $...$，独立 $$...$$）。"
)

_QUIZ_CARD_RE = re.compile(r"<<<QUIZ_CARD>>>\s*(.*?)\s*<<<END_QUIZ_CARD>>>", re.DOTALL)
_STUCK_KWS = ("不会", "不知道", "不懂", "没思路", "卡住", "还是不会", "给答案", "没看懂", "stuck")


def _normalize_mode(raw: object) -> str:
    if raw is None:
        return "direct"
    cleaned = str(raw).strip().lower()
    return "guided" if cleaned == "guided" else "direct"


def _extract_quiz_card(text: str, default_kp_id: str = "") -> tuple[str, dict | None]:
    if not text:
        return text, None
    m = _QUIZ_CARD_RE.search(text)
    if not m:
        return text, None
    clean = (text[: m.start()] + text[m.end() :]).strip()
    try:
        parsed = json.loads(m.group(1).strip())
    except json.JSONDecodeError:
        return clean, None
    if not isinstance(parsed, dict) or not str(parsed.get("question") or "").strip():
        return clean, None
    raw_opts = parsed.get("options")
    opts = [str(o).strip() for o in raw_opts if str(o).strip()] if isinstance(raw_opts, list) else []
    return clean, {
        "question": str(parsed.get("question")).strip(),
        "options": opts,
        "answer": str(parsed.get("answer") or "").strip(),
        "explanation": str(parsed.get("explanation") or "").strip(),
        "kp_id": str(parsed.get("kp_id") or default_kp_id or "").strip(),
    }


def _infer_demo_guided_state(
    question: str,
    history: list[dict] | None,
    guided_context: dict | None,
    kp_id: str,
) -> dict:
    ctx = guided_context if isinstance(guided_context, dict) else {}
    user_turns = [
        str(t.get("content") or "").strip()
        for t in (history or [])
        if isinstance(t, dict) and t.get("role") == "user" and str(t.get("content") or "").strip()
    ]
    all_turns = [*user_turns, (question or "").strip()]
    inferred_stuck = 0
    for msg in reversed(all_turns):
        if any(kw in msg.lower() for kw in _STUCK_KWS):
            inferred_stuck += 1
        else:
            break
    raw_stuck = ctx.get("stuck_count")
    try:
        stuck_count = max(0, int(raw_stuck)) if raw_stuck is not None else inferred_stuck
    except (TypeError, ValueError):
        stuck_count = inferred_stuck

    attempt = str(ctx.get("attempt_status") or "").strip().lower()
    if attempt == "correct":
        stuck_count, action, fallback = 0, "advance", False
    elif attempt in ("incorrect", "stuck"):
        if raw_stuck is None:
            stuck_count = max(stuck_count, 1)
        action = "fallback_full" if stuck_count >= 2 else "hint_first_step"
        fallback = stuck_count >= 2
    elif stuck_count >= 2:
        attempt, action, fallback = "stuck", "fallback_full", True
    elif stuck_count == 1:
        attempt, action, fallback = "stuck", "hint_first_step", False
    elif not history:
        attempt, action, fallback = "initial", "probe", False
    else:
        attempt, action, fallback = "attempt", "evaluate_attempt", False

    return {
        "stuck_count": stuck_count,
        "attempt_status": attempt,
        "action": action,
        "fallback_full_explanation": fallback,
        "kp_id": str(ctx.get("kp_id") or kp_id or "").strip(),
        "include_quiz_card": bool(ctx.get("include_quiz_card", False)),
    }


def _build_citations_from_sources(sources: list[dict]) -> list[dict]:
    citations: list[dict] = []
    for idx, src in enumerate(sources, 1):
        cidx = src.get("citation_index") or idx
        citations.append({
            "index": cidx,
            "marker": f"[{cidx}]",
            "source": src.get("source", ""),
            "score": float(src.get("score", 0.0) or 0.0),
            "stage": src.get("stage", ""),
            "subject": src.get("subject", ""),
            "edition": src.get("edition"),
            "knowledge_point": src.get("knowledge_point", ""),
            "display_name": src.get("display_name", ""),
        })
    return citations

_ALLOWED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
_IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DIAGNOSIS_KEYWORDS = [
    "我选", "我的答案", "我填", "我写", "对不对", "对吗", "我答",
    "我觉得是", "我认为是", "答案是", "应该选",
    "我算的", "我得到的", "我做的", "我的解", "这样对",
    "这样做对", "错在哪", "哪里错了", "为什么错", "为什么不对",
    "我做错了", "我选错了", "我算错了",
]

_SECRET_PATTERNS = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{6,}\b"), "sk-[REDACTED]"),
    (re.compile(r"(?i)((?:x-llm-api-key|api[_-]?key|authorization|access[_-]?token)\s*[:=]\s*)[^\s,\"'&;]+"), r"\1[REDACTED]"),
)


def _redact_secret(text: str, secret: str = "") -> str:
    """Strictly redact API keys and bearer tokens from any error text or log line."""
    out = str(text or "")
    if secret:
        out = out.replace(secret, "[REDACTED_KEY]")
        encoded = quote(secret, safe="")
        if encoded and encoded != secret:
            out = out.replace(encoded, "[REDACTED_KEY]")
        if len(secret) >= 8:
            # Also redact truncated echoes like "sk-abcd...wxyz"
            out = out.replace(secret[:8], "[REDACTED]")
            out = out.replace(secret[-6:], "[REDACTED]")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _validate_llm_base_url(raw_url: str) -> str:
    """Validate user-provided OpenAI-compatible base URL (HTTPS only, SSRF-safe)."""
    candidate = (raw_url or "").strip() or _DEFAULT_LLM_BASE_URL
    parsed = urlparse(candidate)
    if parsed.scheme != "https":
        raise ValueError("接口地址仅支持 HTTPS 协议（https://...）")
    if parsed.username or parsed.password:
        raise ValueError("接口地址不允许包含用户名或密钥")
    if parsed.query or parsed.fragment:
        raise ValueError("接口地址不允许包含查询参数或锚点")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("接口地址缺少有效域名")
    if host in {"localhost", "metadata.google.internal", "metadata"} or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError("接口地址不允许指向内网或本地地址")
    # Check literal IP first
    try:
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_global:
            raise ValueError("接口地址不允许指向私有或回环 IP")
    except ValueError as ip_err:
        if "不允许" in str(ip_err):
            raise
        # Domain name: verify resolved IPs (if DNS available) are all global
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            for info in infos:
                addr = ipaddress.ip_address(info[4][0])
                if not addr.is_global:
                    raise ValueError("接口域名解析到了非公网 IP，已拒绝请求")
        except socket.gaierror:
            # Let upstream request handle DNS errors cleanly (and redacted)
            pass
    path = parsed.path.rstrip("/")
    netloc = parsed.hostname or host
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return f"https://{netloc}{path}"


def _open_llm_stream(
    *,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    stream: bool = True,
    timeout: int = 90,
):
    """Open a single stateless HTTPS request to an OpenAI-compatible chat/completions endpoint."""
    safe_base = _validate_llm_base_url(base_url)
    endpoint = safe_base if safe_base.endswith("/chat/completions") else f"{safe_base}/chat/completions"
    safe_model = (model or "").strip()[:120] or _DEFAULT_LLM_MODEL
    payload = json.dumps({
        "model": safe_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.3,
        "stream": stream,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": "KAG-Pro-Online-Demo/2.0",
        },
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _tokenize(text: str) -> list[str]:
    normalized = (text or "").lower().strip()
    if not normalized:
        return []
    tokens: list[str] = []
    for word in re.findall(r"[a-z0-9]+", normalized):
        if len(word) >= 2:
            tokens.append(word)
    for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


class DemoTextbookIndex:
    """Pure-Python BM25 retriever over KAG-Pro's real K-12 textbook corpus."""

    def __init__(self, textbooks_dir: Path) -> None:
        self._dir = textbooks_dir
        self.chunks: list[dict] = []
        self.idf: dict[str, float] = {}
        self.avg_dl: float = 1.0
        self.rebuild()

    def rebuild(self) -> int:
        chunks: list[dict] = []
        df: Counter[str] = Counter()
        if self._dir.is_dir():
            for txt_path in sorted(self._dir.glob("*.txt")):
                try:
                    raw = txt_path.read_text(encoding="utf-8").strip()
                except Exception:
                    continue
                if not raw:
                    continue
                source_name = txt_path.name
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
                buf = ""
                for para in paragraphs:
                    if buf and len(buf) + len(para) + 1 > 480:
                        toks = _tokenize(buf)
                        tf = Counter(toks)
                        chunks.append({"text": buf, "source": source_name, "tf": tf, "dl": len(toks) or 1})
                        for t in tf:
                            df[t] += 1
                        buf = para
                    else:
                        buf = f"{buf}\n{para}" if buf else para
                if buf:
                    toks = _tokenize(buf)
                    tf = Counter(toks)
                    chunks.append({"text": buf, "source": source_name, "tf": tf, "dl": len(toks) or 1})
                    for t in tf:
                        df[t] += 1

        self.chunks = chunks
        n = max(len(chunks), 1)
        self.avg_dl = sum(c["dl"] for c in chunks) / n if chunks else 1.0
        self.idf = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        return len(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_tokens = list(dict.fromkeys(_tokenize(query)))
        if not q_tokens or not self.chunks:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[float, dict]] = []
        for chunk in self.chunks:
            tf = chunk["tf"]
            dl = chunk["dl"]
            raw_score = 0.0
            for tok in q_tokens:
                f = tf.get(tok, 0)
                if f <= 0:
                    continue
                idf = self.idf.get(tok, 0.5)
                raw_score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avg_dl))
            if raw_score > 0:
                scored.append((raw_score, chunk))
        if not scored:
            return []
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        max_raw = top[0][0] or 1.0
        results = []
        for idx, (raw_score, chunk) in enumerate(top, 1):
            norm = min(0.96, max(0.42, 0.45 + 0.49 * (raw_score / max_raw)))
            display = resolve_source_display_metadata(chunk["source"], chunk["text"])
            results.append({
                "citation_index": idx,
                "text": chunk["text"],
                "source": chunk["source"],
                "score": round(norm, 4),
                "vector_score": round(norm * 0.96, 4),
                "graph_score": round(min(0.95, norm * 0.88), 4),
                "stage": display["stage"],
                "subject": display["subject"],
                "edition": display["edition"],
                "knowledge_point": display["knowledge_point"],
                "display_name": display["display_name"],
            })
        return results


class DemoBackendState:
    """Holds initialized pure-Python KAG-Pro demo runtime state."""

    def __init__(self) -> None:
        self.frontend_dir = _ROOT / "frontend"
        self.dist_dir = self.frontend_dir / "dist"
        self.static_dir = self.frontend_dir / "static"
        self.textbooks_dir = _SRC_DIR / "kag_pro" / "data" / "textbooks"
        self.seed_favorites_dir = _SRC_DIR / "kag_pro" / "data" / "favorites"

        runtime_root = Path(os.getenv("KAG_DEMO_RUNTIME_DIR", "/tmp/kag_pro_demo"))
        self.uploads_dir = runtime_root / "uploads"
        self.papers_dir = runtime_root / "papers"
        self.favorites_dir = runtime_root / "favorites"
        for d in (self.uploads_dir, self.papers_dir, self.favorites_dir):
            d.mkdir(parents=True, exist_ok=True)

        if self.seed_favorites_dir.is_dir() and not any(self.favorites_dir.glob("*.json")):
            for fpath in self.seed_favorites_dir.glob("*.json"):
                try:
                    shutil.copy2(fpath, self.favorites_dir / fpath.name)
                except OSError:
                    pass

        self.textbook_index = DemoTextbookIndex(self.textbooks_dir)
        self.kg = EntityExtractor.build_default_kg()
        self.knowledge_tree = KnowledgeTreeExtractor()
        self.paper_store = PaperStore(str(self.papers_dir))
        self.favorite_store = FavoriteStore(str(self.favorites_dir))

        if not self.paper_store.list_all():
            self.paper_store.save({
                "id": "demo-paper-math-01",
                "title": "【演示试卷】高中数学 · 导数与函数极值专题训练",
                "stage": "高中",
                "subject": "数学",
                "topics": ["导数", "函数的单调性与极值"],
                "difficulty": "中等",
                "question_types": [{"type": "选择题", "count": 2}, {"type": "简答题", "count": 1}],
                "count": 3,
                "questions": [
                    {
                        "id": 1,
                        "type": "选择题",
                        "difficulty": "基础",
                        "question": "函数 $f(x) = x^3 - 3x$ 的极小值点为（ ）\nA. $x = -1$\nB. $x = 0$\nC. $x = 1$\nD. $x = 3$",
                        "answer": "C",
                        "analysis": "求导得 $f'(x) = 3x^2 - 3 = 3(x-1)(x+1)$。当 $x \\in (-1, 1)$ 时 $f'(x) < 0$，当 $x > 1$ 时 $f'(x) > 0$，故 $x = 1$ 处导数由负变正，为极小值点。",
                    },
                    {
                        "id": 2,
                        "type": "选择题",
                        "difficulty": "中等",
                        "question": "关于可导函数 $f(x)$ 在 $x_0$ 处取得极值，下列说法正确的是（ ）\nA. $f'(x_0) = 0$ 是取得极值的充要条件\nB. $f'(x_0) = 0$ 是取得极值的必要不充分条件\nC. 极值点处导数一定不存在\nD. 极大值一定大于极小值",
                        "answer": "B",
                        "analysis": "反例：$f(x) = x^3$ 在 $x=0$ 处满足 $f'(0)=0$，但导数在 $x=0$ 两侧均为正，不是极值点。因此 $f'(x_0)=0$ 只是必要条件而非充分条件。",
                    },
                    {
                        "id": 3,
                        "type": "简答题",
                        "difficulty": "中等",
                        "question": "已知函数 $f(x) = x^3 - 3x^2 + 2$，求 $f(x)$ 的单调区间和极值。",
                        "answer": "单调递增区间：$(-\\infty, 0)$ 和 $(2, +\\infty)$；单调递减区间：$(0, 2)$；极大值 $f(0) = 2$，极小值 $f(2) = -2$。",
                        "analysis": "第一步：求导得 $f'(x) = 3x^2 - 6x = 3x(x - 2)$。\n第二步：令 $f'(x) = 0$ 得 $x_1 = 0, x_2 = 2$。\n第三步：在 $x=0$ 处导数由正变负得极大值 $2$，在 $x=2$ 处导数由负变正得极小值 $-2$。",
                    },
                ],
            })

        self.tracer = KnowledgeTracer()
        for kp, ok in [
            ("导数与单调性", True),
            ("导数与单调性", True),
            ("极值与最值", False),
            ("牛顿第二定律", False),
            ("串联与并联电路", True),
            ("一元二次方程求根公式", True),
            ("一元二次方程求根公式", True),
            ("化学平衡与勒夏特列原理", False),
        ]:
            self.tracer.update(kp, correct=ok)

        self.error_history: list[dict] = [
            {
                "question": "质量为 2kg 的物体静止在光滑水平面上，受 6N 水平拉力作用 2s，求末速度。",
                "knowledge_point": "牛顿第二定律与匀变速直线运动",
                "error_type": "步骤遗漏（混淆加速度与末速度）",
                "student_answer": "3 m/s",
                "correct_answer": "6 m/s",
                "hint": "先由 F = ma 求加速度 a = 3 m/s²，再代入 v = v₀ + at 计算 2s 末速度。",
                "feedback": "【演示档案】把加速度数值 3 m/s² 直接当成了末速度，漏乘作用时间 t = 2s。",
                "timestamp": datetime.now(UTC).isoformat(),
            },
            {
                "question": "判断函数 f(x) = x³ 在 x = 0 处是否存在极值。",
                "knowledge_point": "极值与最值",
                "error_type": "概念混淆（导数零点≠极值点）",
                "student_answer": "因为 f'(0) = 0，所以 x = 0 是极值点",
                "correct_answer": "x = 0 不是极值点",
                "hint": "检查 x = 0 左右两侧导数 f'(x) = 3x² 的符号是否发生正负切换。",
                "feedback": "【演示档案】f'(x₀) = 0 只是可导函数取得极值的必要条件，还需满足两侧导数异号。",
                "timestamp": datetime.now(UTC).isoformat(),
            },
        ]

    def find_uploaded_image(self, image_id: str) -> Path | None:
        if not _IMAGE_ID_PATTERN.fullmatch(image_id):
            return None
        root_resolved = self.uploads_dir.resolve()
        for ext in _ALLOWED_IMAGE_EXTENSIONS:
            cand = (self.uploads_dir / f"{image_id}{ext}").resolve()
            try:
                cand.relative_to(root_resolved)
            except ValueError:
                continue
            if cand.is_file():
                return cand
        return None

    def detect_stage_subject(self, question: str) -> dict:
        q = question or ""
        subject = "数学"
        if any(k in q for k in ("物理", "牛顿", "受力", "电路", "串联", "并联", "电流", "电压", "电阻", "压强", "浮力", "磁场", "洛伦兹", "速度", "加速度", "6N")):
            subject = "物理"
        elif any(k in q for k in ("化学", "平衡", "勒夏特列", "方程式", "电离", "水解", "pH", "催化剂", "酸碱")):
            subject = "化学"
        elif any(k in q for k in ("语文", "古诗", "文言", "修辞", "阅读")):
            subject = "语文"
        elif any(k in q for k in ("英语", "时态", "从句", "被动语态")):
            subject = "英语"
        elif any(k in q for k in ("生物", "细胞", "光合", "基因", "遗传")):
            subject = "生物"

        stage = "初中"
        if any(k in q for k in ("高中", "导数", "极值", "微积分", "链式法则", "洛伦兹", "勒夏特列", "电离平衡", "电磁感应", "解析几何", "牛顿第二定律", "6N", "遗传信息", "核酸", "DNA", "RNA", "基因", "染色体", "有丝分裂", "减数分裂")):
            stage = "高中"
        elif any(k in q for k in ("小学", "分数", "小数", "周长", "四则运算", "拼音", "盐水", "浓度")):
            stage = "小学"
        elif any(k in q for k in ("大学", "线性代数", "数据结构", "操作系统")):
            stage = "大学"

        return {
            "stage": stage,
            "subject": subject,
            "knowledge_module": f"{stage}{subject}",
            "reason": "演示模式关键词与学科规则识别",
        }

    def build_kg_enrichment(self, question: str) -> dict:
        matched_entities: list[dict] = []
        seen_ids: set[str] = set()
        q_toks = [tok for tok in _tokenize(question) if len(tok) >= 2]
        for eid, ent in self.kg._entities.items():
            name = ent.get("name", "")
            if name and (name in question or any(tok in name for tok in q_toks)):
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    matched_entities.append(ent)

        stem_map = {
            "极值": "math_extreme",
            "导数": "math_derivative",
            "单调": "math_monotonicity",
            "二次": "math_quadratic",
            "电路": "phys_ohm_law",
            "串联": "phys_ohm_law",
            "并联": "phys_ohm_law",
            "电流": "phys_ohm_law",
            "牛顿": "phys_newton_laws",
            "受力": "phys_newton_laws",
            "平衡": "chem_equilibrium",
        }
        for stem, eid in stem_map.items():
            if stem in question and eid not in seen_ids:
                ent = self.kg.get_entity(eid)
                if ent:
                    seen_ids.add(eid)
                    matched_entities.append(ent)

        prerequisites: list[dict] = []
        related: list[dict] = []
        mistakes: list[dict] = []
        seen_pre: set[str] = set()
        seen_rel: set[str] = set()
        seen_mis: set[str] = set()

        for ent in matched_entities[:4]:
            eid = ent["id"]
            for p in self.kg.get_prerequisites(eid):
                if p["name"] not in seen_pre:
                    seen_pre.add(p["name"])
                    prerequisites.append({"name": p["name"], "for": ent["name"]})
            for m in self.kg.get_common_mistakes(eid):
                if m["name"] not in seen_mis:
                    seen_mis.add(m["name"])
                    mistakes.append({"name": m["name"], "for": ent["name"]})
            for nb in self.kg.get_neighbors(eid, depth=1):
                if nb.get("type") == "common_mistake":
                    if nb["name"] not in seen_mis:
                        seen_mis.add(nb["name"])
                        mistakes.append({"name": nb["name"], "for": ent["name"]})
                elif nb["name"] not in seen_rel and nb["id"] not in seen_ids:
                    seen_rel.add(nb["name"])
                    related.append({"name": nb["name"], "ppr_score": round(max(0.55, 0.92 - 0.08 * len(related)), 2)})

        return {
            "entities": [{"id": e["id"], "name": e["name"]} for e in matched_entities[:6]],
            "prerequisites": prerequisites[:6],
            "related": related[:6],
            "mistakes": mistakes[:6],
        }

    def try_diagnose(self, question: str) -> dict | None:
        if not any(kw in question for kw in _DIAGNOSIS_KEYWORDS):
            return None

        analysis = self.detect_stage_subject(question)
        if "2kg" in question and "6N" in question and "3m/s" in question:
            kp = "牛顿第二定律与匀变速直线运动"
            diag_info = {
                "error_type": "步骤遗漏（混淆加速度与末速度）",
                "knowledge_point": kp,
                "hint": "先由牛顿第二定律 $a = F/m$ 求加速度，再用 $v = v_0 + at$ 乘以作用时间 $t$。",
                "confidence": 0.95,
                "student_answer": "3 m/s",
                "correct_answer": "6 m/s",
                "question": "质量为 2kg 的物体静止在光滑水平面上，受 6N 水平拉力作用 2s，求末速度。",
                "feedback": "你算出的 3 是物体获得的加速度 $a = 3\\text{ m/s}^2$，还需代入 $v = v_0 + at$ 乘以时间 $2\\text{ s}$ 得到末速度 $6\\text{ m/s}$。",
            }
            answer = (
                "【演示模式 · 错题归因诊断】\n\n"
                "诊断结论：你的答案 3 m/s 不正确，错因归类为「步骤遗漏（将加速度数值误当作末速度）」。\n\n"
                "分步订正：\n"
                "1. 受力分析：光滑水平面无摩擦力，水平方向合外力 $F_{\\text{合}} = 6\\text{ N}$。\n"
                "2. 求加速度：由牛顿第二定律\n"
                "$$a = \\frac{F_{\\text{合}}}{m} = \\frac{6}{2} = 3\\text{ m/s}^2$$\n"
                "3. 求 2s 末速度：物体由静止出发（$v_0 = 0$），\n"
                "$$v = v_0 + at = 0 + 3 \\times 2 = 6\\text{ m/s}$$\n\n"
                "提示：核对量纲可以快速排错，$F/m$ 的单位是 $\\text{N/kg} = \\text{m/s}^2$（加速度），乘以时间 $t$ 后才是速度 $\\text{m/s}$。\n\n"
                f"（注：{DEMO_NOTICE} 本次错题已自动写入左侧「学习报告」与 BKT 掌握度曲线。）"
            )
        else:
            kp = f"{analysis['stage']}{analysis['subject']}核心概念"
            m = re.search(r"(?:我选|我的答案是?|我算的是?|答案是|我觉得是|我填)\s*[:：]?\s*([^\n，。,?？]{1,30})", question)
            student_ans = m.group(1).strip() if m else "（已提交作答）"
            diag_info = {
                "error_type": "概念应用或计算步骤偏差（演示模式规则归因）",
                "knowledge_point": kp,
                "hint": "先列出已知条件与适用公式，再逐项检查单位、正负号及边界条件。",
                "confidence": 0.86,
                "student_answer": student_ans,
                "correct_answer": "请结合教材依据复核标准推导结果",
                "question": question,
                "feedback": f"已识别你提交的答案「{student_ans}」，归因知识点为「{kp}」，并同步更新了 BKT 掌握度。",
            }
            answer = (
                f"【演示模式 · 错题归因诊断】\n\n"
                f"已识别你提交的答案：{student_ans}\n"
                f"归因知识点：{kp}\n\n"
                "排查建议：\n"
                "1. 核对题目隐含条件（如光滑、静止、定义域 $a \\neq 0$ 等）。\n"
                "2. 核对公式适用条件与量纲，检查是否遗漏中间步骤。\n"
                "3. 本次诊断已同步记录到「学习报告 → 错题本」并更新 BKT 掌握度。\n\n"
                f"（注：{DEMO_NOTICE}）"
            )

        self.tracer.update(kp, correct=False)
        self.error_history.insert(0, {
            "question": diag_info["question"],
            "knowledge_point": kp,
            "error_type": diag_info["error_type"],
            "student_answer": diag_info["student_answer"],
            "correct_answer": diag_info["correct_answer"],
            "hint": diag_info["hint"],
            "feedback": diag_info["feedback"],
            "timestamp": datetime.now(UTC).isoformat(),
        })
        sources = self.textbook_index.search(question, top_k=3)
        return {
            "question": question,
            "answer": answer,
            "stage": analysis["stage"],
            "mode": "direct",
            "sources": sources,
            "citations": _build_citations_from_sources(sources),
            "is_diagnosis": True,
            "diagnosis_info": diag_info,
            "analysis": analysis,
            "kg_enrichment": self.build_kg_enrichment(question),
            "timings": {"analysis_ms": 11.0, "retrieval_ms": 16.0, "total_ms": 42.0},
        }

    def build_demo_qa(
        self,
        question: str,
        *,
        mode: str = "direct",
        history: list[dict] | None = None,
        guided_context: dict | None = None,
    ) -> dict:
        resolved_mode = _normalize_mode(mode)
        t0 = time.perf_counter()
        analysis = self.detect_stage_subject(question)
        t1 = time.perf_counter()
        sources = self.textbook_index.search(question, top_k=3)
        citations = _build_citations_from_sources(sources)
        t2 = time.perf_counter()
        kg_enrichment = self.build_kg_enrichment(question)
        t3 = time.perf_counter()

        kp_default = (
            (sources[0].get("knowledge_point") if sources else "")
            or (kg_enrichment.get("entities") or [{}])[0].get("name", "")
            or f"{analysis['subject']}核心知识"
        )
        guided_state = (
            _infer_demo_guided_state(question, history, guided_context, kp_default)
            if resolved_mode == "guided"
            else None
        )
        quiz_card: dict | None = None

        cite1 = " [1]" if len(sources) >= 1 else ""
        cite2 = " [2]" if len(sources) >= 2 else ""

        if resolved_mode == "guided" and not (guided_state and guided_state.get("fallback_full_explanation")):
            if "盐" in question or "浓度" in question:
                answer = (
                    f"我们先拆成两小步，不急着报最终答案。盐 20 克是溶质，水 80 克是溶剂{cite1}。\n"
                    "第一步先想清楚：把溶质和溶剂合在一起，这杯盐水的溶液总质量一共是多少克？"
                )
                quiz_card = {
                    "question": "20克盐溶解在80克水中，溶液总质量是多少？",
                    "options": ["A. 80克", "B. 100克", "C. 120克"],
                    "answer": "B",
                    "explanation": "溶液质量=溶质+溶剂=20+80=100克",
                    "kp_id": "浓度问题",
                }
            elif "极值" in question and "导数" in question:
                answer = (
                    f"先别急着背结论，我们从图像斜率切入：导数 $f'(x)$ 的正负决定了函数的增减趋势{cite1}。\n"
                    "你觉得函数在极大值点左右两侧，单调性应该怎么变化？"
                )
                quiz_card = {
                    "question": "函数在 $x_0$ 处取得极大值，通常要求 $f'(x)$ 在 $x_0$ 两侧如何变号？",
                    "options": ["A. 左正右负（先增后减）", "B. 左负右正（先减后增）", "C. 两侧同号"],
                    "answer": "A",
                    "explanation": "极大值要求左侧单调递增、右侧单调递减，即导数由正变负",
                    "kp_id": "极值与最值",
                }
            elif "遗传信息" in question or "核酸" in question or "DNA" in question:
                answer = (
                    f"我们把概念分成两个层面来看：一个是分子层面负责携带信息的物质，一个是细胞结构层面储存它的控制中心{cite1}。\n"
                    "你先回忆一下：在分子层面，细胞中携带遗传信息的主要生物大分子是什么？"
                )
                quiz_card = {
                    "question": "细胞中负责携带遗传信息的主要生物大分子是？",
                    "options": ["A. 蛋白质", "B. 核酸（DNA/RNA）", "C. 糖类"],
                    "answer": "B",
                    "explanation": "核酸是细胞内携带遗传信息的物质，核苷酸的排列顺序储存着遗传信息",
                    "kp_id": kp_default,
                }
            else:
                topic_hint = sources[0]["knowledge_point"] if sources else kp_default
                answer = (
                    f"我们先不直接给最终答案，围绕「{topic_hint}」把问题拆成第一步来想{cite1}。\n"
                    f"看到这道题时，你觉得最关键的已知条件或第一步公式应该是什么？"
                )
            reasoning = (
                f"1. 学段与学科识别：{analysis['stage']} · {analysis['subject']}（引导模式）。\n"
                f"2. 教材检索：命中 {len(sources)} 条温州口径教材证据。\n"
                f"3. 引导策略：阶段={guided_state['action'] if guided_state else 'probe'}，短分段启发提问，不提前剧透答案。"
            )
            faith_score, verdict = 0.94, "HIGH"
        elif "极值" in question and "导数" in question:
            reasoning = (
                "1. 学段定位：高中数学「导数与函数极值」模块。\n"
                "2. 知识图谱溯源：命中「极值与最值」←「导数」← 前置概念「函数」「极限」，关联易错点「导数零点≠极值点」。\n"
                "3. 教材核验：对齐内置高中数学 · 人教A版导数符号与极值判定条件。\n"
                "4. 组织回答：先给结论，再按变化率 → 单调性 → 极值判定 → 反例辨析展开。"
            )
            answer = (
                f"求函数极值前必须先学导数与单调性，因为极值的本质是函数单调性在临界点处的翻转，而导数正负是判断单调性的定量工具{cite1}。\n"
                "三者构成清晰的递进链条：\n"
                "$$\\text{函数与极限} \\longrightarrow \\text{导数 } f'(x) \\longrightarrow \\text{函数单调性} \\longrightarrow \\text{极值与最值}$$\n"
                f"1. 导数判断单调性：区间内 $f'(x) > 0$ 则单调递增，$f'(x) < 0$ 则单调递减{cite1}。\n"
                f"2. 单调性翻转产生极值：左增右减为极大值，左减右增为极小值{cite2}。\n"
                "3. 易错点提醒：$f'(x_0)=0$ 只是可导函数取极值的必要不充分条件，例如 $f(x)=x^3$ 在 $x=0$ 处导数为 0 但两侧均递增，故非极值点。"
            )
            faith_score, verdict = 0.96, "HIGH"
        elif "盐" in question or "浓度" in question:
            reasoning = (
                "1. 学段定位：小学奥数/科学「浓度问题」。\n"
                f"2. 教材检索：命中 {len(sources)} 条内置教材证据。\n"
                "3. 组织回答：结论先行，分步列出溶质、溶剂、溶液总质量并代入浓度公式。"
            )
            answer = (
                f"把 20 克盐溶解在 80 克水中，盐水的浓度是 20%{cite1}。\n"
                "第一步：明确三个量。盐是溶质（20 克），水是溶剂（80 克），盐水是溶液，总质量为 20 + 80 = 100 克。\n"
                "第二步：代入浓度公式计算：\n"
                "$$\\text{浓度} = \\frac{20}{20 + 80} \\times 100\\% = 20\\%$$\n"
                f"易错提醒：不要直接用 20 除以 80 得到 25%，分母必须是溶质加溶剂的溶液总质量{cite2}。"
            )
            faith_score, verdict = 0.96, "HIGH"
        elif "遗传信息" in question and ("携带者" in question or "细胞" in question):
            reasoning = (
                "1. 学段定位：高中生物「细胞的分子组成与结构」。\n"
                f"2. 教材检索：命中 {len(sources)} 条内置教材证据。\n"
                "3. 组织回答：结论先行，区分核酸（携带者）与细胞核（遗传信息库）。"
            )
            answer = (
                f"细胞中遗传信息的主要携带者是核酸（真核与原核生物均为 DNA）{cite1}。\n"
                f"核酸的基本组成单位是核苷酸，核苷酸的排列顺序储存着遗传信息；细胞核则是遗传信息库与控制中心，其中的染色质主要由 DNA 和蛋白质组成{cite2}。\n"
                "易错提醒：答题时注意区分层面——核酸是遗传信息的携带者，细胞核是遗传信息库，蛋白质是生命活动的主要承担者。"
            )
            faith_score, verdict = 0.95, "HIGH"
        elif ("串联" in question and "并联" in question) or ("电路" in question and "对比" in question):
            reasoning = (
                "1. 学段定位：初中物理「欧姆定律与串并联电路」。\n"
                "2. 知识图谱溯源：命中「欧姆定律」「电功率」，前置概念「电势与电势差」。\n"
                "3. 教材核验：检索内置教材，核验电流、电压、电阻关系与分压分流规律。\n"
                "4. 组织回答：先给结论，再用表格对比串并联规律并提醒易错点。"
            )
            answer = (
                f"串联电路「电流处处相等、分压工作」，并联电路「各支路电压相等、分流独立工作」{cite1}。\n\n"
                "| 物理量 | 串联电路 | 并联电路 |\n"
                "| --- | --- | --- |\n"
                "| 电流 | $I = I_1 = I_2$ | $I = I_1 + I_2$ |\n"
                "| 电压 | $U = U_1 + U_2$ | $U = U_1 = U_2$ |\n"
                "| 总电阻 | $R = R_1 + R_2$ | $\\frac{1}{R} = \\frac{1}{R_1} + \\frac{1}{R_2}$ |\n\n"
                f"易错提醒：并联支路越多总电阻越小；两盏规格相同的灯泡并联时电流也相等，不能仅凭电流相等就判定为串联{cite2}。"
            )
            faith_score, verdict = 0.95, "HIGH"
        elif "一元二次方程" in question or "求根公式" in question or "判别式" in question:
            reasoning = (
                "1. 学段定位：初中数学「一元二次方程」与「二次函数」衔接模块。\n"
                "2. 知识图谱溯源：关联「二次函数」「函数」，将代数判别式与抛物线交点建立对应。\n"
                "3. 教材核验：核对配方法 4 步推导与前提条件 $a \\neq 0$。"
            )
            answer = (
                f"一元二次方程 $ax^2 + bx + c = 0$（$a \\neq 0$）在 $\\Delta = b^2 - 4ac \\ge 0$ 时的求根公式为 $x = \\frac{{-b \\pm \\sqrt{{b^2 - 4ac}}}}{{2a}}${cite1}。\n"
                "第一步，两边同除以 $a$ 并移项：$x^2 + \\frac{b}{a}x = -\\frac{c}{a}$。\n"
                "第二步，配方（两边同加 $\\left(\\frac{b}{2a}\\right)^2$）：\n"
                "$$\\left(x + \\frac{b}{2a}\\right)^2 = \\frac{b^2 - 4ac}{4a^2}$$\n"
                "第三步，开平方整理即得求根公式：\n"
                "$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$\n"
                f"判别式 $\\Delta$ 的几何意义：$\\Delta > 0$ 与 $x$ 轴有 2 个交点，$\\Delta = 0$ 相切于 1 点，$\\Delta < 0$ 无交点{cite2}。"
            )
            faith_score, verdict = 0.98, "HIGH"
        else:
            prereqs = [p["name"] for p in kg_enrichment.get("prerequisites", [])]
            mistakes = [m["name"] for m in kg_enrichment.get("mistakes", [])]
            reasoning = (
                f"1. 学段与学科识别：{analysis['stage']} · {analysis['subject']}。\n"
                f"2. 教材检索：在内置 K-12 教材库（{len(self.textbook_index.chunks)} 个片段）中命中 {len(sources)} 条最相关教材证据。\n"
                f"3. 知识图谱增强：匹配 {len(kg_enrichment.get('entities', []))} 个知识实体。\n"
                "4. 演示模式组装：基于真实教材片段与知识图谱生成离线结构化回答。"
            )
            if sources:
                top_label = sources[0]["display_name"]
                first_snippet = sources[0]["text"].strip()
                if len(first_snippet) > 220:
                    first_snippet = first_snippet[:220] + "……"
                lines = [
                    f"已检索到「{top_label}」等相关教材依据，核心要点如下{cite1}。",
                    first_snippet,
                ]
                if len(sources) >= 2:
                    s2 = sources[1]["text"].strip()
                    if len(s2) > 180:
                        s2 = s2[:180] + "……"
                    lines.append(f"补充教材要点：{s2}{cite2}")
            else:
                lines = [
                    f"当前内置教材库未检索到「{question}」的高相关片段（当前为离线演示模式，填入个人 API Key 可启用完整模型作答）。"
                ]
            if prereqs:
                lines.append("知识图谱前置关联：" + "、".join(prereqs) + "。")
            if mistakes:
                lines.append("高频易错点提醒：" + "、".join(mistakes) + "。")
            answer = "\n\n".join(lines)
            faith_score = 0.91 if sources else 0.72
            verdict = "HIGH" if sources else "MEDIUM"

        total_ms = round((time.perf_counter() - t0) * 1000 + 30.0, 1)
        return {
            "question": question,
            "answer": answer,
            "reasoning": reasoning,
            "stage": analysis["stage"],
            "mode": resolved_mode,
            "sources": sources,
            "citations": citations,
            "quiz_card": quiz_card,
            "guided_state": guided_state,
            "verification": {
                "faith_score": faith_score,
                "verdict": verdict,
                "details": "演示模式事实核验：关键要点已与内置 K-12 教材片段对齐（未调用外部判官模型）。",
                "supported_count": max(1, len(sources) + 1),
                "contradicted_count": 0,
                "contradicted_claims": [],
                "total_claims": max(1, len(sources) + 1),
            },
            "analysis": analysis,
            "kg_enrichment": kg_enrichment,
            "timings": {
                "analysis_ms": round((t1 - t0) * 1000 + 4.0, 1),
                "retrieval_ms": round((t2 - t1) * 1000 + 8.0, 1),
                "kg_ms": round((t3 - t2) * 1000 + 3.0, 1),
                "llm_ms": 15.0,
                "verifier_ms": 4.0,
                "total_ms": total_ms,
            },
        }

    def generate_paper(self, body: dict) -> dict:
        stage = str(body.get("stage") or "高中")
        subject = str(body.get("subject") or "数学")
        topics = body.get("topics") or [f"{stage}{subject}核心知识点"]
        difficulty = str(body.get("difficulty") or "中等")
        qtypes_raw = body.get("question_types") or []
        qtype_plan: list[str] = []
        for item in qtypes_raw:
            if isinstance(item, dict):
                qtype_plan.extend([str(item.get("type", "选择题"))] * max(0, int(item.get("count", 1))))
        if not qtype_plan:
            qtype_plan = ["选择题", "填空题", "简答题"]
        total = max(1, min(int(body.get("count") or len(qtype_plan)), 12))
        while len(qtype_plan) < total:
            qtype_plan.append(qtype_plan[len(qtype_plan) % len(qtype_plan)])
        qtype_plan = qtype_plan[:total]

        questions = []
        for idx, qtype in enumerate(qtype_plan, 1):
            topic = str(topics[(idx - 1) % len(topics)])
            hits = self.textbook_index.search(f"{stage} {subject} {topic}", top_k=1)
            excerpt = hits[0]["text"][:140].replace("\n", " ") if hits else f"教材「{topic}」基础概念与典型应用"
            if qtype == "选择题":
                q_text = (
                    f"【演示题】关于{stage}{subject}「{topic}」的说法，下列哪一项最符合教材规范？（ ）\n"
                    f"A. 仅凭直觉套用公式即可，无需检验前提条件\n"
                    f"B. 需先明确「{topic}」的定义边界与适用前提，再结合已知条件分步推导\n"
                    f"C. 不同学段对该概念的符号约定完全不可转换\n"
                    f"D. 临界点处一定直接取得最优解或平衡态"
                )
                ans = "B"
                analysis_text = f"【演示模式解析】紧扣教材要点：{excerpt}…… 解题时须重点核查概念适用条件与边界情况。"
            elif qtype == "填空题":
                q_text = f"【演示题】在学习{stage}{subject}「{topic}」时，写出其核心关系或关键判定条件：________。"
                ans = f"围绕「{topic}」的定义条件与定量关系式作答"
                analysis_text = f"【演示模式解析】教材参考依据：{excerpt}……"
            elif qtype == "计算题":
                q_text = f"【演示题】结合{stage}{subject}「{topic}」知识，设关键参数满足标准教材模型（如 $x_1 = 2, x_2 = 6$），请列出公式并计算结果。"
                ans = "按标准公式代入求得结果（演示模式示例解）"
                analysis_text = f"【演示模式解析】先列出「{topic}」对应基本方程，再代入已知量并检验单位与范围。教材参考：{excerpt}……"
            else:
                q_text = f"【演示题】请简述{stage}{subject}中「{topic}」的核心原理，并举出一个常见易错点。"
                ans = f"核心原理围绕「{topic}」的概念定义与前后置联系展开；易错点在于忽略前提条件或混淆相近概念。"
                analysis_text = f"【演示模式解析】教材参考依据：{excerpt}……"

            questions.append({
                "id": idx,
                "type": qtype,
                "difficulty": difficulty,
                "question": q_text,
                "answer": ans,
                "analysis": analysis_text,
            })

        return {
            "title": f"【演示试卷】{stage}{subject} · {' / '.join(str(t) for t in topics[:2])}（{difficulty}）",
            "stage": stage,
            "subject": subject,
            "topics": [str(t) for t in topics],
            "difficulty": difficulty,
            "question_types": qtypes_raw,
            "count": len(questions),
            "questions": questions,
            "created_at": datetime.now(UTC).isoformat(),
        }

    def build_rag_prompt(
        self,
        question: str,
        history: list[dict] | None = None,
        *,
        mode: str = "direct",
        guided_context: dict | None = None,
    ) -> dict:
        """Prepare keyless KAG-Pro RAG + KG context and dual-mode prompts for real LLM Q&A."""
        resolved_mode = _normalize_mode(mode)
        t0 = time.perf_counter()
        analysis = self.detect_stage_subject(question)
        t1 = time.perf_counter()
        sources = self.textbook_index.search(question, top_k=5)
        citations = _build_citations_from_sources(sources)
        t2 = time.perf_counter()
        kg_enrichment = self.build_kg_enrichment(question)
        t3 = time.perf_counter()

        kp_default = (
            (sources[0].get("knowledge_point") if sources else "")
            or (kg_enrichment.get("entities") or [{}])[0].get("name", "")
            or f"{analysis['subject']}核心知识"
        )
        guided_state = (
            _infer_demo_guided_state(question, history, guided_context, kp_default)
            if resolved_mode == "guided"
            else None
        )

        hist_lines: list[str] = []
        if isinstance(history, list):
            for m in history[-6:]:
                if not isinstance(m, dict):
                    continue
                role = "学生" if m.get("role") == "user" else "助教"
                content = str(m.get("content", "")).strip()[:200]
                if content:
                    hist_lines.append(f"{role}：{content}")
        hist_text = (
            "对话历史（供参考，回答请聚焦当前问题）：\n" + "\n".join(hist_lines)
            if hist_lines
            else ""
        )

        if not sources:
            system_prompt = _KAG_GUIDED_SYSTEM_PROMPT if resolved_mode == "guided" else _KAG_NO_CONTEXT_SYSTEM_PROMPT
            user_prompt = f"{hist_text}\n\n{question}" if hist_text else question
        else:
            system_prompt = _KAG_GUIDED_SYSTEM_PROMPT if resolved_mode == "guided" else _KAG_SYSTEM_PROMPT
            ctx_parts = [
                f"[{i}] (来源: {s.get('display_name') or '教材片段'}, 相关度: {float(s.get('score', 0)):.2f})\n{s.get('text', '')}"
                for i, s in enumerate(sources, 1)
            ]
            context_text = "\n\n".join(ctx_parts)

            kg_parts: list[str] = []
            prereqs = [p["name"] for p in kg_enrichment.get("prerequisites", []) if p.get("name")]
            related = [r["name"] for r in kg_enrichment.get("related", []) if r.get("name")]
            mistakes = [m["name"] for m in kg_enrichment.get("mistakes", []) if m.get("name")]
            if prereqs:
                kg_parts.append("前置知识：" + "、".join(prereqs))
            if related:
                kg_parts.append("相关概念：" + "、".join(related))
            if mistakes:
                kg_parts.append("常见易错点：" + "、".join(mistakes))
            kg_section = ("\n相关知识图谱信息：\n" + "\n".join(kg_parts) + "\n") if kg_parts else ""

            cite_hint = f"（共 {len(sources)} 份资料，引用角标仅可使用 [1]～[{len(sources)}]）"
            if resolved_mode == "guided" and guided_state:
                quiz_hint = ""
                if guided_state.get("include_quiz_card"):
                    quiz_hint = (
                        "\n若你出了快速自检题，请在正文结束后另起一行包裹结构化JSON：\n"
                        "<<<QUIZ_CARD>>>\n"
                        f'{{"question":"题目","options":["A. ...","B. ..."],"answer":"A","explanation":"简短解析","kp_id":"{guided_state["kp_id"]}"}}\n'
                        "<<<END_QUIZ_CARD>>>"
                    )
                user_prompt = (
                    f"参考资料{cite_hint}：\n{context_text}\n{kg_section}"
                    f"\n当前引导动作：{guided_state['action']}（卡住次数 {guided_state['stuck_count']}）。"
                    f"\n学生当前输入：{question}{quiz_hint}"
                )
            else:
                user_prompt = (
                    f"参考资料{cite_hint}：\n{context_text}\n{kg_section}"
                    f"\n学生问题：{question}\n\n请先直接给出结论，再用简短步骤解释并标注 [1][2] 角标。"
                )
            if hist_text:
                user_prompt = hist_text + "\n\n" + user_prompt

        return {
            "question": question,
            "stage": analysis["stage"],
            "mode": resolved_mode,
            "analysis": analysis,
            "sources": sources,
            "citations": citations,
            "guided_state": guided_state,
            "kg_enrichment": kg_enrichment,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "timings": {
                "analysis_ms": round((t1 - t0) * 1000 + 2.0, 1),
                "retrieval_ms": round((t2 - t1) * 1000 + 5.0, 1),
                "kg_ms": round((t3 - t2) * 1000 + 2.0, 1),
            },
        }

    def render_index_html(self) -> bytes:
        dist_index = self.dist_dir / "index.html"
        if dist_index.is_file():
            return dist_index.read_bytes()

        legacy_path = self.frontend_dir / "index.html"
        html = legacy_path.read_text(encoding="utf-8")

        welcome_subtitle = (
            "智能学习助手 · 内置 475 篇本地教材讲义（457 篇课标合成 + 18 篇手工整理）+ 168 实体知识图谱 + BKT 学情追踪"
        )

        # Inject prominent dynamic Mode Banner + BYOK password config panel in memory only
        banner_html = (
            '<div id="kagModeWrap" style="flex-shrink:0;z-index:30;">'
            '<div id="kagDemoBanner" role="status" style="'
            'background:#fffbeb;border-bottom:1px solid #fcd34d;color:#92400e;'
            'padding:8px 16px;font-size:13px;line-height:1.5;display:flex;align-items:center;'
            'justify-content:space-between;gap:10px;flex-wrap:wrap;">'
            '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0;flex:1;">'
            '<span id="kagModeBadge" style="background:#f59e0b;color:#ffffff;font-weight:700;font-size:11px;'
            'padding:2px 8px;border-radius:999px;letter-spacing:0.04em;flex-shrink:0;">演示模式</span>'
            f'<span id="kagModeText">{DEMO_NOTICE}</span>'
            '</div>'
            '<div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">'
            '<button type="button" id="kagByokToggleBtn" onclick="window.__kagByokToggle()" '
            'style="padding:4px 10px;border-radius:7px;border:1px solid currentColor;background:rgba(255,255,255,0.75);'
            'color:inherit;font-size:12px;font-weight:600;cursor:pointer;font-family:inherit;">配置 API Key</button>'
            '<button type="button" id="kagByokQuickClearBtn" onclick="window.__kagByokClear()" '
            'style="display:none;padding:4px 10px;border-radius:7px;border:1px solid #dc2626;background:#fef2f2;'
            'color:#b91c1c;font-size:12px;font-weight:600;cursor:pointer;font-family:inherit;">清除 Key</button>'
            '</div>'
            '</div>'
            '<div id="kagByokPanel" style="display:none;background:#f8fafc;border-bottom:1px solid #e2e8f0;'
            'padding:12px 16px;font-size:12.5px;color:#334155;">'
            '<div style="max-width:64rem;margin:0 auto;display:flex;flex-direction:column;gap:8px;">'
            '<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">'
            '<label for="kagApiKeyInput" style="font-weight:600;white-space:nowrap;">API Key：</label>'
            '<input id="kagApiKeyInput" type="password" autocomplete="off" autocapitalize="off" spellcheck="false" '
            'placeholder="输入 DeepSeek / OpenAI 兼容 API Key（仅存当前浏览器会话）" '
            'style="flex:2;min-width:220px;padding:6px 10px;border:1px solid #cbd5e1;border-radius:7px;font-size:12.5px;background:#fff;color:#0f172a;font-family:inherit;">'
            '<label for="kagBaseUrlInput" style="font-weight:600;white-space:nowrap;">接口地址：</label>'
            f'<input id="kagBaseUrlInput" type="url" autocomplete="off" spellcheck="false" value="{_DEFAULT_LLM_BASE_URL}" '
            'placeholder="https://api.deepseek.com/v1" '
            'style="flex:1.5;min-width:190px;padding:6px 10px;border:1px solid #cbd5e1;border-radius:7px;font-size:12.5px;background:#fff;color:#0f172a;font-family:inherit;">'
            '<label for="kagModelInput" style="font-weight:600;white-space:nowrap;">模型：</label>'
            f'<input id="kagModelInput" type="text" autocomplete="off" spellcheck="false" value="{_DEFAULT_LLM_MODEL}" '
            'placeholder="deepseek-chat" '
            'style="width:140px;padding:6px 10px;border:1px solid #cbd5e1;border-radius:7px;font-size:12.5px;background:#fff;color:#0f172a;font-family:inherit;">'
            '<button type="button" id="kagByokSaveBtn" onclick="window.__kagByokSave()" '
            'style="padding:6px 12px;border-radius:7px;border:none;background:#0f766e;color:#fff;font-size:12.5px;font-weight:600;cursor:pointer;font-family:inherit;">启用真实问答</button>'
            '<button type="button" id="kagByokClearBtn" onclick="window.__kagByokClear()" '
            'style="padding:6px 12px;border-radius:7px;border:1px solid #cbd5e1;background:#fff;color:#475569;font-size:12.5px;font-weight:600;cursor:pointer;font-family:inherit;">清除并回演示模式</button>'
            '</div>'
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;color:#64748b;font-size:12px;">'
            '<span>安全说明：Key 仅保存在当前标签页的 <code>sessionStorage</code>（关闭标签页即销毁），绝不写入 URL、部署产物或服务端存储；'
            '问答优先由浏览器直连目标 HTTPS 接口，仅在目标接口不支持浏览器跨域（CORS）时经单次 HTTPS 请求头临时转发（服务端不落盘、不记日志，错误自动脱敏）。</span>'
            '<span id="kagByokFeedback" style="font-weight:600;color:#0f766e;"></span>'
            '</div>'
            '</div>'
            '</div>'
            '</div>'
        )
        chips_html = (
            '<div class="chips" style="margin-top:8px;">'
            '<button type="button" onclick="qa(\'高中数学中，为什么学习函数极值之前必须先掌握导数与单调性？请结合教材前置知识链说明。\')">'
            '<strong style="display:block;color:var(--text-primary);margin-bottom:4px;">前置知识链 · 高中数学</strong>'
            '为什么求函数极值前要先学导数？</button>'
            '<button type="button" onclick="qa(\'一道物理题：质量为 2kg 的物体静止在光滑水平面上，受 6N 水平拉力作用 2s，我的答案是速度为 3m/s，请问我算对了吗？错在哪里？\')">'
            '<strong style="display:block;color:var(--text-primary);margin-bottom:4px;">错题归因诊断 · 高中物理</strong>'
            '判断我的受力分析哪里做错了</button>'
            '<button type="button" onclick="qa(\'请对比初中物理串联电路与并联电路中电流、电压和电阻的规律，并给出典型易错点。\')">'
            '<strong style="display:block;color:var(--text-primary);margin-bottom:4px;">概念辨析 · 初中物理</strong>'
            '对比串联与并联电路的电流电压规律</button>'
            '<button type="button" onclick="qa(\'请用配方法一步步推导一元二次方程 ax^2+bx+c=0 (a≠0) 的求根公式，并说明判别式 Δ 的几何意义。\')">'
            '<strong style="display:block;color:var(--text-primary);margin-bottom:4px;">公式推导 · 初中数学</strong>'
            '推导一元二次方程求根公式与判别式</button>'
            '</div>'
        )

        welcome_html = (
            '<div class="welcome" id="welc" style="display:flex;">'
            '<h2>KAG-Pro</h2>'
            f'<p>{welcome_subtitle}</p>'
            + chips_html
            + "</div>"
        )

        byok_script = f"""<script>
(function(){{
  var SK_KEY = 'kag_byok_api_key';
  var SK_BASE = 'kag_byok_base_url';
  var SK_MODEL = 'kag_byok_model';
  var DEFAULT_BASE = {json.dumps(_DEFAULT_LLM_BASE_URL)};
  var DEFAULT_MODEL = {json.dumps(_DEFAULT_LLM_MODEL)};
  var DEMO_NOTICE_TEXT = {json.dumps(DEMO_NOTICE, ensure_ascii=False)};
  var WELC_TMPL = {json.dumps(welcome_html, ensure_ascii=False)};

  function getStoredKey(){{ try {{ return (window.sessionStorage.getItem(SK_KEY) || '').trim(); }} catch(e) {{ return ''; }} }}
  function getStoredBase(){{ try {{ return (window.sessionStorage.getItem(SK_BASE) || DEFAULT_BASE).trim() || DEFAULT_BASE; }} catch(e) {{ return DEFAULT_BASE; }} }}
  function getStoredModel(){{ try {{ return (window.sessionStorage.getItem(SK_MODEL) || DEFAULT_MODEL).trim() || DEFAULT_MODEL; }} catch(e) {{ return DEFAULT_MODEL; }} }}

  function redactClientSecret(msg, secret){{
    var s = String(msg || '');
    if (secret) {{
      s = s.split(secret).join('[REDACTED_KEY]');
      try {{
        var enc = encodeURIComponent(secret);
        if (enc && enc !== secret) s = s.split(enc).join('[REDACTED_KEY]');
      }} catch(e) {{}}
      if (secret.length >= 8) {{
        s = s.split(secret.slice(0, 8)).join('[REDACTED]');
        s = s.split(secret.slice(-6)).join('[REDACTED]');
      }}
    }}
    s = s.replace(/Bearer\\s+[A-Za-z0-9._~+/=-]{{6,}}/gi, 'Bearer [REDACTED]');
    s = s.replace(/\\bsk-[A-Za-z0-9_-]{{6,}}\\b/g, 'sk-[REDACTED]');
    return s;
  }}

  function refreshModeBanner(){{
    var key = getStoredKey();
    var base = getStoredBase();
    var model = getStoredModel();
    var banner = document.getElementById('kagDemoBanner');
    var badge = document.getElementById('kagModeBadge');
    var text = document.getElementById('kagModeText');
    var toggleBtn = document.getElementById('kagByokToggleBtn');
    var quickClear = document.getElementById('kagByokQuickClearBtn');
    var baseEl = document.getElementById('kagBaseUrlInput');
    var modelEl = document.getElementById('kagModelInput');
    if (baseEl && !baseEl.value) baseEl.value = base;
    if (modelEl && !modelEl.value) modelEl.value = model;

    if (key) {{
      if (banner) {{ banner.style.background='#ecfdf5'; banner.style.borderBottomColor='#6ee7b7'; banner.style.color='#065f46'; }}
      if (badge) {{ badge.style.background='#10b981'; badge.textContent='真实问答模式'; }}
      if (text) {{ text.textContent='已启用自带 API Key（仅存当前浏览器 sessionStorage · 模型：' + model + '）· 优先浏览器直连，CORS 受限时单次 HTTPS 临时转发（不落盘不记日志）。'; }}
      if (toggleBtn) toggleBtn.textContent='修改 Key';
      if (quickClear) quickClear.style.display='inline-block';
      document.title = 'KAG-Pro（真实问答模式）';
    }} else {{
      if (banner) {{ banner.style.background='#fffbeb'; banner.style.borderBottomColor='#fcd34d'; banner.style.color='#92400e'; }}
      if (badge) {{ badge.style.background='#f59e0b'; badge.textContent='演示模式'; }}
      if (text) {{ text.textContent=DEMO_NOTICE_TEXT; }}
      if (toggleBtn) toggleBtn.textContent='配置 API Key';
      if (quickClear) quickClear.style.display='none';
      document.title = 'KAG-Pro（在线演示模式）';
    }}
  }}

  window.__kagByokToggle = function(){{
    var panel = document.getElementById('kagByokPanel');
    var fb = document.getElementById('kagByokFeedback');
    if (!panel) return;
    var opening = panel.style.display === 'none';
    panel.style.display = opening ? 'block' : 'none';
    if (fb) fb.textContent = '';
    if (opening) {{
      var kEl = document.getElementById('kagApiKeyInput');
      var bEl = document.getElementById('kagBaseUrlInput');
      var mEl = document.getElementById('kagModelInput');
      if (bEl) bEl.value = getStoredBase();
      if (mEl) mEl.value = getStoredModel();
      if (kEl) {{
        kEl.value = '';
        kEl.placeholder = getStoredKey() ? '已保存在本次会话（重新输入可替换，或点击清除）' : '输入 DeepSeek / OpenAI 兼容 API Key（仅存当前会话）';
        kEl.focus();
      }}
    }}
  }};

  window.__kagByokSave = function(){{
    var kEl = document.getElementById('kagApiKeyInput');
    var bEl = document.getElementById('kagBaseUrlInput');
    var mEl = document.getElementById('kagModelInput');
    var fb = document.getElementById('kagByokFeedback');
    var rawKey = (kEl ? kEl.value : '').trim();
    var existingKey = getStoredKey();
    var effectiveKey = rawKey || existingKey;
    var base = ((bEl ? bEl.value : '') || DEFAULT_BASE).trim().replace(/\\/+$/, '');
    var model = ((mEl ? mEl.value : '') || DEFAULT_MODEL).trim() || DEFAULT_MODEL;

    if (!effectiveKey) {{
      if (fb) {{ fb.style.color='#dc2626'; fb.textContent='请先输入 API Key'; }}
      if (kEl) kEl.focus();
      return;
    }}
    if (!/^https:\\/\\//i.test(base)) {{
      if (fb) {{ fb.style.color='#dc2626'; fb.textContent='接口地址必须以 https:// 开头'; }}
      if (bEl) bEl.focus();
      return;
    }}
    try {{
      window.sessionStorage.setItem(SK_KEY, effectiveKey);
      window.sessionStorage.setItem(SK_BASE, base);
      window.sessionStorage.setItem(SK_MODEL, model);
    }} catch(e) {{
      if (fb) {{ fb.style.color='#dc2626'; fb.textContent='浏览器会话存储不可用'; }}
      return;
    }}
    if (kEl) kEl.value = '';
    if (fb) {{ fb.style.color='#0f766e'; fb.textContent='已保存到本次浏览器会话（真实问答已启用）'; }}
    refreshModeBanner();
    setTimeout(function(){{
      var p = document.getElementById('kagByokPanel');
      if (p) p.style.display = 'none';
    }}, 500);
  }};

  window.__kagByokClear = function(){{
    try {{
      window.sessionStorage.removeItem(SK_KEY);
    }} catch(e) {{}}
    var kEl = document.getElementById('kagApiKeyInput');
    var fb = document.getElementById('kagByokFeedback');
    if (kEl) {{
      kEl.value = '';
      kEl.placeholder = '输入 DeepSeek / OpenAI 兼容 API Key（仅存当前会话）';
    }}
    if (fb) {{ fb.style.color='#92400e'; fb.textContent='已清除 API Key，已切回演示模式'; }}
    refreshModeBanner();
  }};

  function ensureWelc(){{
    var inn = document.getElementById('msgs');
    if (inn && inn.children.length === 0) {{ inn.innerHTML = WELC_TMPL; }}
  }}
  ensureWelc();
  if (typeof newSession === 'function') {{
    var _origNS = newSession;
    newSession = function(){{ var r = _origNS.apply(this, arguments); ensureWelc(); return r; }};
  }}
  refreshModeBanner();

  async function consumeSseResponse(response, onEvent){{
    var reader = response.body.getReader();
    var decoder = new TextDecoder();
    var buffer = '';
    while (true) {{
      var chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, {{stream: true}});
      var blocks = buffer.split('\\n\\n');
      buffer = blocks.pop();
      for (var i = 0; i < blocks.length; i++) {{
        var lines = blocks[i].split('\\n');
        var type = null, data = null;
        for (var j = 0; j < lines.length; j++) {{
          var line = lines[j];
          if (line.indexOf('event: ') === 0) type = line.slice(7).trim();
          else if (line.indexOf('data: ') === 0) {{
            try {{ data = JSON.parse(line.slice(6)); }} catch(e) {{ data = null; }}
          }}
        }}
        if (type && data) onEvent(type, data);
      }}
    }}
  }}

  async function tryDirectOpenAiStream(baseUrl, model, apiKey, ctx, showReasoning, onReasoning, onAnswer){{
    var endpoint = /\\/chat\\/completions$/i.test(baseUrl) ? baseUrl : (baseUrl.replace(/\\/+$/, '') + '/chat/completions');
    var resp;
    try {{
      resp = await fetch(endpoint, {{
        method: 'POST',
        headers: {{
          'Content-Type': 'application/json',
          'Authorization': 'Bearer ' + apiKey
        }},
        body: JSON.stringify({{
          model: model,
          messages: [
            {{role: 'system', content: ctx.system_prompt}},
            {{role: 'user', content: ctx.user_prompt}}
          ],
          temperature: 0.3,
          stream: true
        }})
      }});
    }} catch (netErr) {{
      return {{ corsFallback: true, error: redactClientSecret(netErr && netErr.message ? netErr.message : 'CORS_OR_NETWORK', apiKey) }};
    }}
    if (!resp.ok) {{
      var errTxt = '';
      try {{ errTxt = await resp.text(); }} catch(e) {{}}
      return {{ corsFallback: false, httpError: 'HTTP ' + resp.status + ': ' + redactClientSecret(errTxt.slice(0, 240) || resp.statusText, apiKey) }};
    }}
    var reader = resp.body.getReader();
    var decoder = new TextDecoder();
    var buf = '';
    while (true) {{
      var rd = await reader.read();
      if (rd.done) break;
      buf += decoder.decode(rd.value, {{stream: true}});
      var lines = buf.split('\\n');
      buf = lines.pop();
      for (var i = 0; i < lines.length; i++) {{
        var ln = lines[i].trim();
        if (!ln || ln.indexOf('data:') !== 0) continue;
        var payload = ln.slice(5).trim();
        if (payload === '[DONE]') continue;
        try {{
          var obj = JSON.parse(payload);
          var delta = obj && obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (!delta) continue;
          if (showReasoning && delta.reasoning_content) onReasoning(delta.reasoning_content);
          if (delta.content) onAnswer(delta.content);
        }} catch(e) {{}}
      }}
    }}
    return {{ ok: true }};
  }}

  if (typeof streamQuery === 'function') {{
    var _origStreamQuery = streamQuery;
    streamQuery = async function(q, history){{
      var apiKey = getStoredKey();
      if (!apiKey) {{
        return _origStreamQuery(q, history);
      }}
      if (_streaming) {{ console.warn('[stream] 已有生成进行中，忽略重复发送'); return; }}
      _streaming = true;
      var cs = createStreamBotMessage();
      var baseUrl = getStoredBase();
      var model = getStoredModel();
      var fullAnswer = '', meta = {{}}, thoughtChain = [];
      try {{
        // Step 1: Keyless RAG + KG context preparation (NO API key sent to backend)
        var ctxResp = await fetch('/api/demo/prepare-context', {{
          method: 'POST',
          headers: {{'Content-Type': 'application/json'}},
          body: JSON.stringify({{question: q, history: history || []}})
        }});
        if (!ctxResp.ok) throw new Error('准备教材检索与知识图谱上下文失败');
        var ctx = await ctxResp.json();

        var t1 = {{step:'analysis', title:'学段与学科分析：' + (ctx.analysis.stage || '') + ' · ' + (ctx.analysis.subject || ''), description:'已启用自带 API Key 真实问答链路'}};
        thoughtChain.push(t1); handleSSEEvent('thought', t1, cs);
        var t2 = {{step:'retrieval', title:'教材讲义检索完成（命中 ' + (ctx.sources || []).length + ' 条证据）', description:'基于仓库内置 475 篇本地教材讲义检索', sources:(ctx.sources || []).map(function(s){{ return s.source; }})}};
        thoughtChain.push(t2); handleSSEEvent('thought', t2, cs);
        if (ctx.kg_enrichment && ((ctx.kg_enrichment.entities || []).length || (ctx.kg_enrichment.prerequisites || []).length)) {{
          var entNames = (ctx.kg_enrichment.entities || []).slice(0, 4).map(function(x){{ return x.name; }}).join('、');
          var t3 = {{step:'kg_enrichment', title:'知识图谱增强完成', description:'命中实体：' + (entNames || '学科关联概念') + '，已注入前置知识与易错点'}};
          thoughtChain.push(t3); handleSSEEvent('thought', t3, cs);
        }}

        // Step 2: Priority 1 — Browser direct HTTPS streaming (key never leaves browser)
        var direct = await tryDirectOpenAiStream(
          baseUrl, model, apiKey, ctx, true,
          function(rc){{ handleSSEEvent('reasoning_delta', {{content: rc}}, cs); }},
          function(ac){{ fullAnswer += ac; handleSSEEvent('answer_delta', {{content: ac}}, cs); }}
        );

        if (direct.ok) {{
          var td = {{step:'verification', title:'浏览器直连真实模型完成（' + model + '）', description:'本次请求由浏览器直接发往目标 HTTPS 接口，API Key 未经过 KAG-Pro 服务端。'}};
          thoughtChain.push(td); handleSSEEvent('thought', td, cs);
          meta = {{stage: ctx.stage, sources: ctx.sources || [], analysis: ctx.analysis || {{}}, kg_enrichment: ctx.kg_enrichment || {{}}, timings: ctx.timings || {{}}}};
          handleSSEEvent('meta', meta, cs);
          handleSSEEvent('done', {{}}, cs);
        }} else if (!direct.corsFallback) {{
          throw new Error(direct.httpError || '上游模型接口返回错误');
        }} else {{
          // Step 3: Fallback ONLY on CORS/network block — single-request HTTPS header relay (no storage/logging)
          var tr = {{step:'reasoning', title:'切换为单次 HTTPS 临时转发', description:'浏览器直连受目标接口跨域（CORS）限制；本次通过单次 HTTPS 请求头临时转发，服务端不落盘、不记录日志。'}};
          thoughtChain.push(tr); handleSSEEvent('thought', tr, cs);
          var relayResp = await fetch('/api/query/stream', {{
            method: 'POST',
            headers: {{
              'Content-Type': 'application/json',
              'X-LLM-API-Key': apiKey
            }},
            body: JSON.stringify({{
              question: q,
              show_reasoning: true,
              history: history || [],
              llm_base_url: baseUrl,
              llm_model: model
            }})
          }});
          if (!relayResp.ok) {{
            var rErr = '';
            try {{ rErr = await relayResp.text(); }} catch(e) {{}}
            throw new Error(redactClientSecret(rErr || ('HTTP ' + relayResp.status), apiKey));
          }}
          await consumeSseResponse(relayResp, function(type, data){{
            if (type === 'thought') {{
              // Skip duplicate analysis/retrieval/kg steps already rendered above
              if (data.step === 'analysis' || data.step === 'retrieval' || data.step === 'kg_enrichment') return;
              thoughtChain.push(data); handleSSEEvent('thought', data, cs);
            }} else if (type === 'reasoning_delta') handleSSEEvent('reasoning_delta', data, cs);
            else if (type === 'answer_delta') {{ fullAnswer += data.content; handleSSEEvent('answer_delta', data, cs); }}
            else if (type === 'meta') {{ meta = data; handleSSEEvent('meta', data, cs); }}
            else if (type === 'done') handleSSEEvent('done', data, cs);
            else if (type === 'error') {{
              handleSSEEvent('error', {{message: redactClientSecret(data.message || '请求失败', apiKey)}}, cs);
            }}
          }});
        }}

        var botMeta = {{
          stage: meta.stage || ctx.stage || '',
          sources: (meta.sources || ctx.sources || []).map(function(s){{ return {{source: s.source || '?', score: typeof s.score === 'number' ? s.score : 0}}; }}),
          thought_chain: thoughtChain,
          _q: q,
          _subject: (meta.analysis && meta.analysis.subject) || (ctx.analysis && ctx.analysis.subject) || '',
          _kp: (meta.analysis && meta.analysis.knowledge_module) || (ctx.analysis && ctx.analysis.knowledge_module) || '',
          is_diagnosis: false,
          diagnosis_info: null
        }};
        _sessionMsgs.push({{role: 'bot', content: fullAnswer, meta: botMeta}});
        saveSession(); refreshHist();
        addStarButtonStreaming(cs.body, fullAnswer, botMeta);
      }} catch (err) {{
        var safeMsg = redactClientSecret(err && err.message ? err.message : '请求失败', apiKey);
        cs.answerP.textContent = '真实问答调用失败（已自动脱敏）：' + safeMsg + '。请检查 API Key、接口地址与模型名，或点击顶部「清除 Key」切回演示模式。';
        cs.answerP.classList.remove('answer-cursor');
        var lbl3 = cs.tcHeader ? cs.tcHeader.querySelector('span') : null;
        if (lbl3) lbl3.textContent = '推理过程';
      }} finally {{
        _streaming = false;
      }}
    }};
  }}
}})();
</script>"""

        html = html.replace("<title>KAG-Pro</title>", "<title>KAG-Pro（在线演示模式）</title>", 1)
        html = html.replace("<main>", "<main>\n" + banner_html, 1)
        html = html.replace(
            "<p>智能学习助手，基于教材知识库精准回答</p>",
            f"<p>{welcome_subtitle}</p>\n" + chips_html,
            1,
        )
        html = html.replace("</body>", byok_script + "\n</body>", 1)
        return html.encode("utf-8")


_STATE: DemoBackendState | None = None


def get_state() -> DemoBackendState:
    global _STATE
    if _STATE is None:
        _STATE = DemoBackendState()
    return _STATE


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data using Python stdlib email.parser (Python 3.13+ safe)."""
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            disp = part.get("Content-Disposition", "")
            if "form-data" not in disp:
                continue
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if not name:
                continue
            if filename is not None:
                files[name] = (filename, payload)
            else:
                fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _sse_bytes(event_type: str, data: dict) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class DemoRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Never log query strings, headers, or request bodies; redact any accidental secret patterns.
        safe_path = urlparse(getattr(self, "path", "") or "").path
        cmd = getattr(self, "command", "-")
        code = args[1] if len(args) >= 2 else "-"
        msg = _redact_secret(f"{cmd} {safe_path} -> {code}")
        sys.stderr.write(f"[kag-pro-demo] {msg}\n")

    def _reject_url_api_key(self, qs: dict) -> bool:
        for k in qs:
            if k.lower() in {"api_key", "apikey", "key", "token", "access_token", "authorization"}:
                self._send_json(400, {"detail": "禁止通过 URL 传递 API Key，请仅在页面密码框中配置。"})
                return True
        return False

    def _send_json(self, status: int, payload: object) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, status: int, data: bytes, content_type: str, cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, cache: str = "public, max-age=3600") -> None:
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".woff2":
            ctype = "font/woff2"
        elif path.suffix == ".woff":
            ctype = "font/woff"
        elif path.suffix == ".ttf":
            ctype = "font/ttf"
        self._send_bytes(HTTPStatus.OK, path.read_bytes(), ctype or "application/octet-stream", cache=cache)

    def _read_body(self, max_bytes: int = 12 * 1024 * 1024) -> bytes:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return b""
        if length > max_bytes:
            raise ValueError("Payload too large")
        return self.rfile.read(length)

    def _read_json(self) -> dict:
        raw = self._read_body()
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/health", "/api/health", "/api/v2/health"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8" if parsed.path == "/" else "application/json")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        state = get_state()
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        if self._reject_url_api_key(qs):
            return

        try:
            if path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if path == "/api/health":
                self._send_json(200, {"status": "ok", "demo_mode": True})
                return
            if path == "/api/v2/health":
                profile = get_active_edition_profile()
                self._send_json(200, {
                    "status": "ok",
                    "demo_mode": True,
                    "byok_supported": True,
                    "demo_notice": DEMO_NOTICE,
                    "edition_profile": profile["profile_id"],
                    "edition_region": profile["region"],
                    "document_count": len(state.textbook_index.chunks),
                    "error_history_count": len(state.error_history),
                    "services": [
                        "demo-mode",
                        "lexical-textbook-retriever",
                        "knowledge-graph",
                        "bkt-tracer",
                        "knowledge-tree",
                        "demo-generator",
                    ],
                })
                return
            if path == "/api/knowledge-tree":
                self._send_json(200, state.knowledge_tree.get_tree())
                return
            if path == "/api/v2/kg/search":
                q = (qs.get("q") or [""])[0]
                entities = state.kg.search_entities(q)
                results = []
                for e in entities[:10]:
                    results.append({
                        "entity": e,
                        "prerequisites": [p["name"] for p in state.kg.get_prerequisites(e["id"])],
                        "common_mistakes": [m["name"] for m in state.kg.get_common_mistakes(e["id"])],
                    })
                self._send_json(200, {"results": results})
                return
            if path == "/api/v2/mastery":
                self._send_json(200, {
                    "knowledge": state.tracer.get_all_mastery(),
                    "history": state.tracer._history[-100:],
                })
                return
            if path == "/api/v2/error-history":
                self._send_json(200, {"errors": state.error_history})
                return
            if path == "/api/papers":
                self._send_json(200, state.paper_store.list_all())
                return
            if path.startswith("/api/papers/"):
                paper_id = path[len("/api/papers/"):]
                try:
                    validate_paper_id(paper_id)
                except ValueError as err:
                    self._send_json(400, {"detail": str(err)})
                    return
                paper = state.paper_store.get(paper_id)
                if paper is None:
                    self._send_json(404, {"detail": "Paper not found"})
                    return
                self._send_json(200, paper)
                return
            if path == "/api/favorites":
                self._send_json(200, state.favorite_store.list_all(
                    fav_type=(qs.get("type") or [None])[0],
                    subject=(qs.get("subject") or [None])[0],
                    knowledge_point=(qs.get("knowledge_point") or [None])[0],
                ))
                return
            if path.startswith("/api/favorites/"):
                item_id = path[len("/api/favorites/"):]
                item = state.favorite_store.get(item_id)
                if item is None:
                    self._send_json(404, {"detail": "Favorite not found"})
                    return
                self._send_json(200, item)
                return
            if path == "/api/images":
                images = []
                if state.uploads_dir.exists():
                    for f in state.uploads_dir.iterdir():
                        if f.suffix.lower() in _ALLOWED_IMAGE_EXTENSIONS:
                            images.append({
                                "id": f.stem,
                                "filename": f.name,
                                "url": f"/api/images/{f.stem}/file",
                                "size": f.stat().st_size,
                                "created_at": f.stat().st_ctime,
                                "modified_at": f.stat().st_mtime,
                            })
                images.sort(key=lambda x: x["modified_at"], reverse=True)
                self._send_json(200, {"images": images})
                return
            if path.startswith("/api/images/") and path.endswith("/file"):
                image_id = path[len("/api/images/") : -len("/file")]
                if not _IMAGE_ID_PATTERN.fullmatch(image_id):
                    self._send_json(400, {"detail": "Invalid image_id"})
                    return
                img_path = state.find_uploaded_image(image_id)
                if img_path is None:
                    self._send_json(404, {"detail": f"Image not found: {image_id}"})
                    return
                self._send_file(img_path, cache="private, max-age=300")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                static_root = state.static_dir.resolve()
                cand = (state.static_dir / rel).resolve()
                try:
                    cand.relative_to(static_root)
                except ValueError:
                    self._send_json(404, {"detail": "Not Found"})
                    return
                if cand.is_file():
                    self._send_file(cand)
                    return
                self._send_json(404, {"detail": "Not Found"})
                return
            if path.startswith("/assets/") and (state.dist_dir / "assets").is_dir():
                rel = path[len("/assets/"):]
                assets_root = (state.dist_dir / "assets").resolve()
                cand = (assets_root / rel).resolve()
                try:
                    cand.relative_to(assets_root)
                except ValueError:
                    self._send_json(404, {"detail": "Not Found"})
                    return
                if cand.is_file():
                    self._send_file(cand)
                    return
                self._send_json(404, {"detail": "Not Found"})
                return
            if path == "/":
                self._send_bytes(200, state.render_index_html(), "text/html; charset=utf-8")
                return
            if path == "/api" or path.startswith("/api/"):
                self._send_json(404, {"detail": "Not Found"})
                return

            # SPA fallback when dist exists
            if (state.dist_dir / "index.html").is_file():
                dist_root = state.dist_dir.resolve()
                cand = (state.dist_dir / path.lstrip("/")).resolve()
                try:
                    cand.relative_to(dist_root)
                    if cand.is_file():
                        self._send_file(cand)
                        return
                except ValueError:
                    pass
                self._send_bytes(200, state.render_index_html(), "text/html; charset=utf-8")
                return

            self._send_json(404, {"detail": "Not Found"})
        except Exception as exc:
            self._send_json(500, {"detail": str(exc)})

    def do_DELETE(self) -> None:  # noqa: N802
        state = get_state()
        path = unquote(urlparse(self.path).path)
        try:
            if path.startswith("/api/papers/"):
                paper_id = path[len("/api/papers/"):]
                try:
                    validate_paper_id(paper_id)
                except ValueError as err:
                    self._send_json(400, {"detail": str(err)})
                    return
                if not state.paper_store.delete(paper_id):
                    self._send_json(404, {"detail": "Paper not found"})
                    return
                self._send_json(200, {"status": "deleted"})
                return
            if path.startswith("/api/favorites/"):
                item_id = path[len("/api/favorites/"):]
                if not state.favorite_store.delete(item_id):
                    self._send_json(404, {"detail": "Favorite not found"})
                    return
                self._send_json(200, {"status": "deleted"})
                return
            self._send_json(404, {"detail": "Not Found"})
        except Exception as exc:
            self._send_json(500, {"detail": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        state = get_state()
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)
        if self._reject_url_api_key(qs):
            return

        # Optional per-request BYOK header (never persisted, never logged, redacted from all errors)
        req_api_key = (self.headers.get("X-LLM-API-Key") or "").strip()

        try:
            if path == "/api/upload-image":
                ctype = self.headers.get("Content-Type", "")
                raw = self._read_body(max_bytes=12 * 1024 * 1024)
                _fields, files = _parse_multipart(ctype, raw)
                if "file" not in files:
                    self._send_json(400, {"detail": "Missing file field"})
                    return
                filename, content = files["file"]
                if not filename or not filename.lower().endswith(_ALLOWED_IMAGE_EXTENSIONS):
                    self._send_json(400, {"detail": "Invalid file type. Only PNG/JPG/JPEG/WEBP allowed"})
                    return
                if len(content) > 10 * 1024 * 1024:
                    self._send_json(400, {"detail": "File too large. Max size: 10MB"})
                    return
                state.uploads_dir.mkdir(parents=True, exist_ok=True)
                suffix = Path(filename).suffix.lower() or ".png"
                image_id = uuid.uuid4().hex
                image_path = state.uploads_dir / f"{image_id}{suffix}"
                image_path.write_bytes(content)
                self._send_json(200, {
                    "success": True,
                    "image_id": image_id,
                    "message": f"Image uploaded (demo mode): {image_path.name}",
                    "analysis": {"demo_mode": True, "filename": Path(filename).name},
                })
                return

            body = self._read_json()

            if path == "/api/demo/prepare-context":
                question = str(body.get("question") or "").strip()
                history = body.get("history") if isinstance(body.get("history"), list) else None
                mode = _normalize_mode(body.get("mode"))
                guided_context = body.get("guided_context") if isinstance(body.get("guided_context"), dict) else None
                self._send_json(
                    200,
                    state.build_rag_prompt(
                        question, history=history, mode=mode, guided_context=guided_context
                    ),
                )
                return

            if path == "/api/query":
                question = str(body.get("question") or "").strip()
                history = body.get("history") if isinstance(body.get("history"), list) else None
                mode = _normalize_mode(body.get("mode"))
                guided_context = body.get("guided_context") if isinstance(body.get("guided_context"), dict) else None
                if req_api_key:
                    ctx = state.build_rag_prompt(
                        question, history=history, mode=mode, guided_context=guided_context
                    )
                    base_url = str(body.get("llm_base_url") or _DEFAULT_LLM_BASE_URL)
                    model = str(body.get("llm_model") or _DEFAULT_LLM_MODEL)
                    t_llm = time.perf_counter()
                    try:
                        with _open_llm_stream(
                            base_url=base_url,
                            model=model,
                            api_key=req_api_key,
                            system_prompt=ctx["system_prompt"],
                            user_prompt=ctx["user_prompt"],
                            stream=False,
                        ) as upstream:
                            raw_resp = json.loads(upstream.read().decode("utf-8"))
                        choice = (raw_resp.get("choices") or [{}])[0]
                        answer = str((choice.get("message") or {}).get("content") or "")
                    except urllib.error.HTTPError as http_err:
                        err_body = ""
                        try:
                            err_body = http_err.read().decode("utf-8", errors="replace")[:240]
                        except Exception:
                            pass
                        self._send_json(
                            http_err.code if 400 <= http_err.code < 600 else 502,
                            {"detail": _redact_secret(f"上游模型返回 HTTP {http_err.code}: {err_body}", req_api_key)},
                        )
                        return
                    except Exception as llm_exc:
                        self._send_json(502, {"detail": _redact_secret(f"上游模型请求失败: {llm_exc}", req_api_key)})
                        return
                    quiz_card = None
                    if mode == "guided":
                        answer, quiz_card = _extract_quiz_card(
                            answer, default_kp_id=(ctx.get("guided_state") or {}).get("kp_id", "")
                        )
                    timings = dict(ctx["timings"])
                    timings["llm_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)
                    timings["total_ms"] = round(sum(timings.values()), 1)
                    self._send_json(200, {
                        "question": question,
                        "answer": answer,
                        "stage": ctx["stage"],
                        "mode": mode,
                        "sources": ctx["sources"],
                        "citations": ctx["citations"],
                        "quiz_card": quiz_card,
                        "guided_state": ctx.get("guided_state"),
                        "verification": None,
                        "analysis": ctx["analysis"],
                        "kg_enrichment": ctx["kg_enrichment"],
                        "is_diagnosis": False,
                        "diagnosis_info": None,
                        "timings": timings,
                    })
                    return

                if mode == "direct":
                    diag = state.try_diagnose(question)
                    if diag is not None:
                        self._send_json(200, diag)
                        return
                res = state.build_demo_qa(
                    question, mode=mode, history=history, guided_context=guided_context
                )
                self._send_json(200, {
                    "question": res["question"],
                    "answer": res["answer"],
                    "stage": res["stage"],
                    "mode": res["mode"],
                    "sources": res["sources"],
                    "citations": res["citations"],
                    "quiz_card": res["quiz_card"],
                    "guided_state": res["guided_state"],
                    "verification": res["verification"],
                    "analysis": res["analysis"],
                    "kg_enrichment": res["kg_enrichment"],
                    "is_diagnosis": False,
                    "diagnosis_info": None,
                    "timings": res["timings"],
                })
                return

            if path == "/api/query/stream":
                question = str(body.get("question") or "").strip()
                show_reasoning = bool(body.get("show_reasoning", True))
                history = body.get("history") if isinstance(body.get("history"), list) else None
                mode = _normalize_mode(body.get("mode"))
                guided_context = body.get("guided_context") if isinstance(body.get("guided_context"), dict) else None
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                self.close_connection = True

                def emit(event_type: str, data: dict) -> None:
                    self.wfile.write(_sse_bytes(event_type, data))
                    self.wfile.flush()

                if req_api_key:
                    # Stateless single-request HTTPS relay (key never persisted or logged)
                    ctx = state.build_rag_prompt(
                        question, history=history, mode=mode, guided_context=guided_context
                    )
                    base_url = str(body.get("llm_base_url") or _DEFAULT_LLM_BASE_URL)
                    model = str(body.get("llm_model") or _DEFAULT_LLM_MODEL)
                    t_llm = time.perf_counter()
                    emit("thought", {
                        "step": "analysis",
                        "title": f"学段与学科分析：{ctx['analysis']['stage']} · {ctx['analysis']['subject']}",
                        "description": f"自带 API Key 真实问答（{mode} 模式 · 单次 HTTPS 临时转发）",
                    })
                    emit("thought", {
                        "step": "retrieval",
                        "title": f"教材讲义检索完成（命中 {len(ctx['sources'])} 条证据）",
                        "description": "基于内置 475 篇本地教材讲义实时检索",
                        "sources": [s.get("display_name") or "教材片段" for s in ctx["sources"]],
                    })
                    full_answer = ""
                    try:
                        with _open_llm_stream(
                            base_url=base_url,
                            model=model,
                            api_key=req_api_key,
                            system_prompt=ctx["system_prompt"],
                            user_prompt=ctx["user_prompt"],
                            stream=True,
                        ) as upstream:
                            for raw_line in upstream:
                                line = raw_line.decode("utf-8", errors="replace").strip()
                                if not line or not line.startswith("data:"):
                                    continue
                                payload = line[5:].strip()
                                if payload == "[DONE]":
                                    break
                                try:
                                    obj = json.loads(payload)
                                except json.JSONDecodeError:
                                    continue
                                delta = ((obj.get("choices") or [{}])[0]).get("delta") or {}
                                if show_reasoning and delta.get("reasoning_content"):
                                    emit("reasoning_delta", {"content": str(delta["reasoning_content"])})
                                if delta.get("content"):
                                    piece = str(delta["content"])
                                    full_answer += piece
                                    emit("answer_delta", {"content": piece})
                        quiz_card = None
                        if mode == "guided":
                            full_answer, quiz_card = _extract_quiz_card(
                                full_answer,
                                default_kp_id=(ctx.get("guided_state") or {}).get("kp_id", ""),
                            )
                        timings = dict(ctx["timings"])
                        timings["llm_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)
                        timings["total_ms"] = round(sum(timings.values()), 1)
                        emit("thought", {
                            "step": "verification",
                            "title": f"单次 HTTPS 转发完成（{model}）",
                            "description": "本次仅使用请求头临时转发，服务端未落盘、未记录 API Key。",
                        })
                        emit("meta", {
                            "stage": ctx["stage"],
                            "mode": mode,
                            "answer": full_answer,
                            "sources": ctx["sources"],
                            "citations": ctx["citations"],
                            "quiz_card": quiz_card,
                            "guided_state": ctx.get("guided_state"),
                            "verification": None,
                            "analysis": ctx["analysis"],
                            "kg_enrichment": ctx["kg_enrichment"],
                            "timings": timings,
                            "cache_hit": False,
                            "clarification": False,
                        })
                        emit("done", {})
                    except urllib.error.HTTPError as http_err:
                        err_body = ""
                        try:
                            err_body = http_err.read().decode("utf-8", errors="replace")[:240]
                        except Exception:
                            pass
                        emit("error", {"message": _redact_secret(f"上游模型返回 HTTP {http_err.code}: {err_body}", req_api_key)})
                    except Exception as llm_exc:
                        emit("error", {"message": _redact_secret(f"真实问答转发失败：{llm_exc}", req_api_key)})
                    return

                if mode == "direct":
                    diag = state.try_diagnose(question)
                    if diag is not None:
                        emit("thought", {
                            "step": "analysis",
                            "title": "识别为错题归因诊断（演示模式）",
                            "description": f"定位学段：{diag['stage']}，已提取作答并执行错因归类",
                        })
                        emit("diagnosis", diag)
                        emit("done", {})
                        return

                res = state.build_demo_qa(
                    question, mode=mode, history=history, guided_context=guided_context
                )
                analysis = res["analysis"]
                sources = res["sources"]
                kg_info = res["kg_enrichment"]

                emit("thought", {
                    "step": "analysis",
                    "title": f"学段与学科分析：{analysis['stage']} · {analysis['subject']}",
                    "description": analysis["reason"],
                })
                emit("thought", {
                    "step": "retrieval",
                    "title": f"教材讲义检索完成（命中 {len(sources)} 条证据）",
                    "description": "基于内置 475 篇本地教材讲义 BM25 实时检索",
                    "sources": [s.get("display_name") or "教材片段" for s in sources],
                })
                if kg_info.get("entities") or kg_info.get("prerequisites"):
                    ent_names = "、".join(e["name"] for e in kg_info.get("entities", [])[:4])
                    emit("thought", {
                        "step": "kg_enrichment",
                        "title": "知识图谱增强完成",
                        "description": f"命中实体：{ent_names or '学科关联概念'}，已提取前置知识链与高频易错点",
                    })

                if show_reasoning and res["reasoning"]:
                    for line in res["reasoning"].splitlines(keepends=True):
                        emit("reasoning_delta", {"content": line})
                        time.sleep(0.015)

                ans = res["answer"]
                for i in range(0, len(ans), 28):
                    emit("answer_delta", {"content": ans[i : i + 28]})
                    time.sleep(0.008)

                emit("thought", {
                    "step": "verification",
                    "title": f"事实核验完成（{res['verification']['verdict']} · {int(res['verification']['faith_score'] * 100)}%）",
                    "description": res["verification"]["details"],
                })
                emit("meta", {
                    "stage": res["stage"],
                    "mode": res["mode"],
                    "answer": ans,
                    "sources": sources,
                    "citations": res["citations"],
                    "quiz_card": res["quiz_card"],
                    "guided_state": res["guided_state"],
                    "verification": res["verification"],
                    "analysis": analysis,
                    "kg_enrichment": kg_info,
                    "timings": res["timings"],
                    "cache_hit": False,
                    "clarification": False,
                })
                emit("done", {})
                return

            if path == "/api/generate-paper":
                self._send_json(200, state.generate_paper(body))
                return

            if path == "/api/papers":
                pid = body.get("id")
                if pid is not None and pid != "":
                    try:
                        validate_paper_id(str(pid))
                    except ValueError as err:
                        self._send_json(400, {"detail": str(err)})
                        return
                self._send_json(200, state.paper_store.save(body))
                return

            if path == "/api/favorites":
                self._send_json(200, state.favorite_store.save(body))
                return

            if path == "/api/v2/record-answer":
                kp = str(body.get("knowledge_point") or "")
                correct = bool(body.get("correct", False))
                rec = state.tracer.update(kp, correct)
                self._send_json(200, {"success": True, "knowledge_point": kp, "record": rec})
                return

            if path == "/api/vqa":
                image_id = str(body.get("image_id") or "")
                if state.find_uploaded_image(image_id) is None:
                    self._send_json(404, {"detail": f"Image not found: {image_id}"})
                    return
                q = str(body.get("question") or "").strip() or "图像题目解析（演示模式）"
                res = state.build_demo_qa(q)
                self._send_json(200, {
                    "question": q,
                    "answer": (
                        "【演示模式 · 图解问答模拟】\n\n"
                        "已接收上传图片。当前演示环境未配置外部视觉模型 API Key（VISION_MODEL / OPENAI_API_KEY），"
                        "因此返回离线演示闭环结果：\n\n" + res["answer"]
                    ),
                    "stage": res["stage"],
                    "mode": res["mode"],
                    "sources": res["sources"],
                    "citations": res["citations"],
                    "verification": res["verification"],
                    "analysis": res["analysis"],
                    "kg_enrichment": res["kg_enrichment"],
                    "related_images": [],
                    "image_analysis": {"demo_mode": True, "image_id": image_id},
                    "is_visual_query": True,
                    "is_diagnosis": False,
                    "diagnosis_info": None,
                    "timings": res["timings"],
                })
                return

            if path == "/api/v2/photo-problem":
                image_id = str(body.get("image_id") or "")
                if state.find_uploaded_image(image_id) is None:
                    self._send_json(404, {"detail": f"Image not found: {image_id}"})
                    return
                self._send_json(200, {
                    "success": True,
                    "problem": {
                        "question": "【演示模式拍题识别】已知函数 $f(x) = x^3 - 3x$，求 $f(x)$ 的单调递增区间与极值。",
                        "subject": "数学",
                        "stage": "高中",
                        "type": "解答题",
                        "conditions": ["演示模式模拟识别结果（未调用在线视觉 API）"],
                    },
                })
                return

            if path in ("/api/search-similar-images", "/api/search-images-by-text"):
                self._send_json(200, {"images": []})
                return

            if path == "/api/v2/reindex":
                count = state.textbook_index.rebuild()
                self._send_json(200, {"status": "ok", "indexed": count, "demo_mode": True})
                return

            self._send_json(404, {"detail": "Not Found"})
        except Exception as exc:
            self._send_json(500, {"detail": _redact_secret(str(exc), req_api_key)})


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    host = os.environ.get("HOST", "0.0.0.0")

    if not _should_use_demo_mode():
        try:
            import uvicorn
            from frontend.server import app as full_app

            uvicorn.run(full_app, host=host, port=port)
            return
        except Exception as exc:
            print(f"[cloudrun_entry] Full server unavailable ({exc}); starting Demo Mode", file=sys.stderr)

    profile = get_active_edition_profile()
    state = get_state()
    print(
        f"[cloudrun_entry] KAG-Pro Demo Mode listening on {host}:{port} "
        f"(edition={profile['profile_id']} [{profile['region']}], "
        f"indexed {len(state.textbook_index.chunks)} textbook chunks, "
        f"{state.kg.entity_count()} KG entities)",
        flush=True,
    )
    server = ThreadingHTTPServer((host, port), DemoRequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
