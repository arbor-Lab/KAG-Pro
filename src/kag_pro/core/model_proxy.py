"""Stateless OpenAI-compatible `/models` proxy helper with strict SSRF and secret redaction.

Security invariants:
- Pure Python 3 stdlib (usable in both FastAPI `frontend/server.py` and Cloud Run `cloudrun_entry.py`).
- API key is forwarded only via the upstream `Authorization: Bearer` header for the single request.
- Never writes keys to disk, never mutates server config, never logs keys, and redacts any secret echo.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.request
from urllib.parse import quote, urlparse

DEFAULT_OPENAI_BASE_URL = "https://api.deepseek.com/v1"

_SECRET_PATTERNS = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{6,}\b"), "sk-[REDACTED]"),
    (
        re.compile(
            r"(?i)((?:x-llm-api-key|api[_-]?key|authorization|access[_-]?token)\s*[:=]\s*)[^\s,\"'&;]+"
        ),
        r"\1[REDACTED]",
    ),
)


class ModelProxyError(Exception):
    """Raised when proxying `/models` fails validation or upstream request."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def redact_api_secret(text: str, secret: str = "") -> str:
    """Strictly redact API keys and bearer tokens from error details."""
    out = str(text or "")
    if secret:
        out = out.replace(secret, "[REDACTED_KEY]")
        encoded = quote(secret, safe="")
        if encoded and encoded != secret:
            out = out.replace(encoded, "[REDACTED_KEY]")
        if len(secret) >= 8:
            out = out.replace(secret[:8], "[REDACTED]")
            out = out.replace(secret[-6:], "[REDACTED]")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def validate_https_base_url(
    raw_url: str,
    *,
    default_url: str = DEFAULT_OPENAI_BASE_URL,
) -> str:
    """Validate an OpenAI-compatible HTTPS base URL with SSRF protection."""
    candidate = (raw_url or "").strip() or default_url
    parsed = urlparse(candidate)
    if parsed.scheme != "https":
        raise ModelProxyError(400, "接口地址仅支持 HTTPS 协议（https://...）")
    if parsed.username or parsed.password:
        raise ModelProxyError(400, "接口地址不允许包含用户名或密钥")
    if parsed.query or parsed.fragment:
        raise ModelProxyError(400, "接口地址不允许包含查询参数或锚点")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ModelProxyError(400, "接口地址缺少有效域名")
    if host in {"localhost", "metadata.google.internal", "metadata"} or host.endswith(
        (".local", ".internal", ".localhost")
    ):
        raise ModelProxyError(400, "接口地址不允许指向内网或本地地址")

    try:
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_global:
            raise ModelProxyError(400, "接口地址不允许指向私有或回环 IP")
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            for info in infos:
                addr = ipaddress.ip_address(info[4][0])
                if not addr.is_global:
                    raise ModelProxyError(400, "接口域名解析到了非公网 IP，已拒绝请求")
        except socket.gaierror:
            pass

    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break

    netloc = parsed.hostname or host
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return f"https://{netloc}{path}"


def extract_model_ids(payload: object) -> list[str]:
    """Extract sorted unique model IDs from OpenAI-compatible `/models` JSON."""
    raw_items: list[object] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_items = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_items = payload["models"]
    elif isinstance(payload, list):
        raw_items = payload

    ids: set[str] = set()
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            ids.add(item.strip())
        elif isinstance(item, dict):
            mid = item.get("id") or item.get("name")
            if isinstance(mid, str) and mid.strip():
                ids.add(mid.strip())

    return sorted(ids)


def fetch_openai_compatible_models(
    *,
    base_url: str,
    api_key: str,
    timeout: int = 15,
) -> list[str]:
    """Proxy `GET {base_url}/models` using a per-request Bearer token (stateless)."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ModelProxyError(401, "请先填写 API Key 后再获取模型列表。")

    safe_base = validate_https_base_url(base_url)
    endpoint = f"{safe_base}/models"
    req = urllib.request.Request(
        endpoint,
        headers={
            "Authorization": f"Bearer {clean_key}",
            "Accept": "application/json",
            "User-Agent": "KAG-Pro/2.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as http_err:
        code = http_err.code if 400 <= http_err.code < 600 else 502
        err_body = ""
        try:
            err_body = http_err.read(512).decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        if code in (401, 403):
            msg = f"获取模型失败（HTTP {code}）：API Key 无效或无权访问该接口。"
        elif code == 404:
            msg = "获取模型失败（HTTP 404）：该接口不支持 /models 列表，请检查接口地址或切换手动输入。"
        else:
            suffix = f"：{err_body[:180]}" if err_body else ""
            msg = f"获取模型失败（HTTP {code}）{suffix}"
        raise ModelProxyError(code, redact_api_secret(msg, clean_key)) from None
    except Exception as exc:
        raise ModelProxyError(
            502,
            redact_api_secret(f"连接接口获取模型失败：{exc}", clean_key),
        ) from None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise ModelProxyError(
            502,
            "获取模型失败：接口返回的不是有效 JSON，请检查接口地址或切换手动输入。",
        ) from None

    models = extract_model_ids(parsed)
    if not models:
        raise ModelProxyError(
            502,
            "接口未返回可用模型列表，可切换手动输入模型名称。",
        )
    return models
