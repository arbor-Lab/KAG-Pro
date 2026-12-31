"""Centralized textbook source metadata manifest loader and fallback resolver.

Manifest (`src/kag_pro/data/textbooks/source_metadata_manifest.json`) is the
single source of truth mapping internal corpus IDs (e.g. `gen_hig_bio_02.txt`)
to user-facing display metadata (`stage`, `subject`, `edition`,
`knowledge_point`, `display_name`).

Internal IDs remain unchanged in retrieval/indexing logic while user-visible
metadata never exposes raw filenames or fabricated chapter/page numbers.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TEXTBOOKS_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "textbooks"
)
DEFAULT_MANIFEST_PATH = DEFAULT_TEXTBOOKS_DIR / "source_metadata_manifest.json"

# Single source of truth for Zhejiang Wenzhou K-12 textbook editions (Stage x Subject -> Edition)
WENZHOU_TEXTBOOK_EDITIONS: dict[str, dict[str, str]] = {
    "小学": {
        "语文": "统编版",
        "道德与法治": "统编版",
        "数学": "人教版",
        "英语": "人教版（PEP）",
        "科学": "教科版",
    },
    "初中": {
        "语文": "统编版",
        "道德与法治": "统编版",
        "历史": "统编版",
        "数学": "浙教版",
        "科学": "浙教版",
        "英语": "外研版",
        "历史与社会": "人教版",
        "地理": "人教版",
    },
    "高中": {
        "语文": "统编版",
        "思想政治": "统编版",
        "历史": "统编版",
        "数学": "人教A版",
        "英语": "人教版（2019新版）",
        "物理": "人教版",
        "化学": "苏教版",
        "生物": "浙科版",
        "地理": "湘教版",
        "信息技术": "浙教版",
        "通用技术": "苏教版",
    },
}

_STAGE_CODE_MAP: dict[str, str] = {
    "ele": "小学",
    "elem": "小学",
    "elementary": "小学",
    "primary": "小学",
    "mid": "初中",
    "middle": "初中",
    "junior": "初中",
    "hig": "高中",
    "high": "高中",
    "senior": "高中",
}

_KNOWN_SUBJECTS = (
    "道德与法治",
    "思想政治",
    "历史与社会",
    "信息技术",
    "通用技术",
    "语文",
    "数学",
    "英语",
    "科学",
    "物理",
    "化学",
    "生物",
    "历史",
    "地理",
    "奥数",
)

_GEN_FILENAME_RE = re.compile(
    r"^(?:.*/)?gen_([a-z]+)_([a-z]+)_\d+(?:\.[a-z0-9]+)?$", re.IGNORECASE
)
_NUMBERED_FILENAME_RE = re.compile(
    r"^(?:.*/)?\d{1,3}_(.+?)(?:\.(?:txt|md|pdf))?$", re.IGNORECASE
)
_HEADER_LINE_RE = re.compile(
    r"^\s*(小学|初中|高中)\s*"
    r"(道德与法治|思想政治|历史与社会|信息技术|通用技术|科学综合|"
    r"语文|数学|英语|科学|物理|化学|生物|历史|地理|政治|奥数)"
    r"\s*[-—:：]\s*(.+?)\s*$"
)
_RAW_ID_RE = re.compile(
    r"(?:gen_[a-z]+_[a-z]+_\d+|\.(?:txt|md|pdf|json|csv)$|^\d{1,3}_|^[a-z0-9_.-]+$)",
    re.IGNORECASE,
)


def normalize_stage(raw: str | None) -> str:
    """Normalize stage name or code to 小学 / 初中 / 高中 (or empty string)."""
    if not raw:
        return ""
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return ""
    if "小学" in cleaned or _STAGE_CODE_MAP.get(cleaned) == "小学":
        return "小学"
    if "初中" in cleaned or _STAGE_CODE_MAP.get(cleaned) == "初中":
        return "初中"
    if "高中" in cleaned or _STAGE_CODE_MAP.get(cleaned) == "高中":
        return "高中"
    return ""


def normalize_subject(raw: str | None, stage: str = "") -> str:
    """Normalize Chinese/English subject label or corpus code."""
    if not raw:
        return ""
    trimmed = str(raw).strip()
    lower = trimmed.lower()
    if not lower:
        return ""

    if trimmed == "科学综合":
        return "科学"
    if trimmed in ("政治", "道法") or lower in ("pol", "politics", "morality"):
        return "思想政治" if stage == "高中" else "道德与法治"

    for subj in _KNOWN_SUBJECTS:
        if trimmed == subj or subj in trimmed:
            if subj == "道德与法治" and stage == "高中":
                return "思想政治"
            if subj == "思想政治" and stage and stage != "高中":
                return "道德与法治"
            return subj

    code_map = {
        "chi": "语文",
        "chn": "语文",
        "chinese": "语文",
        "mat": "数学",
        "math": "数学",
        "mathematics": "数学",
        "eng": "英语",
        "english": "英语",
        "sci": "科学",
        "science": "科学",
        "phy": "物理",
        "phys": "物理",
        "physics": "物理",
        "che": "化学",
        "chem": "化学",
        "chemistry": "化学",
        "bio": "生物",
        "biology": "生物",
        "his": "历史",
        "history": "历史",
        "geo": "地理",
        "geography": "地理",
        "soc": "历史与社会",
        "society": "历史与社会",
        "oly": "奥数",
        "olympiad": "奥数",
        "it": "信息技术",
        "inf": "信息技术",
        "tech": "通用技术",
        "gt": "通用技术",
    }
    return code_map.get(lower, "")


def lookup_wenzhou_edition(stage: str, subject: str) -> str | None:
    """Look up Wenzhou edition for (stage, subject); returns None if unmapped."""
    norm_stage = normalize_stage(stage)
    norm_subj = normalize_subject(subject, norm_stage)
    if not norm_stage or not norm_subj:
        return None
    return WENZHOU_TEXTBOOK_EDITIONS.get(norm_stage, {}).get(norm_subj)


def format_display_name(
    stage: str,
    subject: str,
    edition: str | None,
    knowledge_point: str,
) -> str:
    """Assemble standardized user-facing label: 「学段学科 · 版本 — 知识点」."""
    if stage and subject:
        base = f"{stage}{subject} · {edition}" if edition else f"{stage}{subject}"
    elif subject:
        base = f"{subject}教材"
    elif stage:
        base = f"{stage}教材"
    else:
        base = "K-12 教材"

    kp = (knowledge_point or "").strip()
    if kp and kp not in base:
        return f"{base} — {kp}"
    return base


def _infer_stage_subject_from_source_id(source_id: str) -> tuple[str, str]:
    """Deterministically infer (stage, subject) from internal filename pattern."""
    name = Path(source_id).name.strip() if source_id else ""
    if not name:
        return "", ""

    gen_match = _GEN_FILENAME_RE.match(name)
    if gen_match:
        stage = _STAGE_CODE_MAP.get(gen_match.group(1).lower(), "")
        subject = normalize_subject(gen_match.group(2), stage)
        return stage, subject

    num_match = _NUMBERED_FILENAME_RE.match(name)
    if num_match:
        cn_part = num_match.group(1).strip()
        stage = normalize_stage(cn_part)
        subject = normalize_subject(cn_part, stage)
        if not stage and re.search(r"分数初步|小数认识|三角形|四则运算|面积与周长", cn_part):
            stage = "小学"
        if not subject:
            if re.search(r"分数|小数|三角形|四则运算|面积|周长|代数|方程|函数|几何|导数|微积分|概率|统计", cn_part):
                subject = "数学"
            elif re.search(r"力学|压强|声光|电磁|物态", cn_part):
                subject = "物理"
            elif re.search(r"化学|反应|平衡", cn_part):
                subject = "化学"
        return stage, subject

    # Non-standard short mock filenames like chem_1.txt / bio.txt / phy.txt
    stem = Path(name).stem.lower()
    stage = normalize_stage(stem)
    subject = ""
    for token in re.split(r"[_\-\s\d]+", stem):
        if not token:
            continue
        if not stage:
            stage = normalize_stage(token)
        if not subject:
            subject = normalize_subject(token, stage)
    return stage, subject


def extract_manifest_entry_from_file(file_path: Path) -> dict[str, Any]:
    """Deterministically extract a manifest entry from a corpus `.txt` file.

    Uses only filename patterns and the file's header/first non-empty line.
    Never fabricates chapter numbers, page numbers, or book volumes.
    Marks `needs_manual_review = True` if knowledge_point cannot be extracted.
    """
    source_id = file_path.name
    stage, subject = _infer_stage_subject_from_source_id(source_id)
    knowledge_point = ""
    needs_manual_review = False

    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []

    first_non_empty = next((ln.strip() for ln in lines if ln.strip()), "")
    header_match = _HEADER_LINE_RE.match(first_non_empty)
    if header_match:
        header_stage = normalize_stage(header_match.group(1))
        header_subj = normalize_subject(header_match.group(2), header_stage or stage)
        if not stage:
            stage = header_stage
        if not subject:
            subject = header_subj
        kp_candidate = header_match.group(3).strip()
        if kp_candidate and not _RAW_ID_RE.search(kp_candidate):
            knowledge_point = kp_candidate
    elif first_non_empty:
        # Try clean first-line heading fallback (only if short & clearly a title)
        clean_first = re.sub(r"^[#\s【《]+|[】》\s]+$", "", first_non_empty).strip()
        if 2 <= len(clean_first) <= 28 and not re.search(r"[。！？]", clean_first):
            knowledge_point = clean_first

    if not knowledge_point:
        needs_manual_review = True
        knowledge_point = f"{subject}知识点" if subject else "待补充知识点"

    edition = lookup_wenzhou_edition(stage, subject)
    display_name = format_display_name(stage, subject, edition, knowledge_point)

    return {
        "source_id": source_id,
        "stage": stage,
        "subject": subject,
        "edition": edition,
        "knowledge_point": knowledge_point,
        "display_name": display_name,
        "needs_manual_review": needs_manual_review,
    }


@lru_cache(maxsize=4)
def _load_manifest_index_cached(manifest_path_str: str) -> dict[str, dict[str, Any]]:
    path = Path(manifest_path_str)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return {}

    index: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("source_id") or "").strip()
        if sid:
            index[sid] = entry
    return index


def load_source_metadata_manifest(
    manifest_path: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load the centralized source metadata manifest indexed by `source_id`.

    Returns an empty dict gracefully if the manifest file is absent or invalid.
    """
    resolved = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
    return _load_manifest_index_cached(str(resolved))


def clear_manifest_cache() -> None:
    """Clear cached manifest entries (useful for unit tests)."""
    _load_manifest_index_cached.cache_clear()


def resolve_source_display_metadata(
    source_id: str | None,
    chunk_text: str = "",
    *,
    stage_hint: str = "",
    subject_hint: str = "",
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve user-facing display metadata for a corpus source.

    1. Looks up `source_id` in the centralized manifest (single source of truth).
    2. When the manifest is missing or `source_id` is unregistered, falls back
       deterministically to a broad stage+subject category — NEVER exposing
       raw filenames (`gen_*`, `*.txt`, etc.) as `display_name`.
    """
    raw = str(source_id or "").strip()
    basename = Path(raw).name if raw else ""

    manifest = load_source_metadata_manifest(manifest_path)
    entry = manifest.get(basename) or manifest.get(raw)
    if entry:
        stage = str(entry.get("stage") or "")
        subject = str(entry.get("subject") or "")
        edition = entry.get("edition")
        kp = str(entry.get("knowledge_point") or "")
        display_name = str(entry.get("display_name") or "").strip()
        if not display_name or _RAW_ID_RE.search(display_name):
            display_name = format_display_name(stage, subject, edition, kp)
        return {
            "stage": stage,
            "subject": subject,
            "edition": edition,
            "knowledge_point": kp,
            "display_name": display_name,
        }

    # Graceful fallback when manifest is missing or source_id is unregistered
    inferred_stage, inferred_subject = _infer_stage_subject_from_source_id(basename)
    header_kp = ""
    if chunk_text:
        first_line = next((ln.strip() for ln in chunk_text.splitlines() if ln.strip()), "")
        m = _HEADER_LINE_RE.match(first_line)
        if m:
            inferred_stage = inferred_stage or normalize_stage(m.group(1))
            inferred_subject = inferred_subject or normalize_subject(
                m.group(2), inferred_stage
            )
            header_kp = m.group(3).strip()

    stage = inferred_stage or normalize_stage(stage_hint)
    subject = inferred_subject or normalize_subject(subject_hint, stage)
    # Fallback strictly omits edition when unregistered (broad stage+subject category only)
    knowledge_point = (
        header_kp
        if header_kp and not _RAW_ID_RE.search(header_kp)
        else (f"{subject}知识点" if subject else "学科知识点")
    )
    display_name = format_display_name(stage, subject, None, knowledge_point)

    return {
        "stage": stage,
        "subject": subject,
        "edition": None,
        "knowledge_point": knowledge_point,
        "display_name": display_name,
    }
