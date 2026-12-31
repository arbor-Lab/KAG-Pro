"""Centralized textbook source metadata manifest loader, region profile resolver,
and fallback display formatter.

Architecture:
- Region-specific textbook editions live exclusively in replaceable profile JSON
  files under `src/kag_pro/data/textbooks/edition_profiles/` (default:
  `zhejiang_wenzhou.json`), never hardcoded in generator/runtime logic.
- Corpus-derived fields (`source_id`, `stage`, `subject`, `knowledge_point`) are
  region-independent; `edition` and `display_name` in
  `source_metadata_manifest.json` are derived from the selected region profile.
- Internal IDs remain unchanged in retrieval/indexing logic while user-visible
  metadata never exposes raw filenames or fabricated chapter/page numbers.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_TEXTBOOKS_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "textbooks"
)
DEFAULT_PROFILES_DIR = DEFAULT_TEXTBOOKS_DIR / "edition_profiles"
DEFAULT_REGISTRY_PATH = DEFAULT_PROFILES_DIR / "registry.json"
DEFAULT_EDITION_PROFILE = "zhejiang_wenzhou"
EDITION_PROFILE_ENV_VAR = "TEXTBOOK_EDITION_PROFILE"
DEFAULT_MANIFEST_PATH = DEFAULT_TEXTBOOKS_DIR / "source_metadata_manifest.json"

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


def _resolve_profile_path(
    profile: str | Path | None = None,
    profiles_dir: Path = DEFAULT_PROFILES_DIR,
) -> Path:
    """Resolve a profile name (e.g. `zhejiang_wenzhou`) or explicit file path."""
    if profile is None:
        return profiles_dir / f"{DEFAULT_EDITION_PROFILE}.json"
    candidate = Path(profile)
    if candidate.is_file():
        return candidate
    name = str(profile).strip()
    if name.endswith(".json"):
        direct = profiles_dir / name
        if direct.is_file():
            return direct
        return candidate
    return profiles_dir / f"{name}.json"


def load_edition_profile(
    profile: str | Path | None = None,
    *,
    profiles_dir: Path = DEFAULT_PROFILES_DIR,
    _seen: set[Path] | None = None,
) -> dict[str, Any]:
    """Load a region textbook edition profile JSON, resolving optional `extends`.

    To switch regions, supply either a profile name inside `edition_profiles/`
    or a path to a JSON file. A child profile may specify `"extends"` to inherit
    a base profile and override only the differing `(stage, subject)` editions
    (setting an edition to `null` removes it for that region).
    """
    path = _resolve_profile_path(profile, profiles_dir=profiles_dir).resolve()
    seen = set(_seen or ())
    if path in seen:
        raise ValueError(f"Circular edition profile inheritance detected: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Edition profile not found: {path}")
    seen.add(path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Edition profile must be a JSON object: {path}")

    merged_editions: dict[str, dict[str, str]] = {}
    base_ref = raw.get("extends")
    if base_ref:
        base_profile = load_edition_profile(
            base_ref, profiles_dir=profiles_dir, _seen=seen
        )
        for st, subj_map in (base_profile.get("editions") or {}).items():
            if isinstance(subj_map, dict):
                merged_editions[st] = dict(subj_map)

    own_editions = raw.get("editions")
    if not isinstance(own_editions, dict):
        raise ValueError(f"Edition profile missing 'editions' mapping: {path}")

    for stage_key, subj_map in own_editions.items():
        if not isinstance(subj_map, dict):
            continue
        stage_bucket = merged_editions.setdefault(str(stage_key), {})
        for subj_key, edition_val in subj_map.items():
            if edition_val is None or str(edition_val).strip() == "":
                stage_bucket.pop(str(subj_key), None)
            else:
                stage_bucket[str(subj_key)] = str(edition_val).strip()

    profile_id = str(raw.get("profile_id") or path.stem).strip()
    region = str(raw.get("region") or profile_id).strip()
    return {
        "profile_id": profile_id,
        "region": region,
        "editions": merged_editions,
    }


def lookup_edition_in_profile(
    stage: str,
    subject: str,
    edition_profile: dict[str, Any],
) -> str | None:
    """Look up textbook edition for `(stage, subject)` in a loaded region profile."""
    norm_stage = normalize_stage(stage)
    norm_subj = normalize_subject(subject, norm_stage)
    if not norm_stage or not norm_subj:
        return None
    editions = edition_profile.get("editions") if isinstance(edition_profile, dict) else None
    if not isinstance(editions, dict):
        return None
    stage_map = editions.get(norm_stage)
    if not isinstance(stage_map, dict):
        return None
    val = stage_map.get(norm_subj)
    return str(val).strip() if val else None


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


def extract_manifest_entry_from_file(
    file_path: Path,
    edition_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically extract a manifest entry from a corpus `.txt` file.

    Region-independent fields (`source_id`, `stage`, `subject`,
    `knowledge_point`, `needs_manual_review`) come purely from the corpus file.
    `edition` and `display_name` are resolved from `edition_profile` (defaulting
    to `zhejiang_wenzhou`). Never fabricates chapter/page/volume numbers.
    """
    profile_data = (
        edition_profile
        if edition_profile is not None
        else load_edition_profile(DEFAULT_EDITION_PROFILE)
    )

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
        clean_first = re.sub(r"^[#\s【《]+|[】》\s]+$", "", first_non_empty).strip()
        if 2 <= len(clean_first) <= 28 and not re.search(r"[。！？]", clean_first):
            knowledge_point = clean_first

    if not knowledge_point:
        needs_manual_review = True
        knowledge_point = f"{subject}知识点" if subject else "待补充知识点"

    edition = lookup_edition_in_profile(stage, subject, profile_data)
    display_name = format_display_name(stage, subject, edition, knowledge_point)

    return {
        "source_id": source_id,
        "stage": stage,
        "subject": subject,
        "knowledge_point": knowledge_point,
        "edition": edition,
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


def load_edition_profile_registry(
    registry_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load the centralized region profile registry (`edition_profiles/registry.json`)."""
    path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Edition profile registry not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), list):
        raise ValueError(f"Invalid edition profile registry format: {path}")
    return raw


def list_registered_profile_ids(
    registry_path: Path | str | None = None,
) -> list[str]:
    """Return ordered list of registered profile IDs from `registry.json`."""
    try:
        reg = load_edition_profile_registry(registry_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return [DEFAULT_EDITION_PROFILE]
    return [
        str(item.get("profile_id")).strip()
        for item in reg.get("profiles", [])
        if isinstance(item, dict) and str(item.get("profile_id") or "").strip()
    ]


def get_active_edition_profile_id() -> str:
    """Read active profile ID from `TEXTBOOK_EDITION_PROFILE` (default: `zhejiang_wenzhou`)."""
    raw = (os.getenv(EDITION_PROFILE_ENV_VAR) or "").strip()
    return raw or DEFAULT_EDITION_PROFILE


@lru_cache(maxsize=16)
def _load_edition_profile_cached(
    profile_key: str,
    profiles_dir_str: str,
) -> dict[str, Any]:
    return load_edition_profile(
        profile_key,
        profiles_dir=Path(profiles_dir_str),
    )


def get_active_edition_profile(
    profile: dict[str, Any] | str | Path | None = None,
    *,
    profiles_dir: Path = DEFAULT_PROFILES_DIR,
) -> dict[str, Any]:
    """Resolve and validate the active runtime textbook edition profile.

    Fail-fast policy: if an explicit invalid/unknown profile is configured via
    `TEXTBOOK_EDITION_PROFILE` (or passed directly), raises `ValueError` listing
    all valid registered profiles instead of silently serving the wrong region.
    """
    if isinstance(profile, dict):
        return profile

    target = str(profile).strip() if profile is not None else get_active_edition_profile_id()
    if not target:
        target = DEFAULT_EDITION_PROFILE

    try:
        return _load_edition_profile_cached(target, str(profiles_dir.resolve()))
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        available = ", ".join(list_registered_profile_ids())
        raise ValueError(
            f"Invalid textbook edition profile {target!r} "
            f"(env {EDITION_PROFILE_ENV_VAR}): {exc}. "
            f"Available profiles: {available}"
        ) from exc


def clear_manifest_cache() -> None:
    """Clear cached manifest and profile entries (useful for unit tests)."""
    _load_manifest_index_cached.cache_clear()
    _load_edition_profile_cached.cache_clear()


def resolve_source_display_metadata(
    source_id: str | None,
    chunk_text: str = "",
    *,
    stage_hint: str = "",
    subject_hint: str = "",
    manifest_path: Path | str | None = None,
    edition_profile: dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Resolve user-facing display metadata for a corpus source.

    1. Looks up region-independent fields (`stage`, `subject`, `knowledge_point`)
       from the centralized manifest (single source of truth).
    2. Overlays `edition` dynamically from the active runtime region profile
       (`TEXTBOOK_EDITION_PROFILE`, default `zhejiang_wenzhou`), so switching
       regions at startup requires no manifest regeneration.
    3. When the manifest is missing or `source_id` is unregistered, falls back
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
        kp = str(entry.get("knowledge_point") or "")
        active_profile = get_active_edition_profile(edition_profile)
        edition = lookup_edition_in_profile(stage, subject, active_profile)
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
