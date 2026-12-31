#!/usr/bin/env python3
"""Deterministically generate `source_metadata_manifest.json` from textbook corpus files
and a replaceable region edition profile.

- Region-independent fields (`source_id`, `stage`, `subject`, `knowledge_point`)
  are extracted deterministically from each `.txt` file under
  `src/kag_pro/data/textbooks/`.
- Region-specific `edition` (and `display_name`) are driven solely by the
  selected region profile JSON under
  `src/kag_pro/data/textbooks/edition_profiles/` (default: `zhejiang_wenzhou`).
- Never fabricates chapter numbers, page numbers, or book volumes.

Usage:
    # Default profile (zhejiang_wenzhou)
    .venv/bin/python scripts/generate_source_metadata_manifest.py

    # Verify manifest matches current corpus + profile
    .venv/bin/python scripts/generate_source_metadata_manifest.py --check

    # Switch to another region profile (by profile name or JSON path)
    .venv/bin/python scripts/generate_source_metadata_manifest.py --profile path/to/region.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kag_pro.core.source_metadata import (  # noqa: E402
    DEFAULT_EDITION_PROFILE,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_PROFILES_DIR,
    DEFAULT_TEXTBOOKS_DIR,
    extract_manifest_entry_from_file,
    load_edition_profile,
)


def build_manifest(
    textbooks_dir: Path = DEFAULT_TEXTBOOKS_DIR,
    *,
    profile: str | Path = DEFAULT_EDITION_PROFILE,
    profiles_dir: Path = DEFAULT_PROFILES_DIR,
) -> dict:
    """Scan all `.txt` corpus files and combine them with the selected region profile."""
    edition_profile = load_edition_profile(profile, profiles_dir=profiles_dir)
    txt_files = sorted(textbooks_dir.glob("*.txt"), key=lambda p: p.name)
    entries = [
        extract_manifest_entry_from_file(p, edition_profile=edition_profile)
        for p in txt_files
    ]
    manual_review_ids = [
        e["source_id"] for e in entries if e.get("needs_manual_review")
    ]
    return {
        "version": 1,
        "profile_id": edition_profile["profile_id"],
        "region": edition_profile["region"],
        "edition_policy": edition_profile["editions"],
        "total_sources": len(entries),
        "needs_manual_review_count": len(manual_review_ids),
        "needs_manual_review_ids": manual_review_ids,
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic textbook source metadata manifest from a region profile."
    )
    parser.add_argument(
        "--textbooks-dir",
        type=Path,
        default=DEFAULT_TEXTBOOKS_DIR,
        help="Directory containing textbook .txt corpus files.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=DEFAULT_EDITION_PROFILE,
        help=(
            "Region edition profile name under edition_profiles/ "
            f"(default: {DEFAULT_EDITION_PROFILE}) or path to a profile JSON file."
        ),
    )
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        default=DEFAULT_PROFILES_DIR,
        help="Directory containing region edition profile JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output manifest JSON path.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing manifest matches fresh deterministic generation.",
    )
    args = parser.parse_args()

    manifest = build_manifest(
        args.textbooks_dir,
        profile=args.profile,
        profiles_dir=args.profiles_dir,
    )
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"

    if args.check:
        if not args.output.is_file():
            print(f"Manifest missing: {args.output}", file=sys.stderr)
            return 1
        existing = args.output.read_text(encoding="utf-8")
        if existing != serialized:
            print(
                f"Manifest out of date: {args.output}. Re-run generator script.",
                file=sys.stderr,
            )
            return 1
        print(
            f"OK: {args.output} matches {manifest['total_sources']} corpus files "
            f"(profile={manifest['profile_id']}, needs_manual_review={manifest['needs_manual_review_count']})."
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(
        f"Generated {args.output}: {manifest['total_sources']} entries "
        f"(profile={manifest['profile_id']}, region={manifest['region']}, "
        f"needs_manual_review={manifest['needs_manual_review_count']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
