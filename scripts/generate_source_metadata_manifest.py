#!/usr/bin/env python3
"""Deterministically generate `source_metadata_manifest.json` from textbook corpus files.

Extracts internal ID, stage, subject, Zhejiang Wenzhou textbook edition, and
knowledge point from each `.txt` file under `src/kag_pro/data/textbooks/`.
Never fabricates chapter numbers, page numbers, or book volumes; entries whose
knowledge point cannot be deterministically extracted are marked with
`needs_manual_review = true`.

Usage:
    .venv/bin/python scripts/generate_source_metadata_manifest.py
    .venv/bin/python scripts/generate_source_metadata_manifest.py --check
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
    DEFAULT_MANIFEST_PATH,
    DEFAULT_TEXTBOOKS_DIR,
    WENZHOU_TEXTBOOK_EDITIONS,
    extract_manifest_entry_from_file,
)


def build_manifest(textbooks_dir: Path = DEFAULT_TEXTBOOKS_DIR) -> dict:
    """Scan all `.txt` corpus files and return the complete manifest dict."""
    txt_files = sorted(textbooks_dir.glob("*.txt"), key=lambda p: p.name)
    entries = [extract_manifest_entry_from_file(p) for p in txt_files]
    manual_review_ids = [
        e["source_id"] for e in entries if e.get("needs_manual_review")
    ]
    return {
        "version": 1,
        "region": "浙江温州",
        "edition_policy": WENZHOU_TEXTBOOK_EDITIONS,
        "total_sources": len(entries),
        "needs_manual_review_count": len(manual_review_ids),
        "needs_manual_review_ids": manual_review_ids,
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic textbook source metadata manifest."
    )
    parser.add_argument(
        "--textbooks-dir",
        type=Path,
        default=DEFAULT_TEXTBOOKS_DIR,
        help="Directory containing textbook .txt corpus files.",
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

    manifest = build_manifest(args.textbooks_dir)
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
            f"(needs_manual_review={manifest['needs_manual_review_count']})."
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(
        f"Generated {args.output}: {manifest['total_sources']} entries, "
        f"needs_manual_review={manifest['needs_manual_review_count']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
