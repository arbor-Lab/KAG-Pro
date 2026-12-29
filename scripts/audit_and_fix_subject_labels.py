#!/usr/bin/env python3
"""Deterministic subject-label audit for both live ChromaDB and the 4-subject KG pilot.

Zero LLM API calls. Read-only against ChromaDB by default (only writes to ChromaDB when
`--apply-chroma` is explicitly passed). Never modifies any frozen benchmark file.

Outputs a detailed JSON report containing:
- Live ChromaDB (2,606 chunks) audit using updated `DocumentLoader._infer_subject`
  (filename code -> filename keywords -> title-line keywords -> text fallback).
- 4-subject KG pilot checkpoint (1,394 chunks) before/after subject repair detail
  (`chunk_id`, `chroma_id`, `source`, `title`, `old_subject`, `expected_subject`,
   `rule_source`, `triple_count`, `in_4subj_scope`).
- Ambiguous/reviewable items count and per-transition statistics.
"""

from __future__ import annotations

import argparse
import collections
import json
from datetime import datetime
from pathlib import Path

import chromadb

from kag_pro.core.loader import DocumentLoader

PILOT_SUBJECTS = frozenset({"math", "physics", "chemistry", "biology"})

# Title-prefix hints like "高中物理 - ...", "小学奥数 - ...", "初中科学综合 - ..."
_TITLE_SUBJECT_HINTS: tuple[tuple[str, str], ...] = (
    ("数学", "math"),
    ("奥数", "math"),
    ("物理", "physics"),
    ("化学", "chemistry"),
    ("生物", "biology"),
    ("地理", "geography"),
    ("历史", "history"),
    ("语文", "chinese"),
    ("英语", "english"),
    ("科学综合", "general"),
    ("科学", "general"),
    ("道德与法治", "general"),
    ("思想政治", "general"),
    ("政治", "general"),
)


def infer_subject_with_rule(source: str, text: str) -> tuple[str, str]:
    """Return `(expected_subject, rule_source)` using deterministic file/title/keyword rules."""
    filename = Path(source).name
    _, gen_subject = DocumentLoader._parse_gen_filename(filename)
    if gen_subject:
        return gen_subject, "filename_gen_code"

    from_filename = DocumentLoader._best_keyword_subject(filename)
    if from_filename:
        return from_filename, "filename_keyword"

    first_line = (text or "").splitlines()[0].strip() if text else ""
    title_prefix = first_line.split("-", 1)[0] if "-" in first_line else first_line[:24]
    for hint, subj in _TITLE_SUBJECT_HINTS:
        if hint in title_prefix:
            return subj, "title_prefix"

    inferred = DocumentLoader._infer_subject(filename, text or "")
    return inferred, "text_keyword_fallback"


def _title_line(text: str) -> str:
    for line in (text or "").splitlines():
        s = line.strip()
        if s:
            return s[:100]
    return ""


def _title_subject_hint(text: str) -> str | None:
    first_line = _title_line(text)
    if not first_line:
        return None
    prefix = first_line.split("-", 1)[0] if "-" in first_line else first_line[:24]
    for hint, subj in _TITLE_SUBJECT_HINTS:
        if hint in prefix:
            return subj
    return None


def audit_subject_labels(
    persist_dir: str = "data/chroma_db",
    collection_name: str = "kagpro_education",
    checkpoint_path: str = "benchmarks/results/kg_pilot_4subj_checkpoint.jsonl",
    apply_chroma: bool = False,
) -> dict:
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    data = collection.get(include=["metadatas", "documents"])
    ids, metas, docs = data["ids"], data["metadatas"], data["documents"]

    # Group by source to get reliable file-level title / head text (chunk 0 carries the title)
    file_head_text: dict[str, str] = {}
    for _cid, md, doc in zip(ids, metas, docs):
        src = md.get("source", "")
        if src not in file_head_text or len(doc or "") > 0 and " - " in _title_line(doc or ""):
            if src not in file_head_text or " - " not in _title_line(file_head_text[src]):
                file_head_text[src] = doc or ""

    # 1. Audit live ChromaDB (2,606 chunks)
    chroma_fixes: list[dict] = []
    chroma_ambiguous: list[dict] = []
    chroma_by_id: dict[str, tuple[str, dict, str]] = {}
    chroma_by_md5: dict[str, tuple[str, dict, str]] = {}
    chroma_transitions = collections.Counter()

    update_ids: list[str] = []
    update_metas: list[dict] = []

    for cid, md, doc in zip(ids, metas, docs):
        src = md.get("source", "")
        cur_subj = md.get("subject")
        head_text = file_head_text.get(src, doc or "")
        exp_subj, rule_src = infer_subject_with_rule(src, head_text)
        title_subj = _title_subject_hint(head_text)
        title = _title_line(head_text)

        chroma_by_id[cid] = (cid, md, doc or "")
        chroma_by_md5.setdefault(cid.split("_")[0], (cid, md, doc or ""))

        if exp_subj != cur_subj:
            chroma_transitions[f"{cur_subj}->{exp_subj}"] += 1
            chroma_fixes.append(
                {
                    "chunk_id": cid,
                    "source": src,
                    "title": title,
                    "old_subject": cur_subj,
                    "new_subject": exp_subj,
                    "rule_source": rule_src,
                }
            )
            if apply_chroma:
                update_ids.append(cid)
                update_metas.append({**md, "subject": exp_subj})
        elif title_subj and title_subj != exp_subj and rule_src == "text_keyword_fallback":
            chroma_ambiguous.append(
                {
                    "chunk_id": cid,
                    "source": src,
                    "title": title,
                    "labeled_subject": cur_subj,
                    "title_hint_subject": title_subj,
                    "rule_source": rule_src,
                }
            )

    if apply_chroma and update_ids:
        collection.update(ids=update_ids, metadatas=update_metas)

    # 2. Audit 4-subject KG pilot checkpoint (1,394 chunks)
    ckpt_file = Path(checkpoint_path)
    ckpt_rows = [
        json.loads(line)
        for line in ckpt_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    pilot_fixes: list[dict] = []
    pilot_ambiguous: list[dict] = []
    pilot_unmatched: list[dict] = []
    pilot_transitions = collections.Counter()
    pilot_by_file = collections.Counter()
    total_triples = 0
    mislabeled_triples = 0
    non_pilot_triples = 0

    for row in ckpt_rows:
        old_cid = row["chunk_id"]
        old_subj = row.get("subject")
        triples = row.get("triples") or []
        total_triples += len(triples)

        match = chroma_by_id.get(old_cid) or chroma_by_md5.get(old_cid.split("_")[0])
        if match is None:
            pilot_unmatched.append({"chunk_id": old_cid, "old_subject": old_subj, "triple_count": len(triples)})
            continue

        live_cid, md, doc = match
        src = md.get("source", "")
        head_text = file_head_text.get(src, doc)
        exp_subj, rule_src = infer_subject_with_rule(src, head_text)
        title = _title_line(head_text)
        title_subj = _title_subject_hint(head_text)

        if exp_subj != old_subj:
            pilot_transitions[f"{old_subj}->{exp_subj}"] += 1
            pilot_by_file[(src, old_subj, exp_subj)] += 1
            mislabeled_triples += len(triples)
            in_scope = exp_subj in PILOT_SUBJECTS
            if not in_scope:
                non_pilot_triples += len(triples)
            pilot_fixes.append(
                {
                    "chunk_id": old_cid,
                    "chroma_id": live_cid,
                    "source": src,
                    "title": title,
                    "old_subject": old_subj,
                    "new_subject": exp_subj,
                    "rule_source": rule_src,
                    "triple_count": len(triples),
                    "in_4subj_scope": in_scope,
                    "action": "relabel_in_pilot" if in_scope else "drop_non_4subj_pollution",
                }
            )
        elif title_subj and title_subj != exp_subj and rule_src not in {"filename_gen_code", "filename_keyword"}:
            pilot_ambiguous.append(
                {
                    "chunk_id": old_cid,
                    "chroma_id": live_cid,
                    "source": src,
                    "title": title,
                    "subject": old_subj,
                    "title_hint_subject": title_subj,
                    "rule_source": rule_src,
                }
            )

    report = {
        "timestamp": datetime.now().isoformat(),
        "llm_calls": 0,
        "chroma_write_applied": bool(apply_chroma and update_ids),
        "live_chroma": {
            "persist_dir": persist_dir,
            "collection": collection_name,
            "total_chunks": len(ids),
            "mislabeled_chunks": len(chroma_fixes),
            "mislabel_rate": round(len(chroma_fixes) / max(len(ids), 1), 6),
            "remaining_ambiguous_chunks": len(chroma_ambiguous),
            "transitions": dict(chroma_transitions),
            "fixes": chroma_fixes,
            "ambiguous": chroma_ambiguous,
        },
        "kg_pilot_checkpoint": {
            "checkpoint_path": str(checkpoint_path),
            "total_chunks": len(ckpt_rows),
            "total_triples": total_triples,
            "mislabeled_chunks": len(pilot_fixes),
            "mislabel_rate": round(len(pilot_fixes) / max(len(ckpt_rows), 1), 6),
            "mislabeled_triples": mislabeled_triples,
            "non_4subj_polluted_triples": non_pilot_triples,
            "in_4subj_relabeled_triples": mislabeled_triples - non_pilot_triples,
            "unmatched_chunks": len(pilot_unmatched),
            "remaining_ambiguous_chunks": len(pilot_ambiguous),
            "transitions": dict(pilot_transitions),
            "affected_files_count": len(pilot_by_file),
            "affected_files": [
                {"source": src, "old_subject": old_s, "new_subject": new_s, "chunks": cnt}
                for (src, old_s, new_s), cnt in sorted(pilot_by_file.items(), key=lambda x: (-x[1], x[0]))
            ],
            "fixes": pilot_fixes,
            "ambiguous": pilot_ambiguous,
            "unmatched": pilot_unmatched,
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and export deterministic subject-label repairs (zero LLM).")
    parser.add_argument("--persist-dir", default="data/chroma_db")
    parser.add_argument("--collection", default="kagpro_education")
    parser.add_argument("--checkpoint", default="benchmarks/results/kg_pilot_4subj_checkpoint.jsonl")
    parser.add_argument(
        "--output",
        default="benchmarks/results/kg_pilot_4subj_subject_fix_detail.json",
    )
    parser.add_argument(
        "--apply-chroma",
        action="store_true",
        help="Apply metadata fixes in-place to ChromaDB (default: read-only).",
    )
    args = parser.parse_args()

    report = audit_subject_labels(
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        checkpoint_path=args.checkpoint,
        apply_chroma=args.apply_chroma,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lc = report["live_chroma"]
    kp = report["kg_pilot_checkpoint"]
    print(
        f"[Live Chroma] total={lc['total_chunks']} mislabeled={lc['mislabeled_chunks']} "
        f"({lc['mislabel_rate']*100:.2f}%) ambiguous={lc['remaining_ambiguous_chunks']} "
        f"transitions={lc['transitions']} write_applied={report['chroma_write_applied']}"
    )
    print(
        f"[KG Pilot 1394] total={kp['total_chunks']} mislabeled={kp['mislabeled_chunks']} "
        f"({kp['mislabel_rate']*100:.2f}%) affected_files={kp['affected_files_count']} "
        f"polluted_triples={kp['non_4subj_polluted_triples']} relabeled_triples={kp['in_4subj_relabeled_triples']} "
        f"ambiguous={kp['remaining_ambiguous_chunks']} unmatched={kp['unmatched_chunks']}"
    )
    print(f"Saved subject audit detail: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
