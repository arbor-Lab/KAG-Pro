#!/usr/bin/env python3
"""Stratified 50-chunk pilot for LLM Structured Output KG extraction.

Features:
- Stratified sampling across subjects from local ChromaDB (deterministic seed)
- Resumable JSONL checkpointing so interrupted runs never waste API tokens
- Exact prompt/completion token usage & projected full-corpus (2,638 chunks) budget
- Exports merged KnowledgeGraph JSON + 20-triple human precision audit file
"""

import argparse
import json
import random
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from kag_pro.core.vector_store import VectorStore
from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.structured_extractor import (
    ExtractedTriple,
    StructuredKGExtractor,
    merge_triples_into_kg,
)


def stratified_sample_chunks(
    docs: list[dict],
    limit: int = 50,
    min_chars: int = 80,
    seed: int = 42,
    subjects: list[str] | None = None,
) -> list[dict]:
    """Sample chunks evenly across subjects with deterministic randomness."""
    rng = random.Random(seed)
    allowed = {s.strip().lower() for s in subjects} if subjects else None
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        text = (d.get("text") or "").strip()
        if len(text) < min_chars:
            continue
        subj = str((d.get("metadata") or {}).get("subject") or "unknown")
        if allowed and subj.lower() not in allowed:
            continue
        by_subject[subj].append(d)

    subjects = sorted(by_subject.keys())
    for subj in subjects:
        rng.shuffle(by_subject[subj])

    selected: list[dict] = []
    idx = 0
    while len(selected) < limit:
        added_this_round = False
        for subj in subjects:
            bucket = by_subject[subj]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_this_round = True
                if len(selected) >= limit:
                    break
        if not added_this_round:
            break
        idx += 1

    return selected


def run_pilot(
    limit: int = 50,
    max_triples: int = 5,
    min_confidence: float = 0.75,
    seed: int = 42,
    subjects: list[str] | None = None,
    workers: int = 1,
    tag: str = "50",
    checkpoint_path: str | None = None,
    kg_output_path: str | None = None,
    report_path: str | None = None,
    audit_path: str | None = None,
    resume: bool = True,
) -> dict:
    checkpoint_path = checkpoint_path or f"benchmarks/results/kg_pilot_{tag}_checkpoint.jsonl"
    kg_output_path = kg_output_path or f"data/kg_pilot_{tag}.json"
    report_path = report_path or f"benchmarks/results/kg_pilot_{tag}_report.json"
    audit_path = audit_path or f"benchmarks/results/kg_pilot_{tag}_audit.json"
    store = VectorStore()
    all_docs = store.get_all_documents()
    if not all_docs:
        raise RuntimeError("VectorStore is empty. Please index textbooks first.")

    sampled = stratified_sample_chunks(all_docs, limit=limit, seed=seed, subjects=subjects)
    chunk_text_map = {d["id"]: d["text"] for d in sampled}

    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[str, dict] = {}
    if resume and ckpt_file.exists():
        with open(ckpt_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    completed[rec["chunk_id"]] = rec
        print(f"Resumed {len(completed)}/{len(sampled)} chunks from checkpoint.")

    extractor = StructuredKGExtractor(
        max_triples_per_chunk=max_triples,
        min_confidence=min_confidence,
    )

    pending = [d for d in sampled if d["id"] not in completed]
    if completed:
        print(f"Pending after resume: {len(pending)}/{len(sampled)} chunks")

    write_lock = threading.Lock()
    counter = {"done": len(completed), "errors": 0}

    def _extract_one(doc: dict) -> dict:
        cid = doc["id"]
        subject = str((doc.get("metadata") or {}).get("subject") or "unknown")
        out = extractor.extract_chunk(chunk_id=cid, text=doc["text"], subject=subject)
        return {
            "chunk_id": cid,
            "subject": subject,
            "triples": [t.model_dump() for t in out.triples],
            "usage": out.usage.model_dump(),
            "error": out.error,
        }

    def _persist(rec: dict) -> None:
        with write_lock:
            with open(ckpt_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            completed[rec["chunk_id"]] = rec
            counter["done"] += 1
            if rec.get("error"):
                counter["errors"] += 1
            status = f"ERR: {rec['error']}" if rec.get("error") else f"{len(rec['triples'])} triples"
            usage = rec.get("usage") or {}
            print(
                f"[{counter['done']:03d}/{len(sampled)}] {rec['subject']:<10} | {status:<14} | "
                f"tokens={usage.get('total_tokens', 0)} ({usage.get('latency_ms', 0):.0f}ms)"
            )

    if workers and workers > 1 and pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_extract_one, doc) for doc in pending]
            for fut in as_completed(futures):
                _persist(fut.result())
    else:
        for doc in pending:
            _persist(_extract_one(doc))

    # Aggregate results and merge into KG (starting from default KG to preserve aliases)
    all_triples: list[ExtractedTriple] = []
    total_prompt = 0
    total_completion = 0
    total_latency_ms = 0.0
    error_count = 0
    per_subject_triples: dict[str, int] = defaultdict(int)

    for doc in sampled:
        rec = completed[doc["id"]]
        usage = rec.get("usage") or {}
        total_prompt += int(usage.get("prompt_tokens", 0))
        total_completion += int(usage.get("completion_tokens", 0))
        total_latency_ms += float(usage.get("latency_ms", 0.0))
        if rec.get("error"):
            error_count += 1
        for t_dict in rec.get("triples", []):
            triple = ExtractedTriple(**t_dict)
            all_triples.append(triple)
            per_subject_triples[triple.subject] += 1

    base_kg = EntityExtractor.build_default_kg()
    base_entities, base_relations = base_kg.entity_count(), base_kg.relation_count()
    merged_kg = merge_triples_into_kg(all_triples, base_kg=base_kg)
    Path(kg_output_path).parent.mkdir(parents=True, exist_ok=True)
    merged_kg.save(kg_output_path)

    n_chunks = max(len(sampled), 1)
    total_corpus = len(all_docs)
    avg_prompt = total_prompt / n_chunks
    avg_completion = total_completion / n_chunks

    report = {
        "timestamp": datetime.now().isoformat(),
        "pilot_chunks": len(sampled),
        "subjects_filter": subjects,
        "workers": workers,
        "total_corpus_chunks": total_corpus,
        "max_triples_per_chunk": max_triples,
        "min_confidence": min_confidence,
        "error_chunks": error_count,
        "extracted_triples_raw": len(all_triples),
        "avg_triples_per_chunk": round(len(all_triples) / n_chunks, 2),
        "kg_growth": {
            "base_entities": base_entities,
            "merged_entities": merged_kg.entity_count(),
            "new_entities": merged_kg.entity_count() - base_entities,
            "base_relations": base_relations,
            "merged_relations": merged_kg.relation_count(),
            "new_relations": merged_kg.relation_count() - base_relations,
        },
        "tokens": {
            "pilot_prompt_tokens": total_prompt,
            "pilot_completion_tokens": total_completion,
            "pilot_total_tokens": total_prompt + total_completion,
            "avg_prompt_per_chunk": round(avg_prompt, 1),
            "avg_completion_per_chunk": round(avg_completion, 1),
            "projected_full_corpus_prompt_tokens": int(avg_prompt * total_corpus),
            "projected_full_corpus_completion_tokens": int(avg_completion * total_corpus),
            "avg_latency_ms": round(total_latency_ms / n_chunks, 1),
        },
        "per_subject_triples": dict(sorted(per_subject_triples.items())),
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Export 20-triple random sample for manual precision audit
    rng = random.Random(seed)
    audit_sample = rng.sample(all_triples, min(20, len(all_triples)))
    audit_rows = [
        {
            "idx": idx,
            "head": t.head,
            "relation": t.relation,
            "tail": t.tail,
            "confidence": t.confidence,
            "subject": t.subject,
            "evidence_chunk_id": t.evidence_chunk_id,
            "chunk_text": chunk_text_map.get(t.evidence_chunk_id, ""),
            "human_verdict": None,  # Fill true / false during audit
            "note": "",
        }
        for idx, t in enumerate(audit_sample, start=1)
    ]
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_rows, f, ensure_ascii=False, indent=2)

    print(f"\n=== KG Extraction Pilot Summary ({tag}) ===")
    print(f"Extracted triples: {len(all_triples)} ({report['avg_triples_per_chunk']}/chunk) | errors: {error_count}")
    print(
        f"KG entities: {base_entities} -> {merged_kg.entity_count()} (+{report['kg_growth']['new_entities']}) | "
        f"relations: {base_relations} -> {merged_kg.relation_count()} (+{report['kg_growth']['new_relations']})"
    )
    print(
        f"Pilot tokens: prompt={total_prompt:,}, completion={total_completion:,} | "
        f"Projected full ({total_corpus} chunks): "
        f"prompt={report['tokens']['projected_full_corpus_prompt_tokens']:,}, "
        f"completion={report['tokens']['projected_full_corpus_completion_tokens']:,}"
    )
    print(f"Saved KG: {kg_output_path}\nSaved report: {report_path}\nSaved 20-triple audit: {audit_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KAG-Pro 自动抽图分层试点脚本")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-triples", type=int, default=5)
    parser.add_argument("--min-confidence", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subjects", nargs="*", default=None, help="仅抽取指定学科，如 math physics")
    parser.add_argument("--workers", type=int, default=1, help="并发抽取线程数")
    parser.add_argument("--tag", default=None, help="输出文件标签，默认按学科与规模自动生成")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    tag = args.tag or ("4subj" if args.subjects else f"{args.limit}chunk")
    run_pilot(
        limit=args.limit,
        max_triples=args.max_triples,
        min_confidence=args.min_confidence,
        seed=args.seed,
        subjects=args.subjects,
        workers=args.workers,
        tag=tag,
        resume=not args.no_resume,
    )
