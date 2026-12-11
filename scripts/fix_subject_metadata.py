#!/usr/bin/env python
"""修正教材 chunk 的 `subject` 元数据并重建干净索引（冻结代码前的数据治理）。

背景：`DocumentLoader._GEN_SUBJECT_CODES` 缺 `pol`/`chi`/`eng`/`sci` 映射，
`gen_*_pol_*` 等 36 篇教材退化到正文单字关键词匹配（"力""热""光"），
被误标成 physics/history/math 等，审计出 174 条错标（6.6%）。

两种模式：
    --mode rebuild（默认）  清空集合，按修正后的 loader 规则重新切分并写入，
                            同时验证 chunk id 的确定性（重建后条数不应增长）。
    --mode update          只就地更新 metadata（不重新 embedding），适合小修。

用法::

    python scripts/fix_subject_metadata.py --mode rebuild
    python scripts/audit_subject_metadata.py   # 复查，filename_mismatch 应为 0
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import chromadb

from kag_pro.core.loader import DocumentLoader
from kag_pro.core.splitter import ChineseTextSplitter
from kag_pro.core.vector_store import VectorStore

DEFAULT_TEXTBOOKS = "src/kag_pro/data/textbooks"
COLLECTION = "kagpro_education"


def _expected_subject(source: str, text: str = "") -> str:
    return DocumentLoader._infer_subject(Path(source).name, text)


def update_in_place(persist_dir: str) -> dict:
    """按文件重算 subject，只更新有变化的 chunk。"""
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(COLLECTION)
    data = collection.get(include=["metadatas", "documents"])
    ids, metas, docs = data["ids"], data["metadatas"], data["documents"]

    per_file_text: dict[str, str] = collections.defaultdict(str)
    for md, doc in zip(metas, docs):
        src = md.get("source", "")
        if len(per_file_text[src]) < 300:
            per_file_text[src] += (doc or "")[:300]

    fixed = collections.Counter()
    new_ids, new_metas = [], []
    for chunk_id, md in zip(ids, metas):
        src = md.get("source", "")
        expected = _expected_subject(src, per_file_text[src])
        current = md.get("subject")
        if expected != current:
            fixed[f"{current}->{expected}"] += 1
            md = {**md, "subject": expected}
            new_ids.append(chunk_id)
            new_metas.append(md)

    if new_ids:
        collection.update(ids=new_ids, metadatas=new_metas)
    return {"mode": "update", "updated": len(new_ids), "transitions": dict(fixed)}


def rebuild(persist_dir: str, textbooks_dir: str) -> dict:
    """清空集合后按修正规则重建，验证条数幂等。"""
    store = VectorStore(persist_dir=persist_dir)
    before = store.count()
    store.clear()
    docs = DocumentLoader(textbooks_dir).load()
    chunks = ChineseTextSplitter().split(docs)
    store.add_documents(chunks)
    after = store.count()
    subjects = collections.Counter(c.metadata.get("subject") for c in chunks)
    return {
        "mode": "rebuild",
        "before": before,
        "chunks": len(chunks),
        "after": after,
        "subject_totals": dict(subjects),
        "idempotent": after == len(chunks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="修正 subject 元数据并重建索引")
    parser.add_argument("--mode", choices=["rebuild", "update"], default="rebuild")
    parser.add_argument("--persist-dir", default="data/chroma_db")
    parser.add_argument("--textbooks", default=DEFAULT_TEXTBOOKS)
    parser.add_argument("--output", default="benchmarks/results/subject_metadata_fix.json")
    args = parser.parse_args()

    if args.mode == "rebuild":
        result = rebuild(args.persist_dir, args.textbooks)
    else:
        result = update_in_place(args.persist_dir)

    import json

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved fix report: {out}")
    return 0 if result.get("idempotent", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
