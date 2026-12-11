"""Read-only audit of `subject` metadata in the Chroma textbook collection.

Motivation: audit item #13 of `kg_pilot_4subj_audit.json` is a 政治/法治 chunk
(`gen_hig_pol_12.txt`) carrying `subject="physics"`. Before rebuilding the vector
store we need to know how widespread the mislabeling is.

Checks per source file:
1. subject consistency across that file's chunks (a file should be single-subject);
2. filename code vs subject (`gen_hig_pol_*` should not be physics);
3. keyword-vote subject vs labeled subject (a cheap content sanity check).

This script never writes to Chroma; it only reads and dumps a report.
"""

import argparse
import collections
import json
from pathlib import Path

import chromadb

# Filename code -> expected subject. Files that carry no subject code are skipped in check 2.
_FILENAME_CODES = {
    "math": "math",
    "phy": "physics",
    "che": "chemistry",
    "bio": "biology",
    "his": "history",
    "geo": "geography",
    "chi": "chinese",
    "eng": "english",
    "pol": "general",
}

# Strong keywords per subject for content voting. Deliberately narrow: only phrases that
# almost never appear in another subject's textbook, so the vote has usable precision.
_SUBJECT_KEYWORDS = {
    "math": ["方程", "函数", "不等式", "概率", "向量", "导数", "圆周率", "三角函数", "数列", "分数", "小数"],
    "physics": ["电流", "电压", "电阻", "压强", "加速度", "透镜", "折射", "机械能", "浮力", "磁场", "摩擦力"],
    "chemistry": ["化学式", "溶液", "氧化", "原子", "离子", "酸碱", "摩尔", "化合价", "化学反应"],
    "biology": ["细胞", "遗传", "生态", "光合作用", "呼吸作用", "基因", "病毒", "种群", "染色体"],
    "history": ["朝代", "革命", "皇帝", "王朝", "史料", "鸦片战争", "辛亥革命", "封建"],
    "geography": ["气候", "地形", "季风", "经纬", "洋流", "板块", "人口迁移", "等高线"],
    "chinese": ["修辞", "古诗", "文言", "字音", "病句", "阅读理解", "议论文", "文言文"],
    "english": ["英语", "单词", "语法", "时态", "从句", "listening", "grammar", "vocabulary"],
    "general": ["依法治国", "宪法", "人民代表大会", "法治", "道德与法治", "社会主义核心价值观"],
}

# Vote needs a clear margin over the labeled subject before we call it a content mismatch.
_VOTE_MIN_HITS = 3
_VOTE_RATIO = 2.0


def _filename_subject(source: str) -> str | None:
    stem = Path(source).stem.lower()
    for token in stem.replace("-", "_").split("_"):
        if token in _FILENAME_CODES:
            return _FILENAME_CODES[token]
    return None


def _keyword_vote(text: str, labeled: str | None = None) -> tuple[str | None, dict[str, int]]:
    counts = {subj: sum(text.count(kw) for kw in kws) for subj, kws in _SUBJECT_KEYWORDS.items()}
    best, hits = max(counts.items(), key=lambda kv: kv[1])
    if hits < _VOTE_MIN_HITS:
        return None, counts
    if labeled and counts.get(labeled, 0) * _VOTE_RATIO > hits:
        return None, counts  # labeled subject is competitive; do not flag
    return best, counts


def audit(collection_name: str, persist_dir: str, max_chars: int = 1500) -> dict:
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    data = collection.get(include=["metadatas", "documents"])
    metadatas, documents = data["metadatas"], data["documents"]

    per_file: dict[str, list[dict]] = collections.defaultdict(list)
    for md, doc in zip(metadatas, documents):
        per_file[md.get("source") or "<unknown>"].append({"md": md, "doc": doc or ""})

    files = []
    for source, items in sorted(per_file.items()):
        subjects = collections.Counter(i["md"].get("subject") for i in items)
        labeled = subjects.most_common(1)[0][0]
        merged_text = "\n".join(i["doc"] for i in items)[:max_chars]
        voted, counts = _keyword_vote(merged_text, labeled)
        filename_subject = _filename_subject(source)
        files.append(
            {
                "source": source,
                "chunks": len(items),
                "chars": sum(len(i["doc"]) for i in items),
                "subjects_seen": dict(subjects),
                "labeled_subject": labeled,
                "filename_subject": filename_subject,
                "keyword_vote": voted,
                "keyword_hits": counts,
                "mixed_subject_file": len(subjects) > 1,
                "filename_mismatch": bool(filename_subject and filename_subject != labeled),
                "content_mismatch": bool(voted and voted != labeled),
            }
        )

    return {
        "collection": collection_name,
        "total_chunks": len(metadatas),
        "total_files": len(files),
        "subject_chunk_totals": dict(collections.Counter(md.get("subject") for md in metadatas)),
        "files_with_mixed_subject": [f["source"] for f in files if f["mixed_subject_file"]],
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit textbook `subject` metadata (read-only).")
    parser.add_argument("--collection", default="kagpro_education")
    parser.add_argument("--persist-dir", default="data/chroma_db")
    parser.add_argument("--output", default="benchmarks/results/subject_metadata_audit.json")
    args = parser.parse_args()

    report = audit(args.collection, args.persist_dir)

    filename_bad = [f for f in report["files"] if f["filename_mismatch"]]
    content_bad = [f for f in report["files"] if f["content_mismatch"]]

    print(f"chunks={report['total_chunks']} files={report['total_files']}")
    print(f"subject chunk totals: {report['subject_chunk_totals']}")
    print(f"files with mixed subjects inside one file: {len(report['files_with_mixed_subject'])}")
    print(f"filename-vs-label mismatched files: {len(filename_bad)}")
    for f in filename_bad:
        print(
            f"  {f['source']}: label={f['labeled_subject']} "
            f"(filename says {f['filename_subject']}, {f['chunks']} chunks)"
        )
    print(f"content-vs-label mismatched files: {len(content_bad)}")
    for f in sorted(content_bad, key=lambda x: -x["chunks"])[:25]:
        print(
            f"  {f['source']}: label={f['labeled_subject']} -> keyword vote={f['keyword_vote']} "
            f"({f['chunks']} chunks, {f['chars']} chars)"
        )

    report["summary"] = {
        "filename_mismatch_files": len(filename_bad),
        "content_mismatch_files": len(content_bad),
        "mixed_subject_files": len(report["files_with_mixed_subject"]),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved audit report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
