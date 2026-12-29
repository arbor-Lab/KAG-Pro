#!/usr/bin/env python3
"""Deterministic audit & curriculum coverage gap analysis for the handwritten K-12 KG.

Zero LLM API calls. Read-only against ChromaDB and all frozen benchmark datasets.
Outputs:
1. Structural audit JSON (subject/stage distribution, isolated nodes, connected components,
   average degree, prerequisite cycles, related_to ratio, duplicate names, alias coverage,
   eval seed-entity hit rate).
2. Coverage gap analysis JSON (curriculum_standards.txt concepts missing from the KG,
   ranked by live 2,606-chunk corpus frequency + textbook chapter titles + eval mentions).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from datetime import datetime
from pathlib import Path

import chromadb
import networkx as nx

from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.graph import KnowledgeGraph
from kag_pro.kg.kg_retriever import KGRetriever

_GENERIC_STOPWORDS = frozenset(
    {
        "问题", "应用", "定义", "计算", "运算", "认识", "分类", "特征", "性质", "方法",
        "规律", "关系", "变化", "作用", "意义", "条件", "过程", "组成", "结构", "实验",
        "概念", "研究", "发展", "保护", "利用", "运动", "材料", "能源", "环境", "人口",
        "交通", "文化", "社会", "生活", "人类", "中国", "世界", "自然", "科学", "技术",
        "工程", "健康", "安全", "原理", "公式", "图形", "测量", "位置", "数据", "分析",
        "描述", "整理", "收集", "估计", "表示", "判断", "比较", "转化", "分解", "合成",
        "书写", "规范", "表达", "交流", "学习", "活动", "探究", "复习", "基础", "初步",
        "简单", "常见", "主要", "基本", "一般", "特殊", "综合", "必要", "充分", "系统",
        "成分", "长度", "资源", "动物", "数字", "组织", "循环", "化合", "乘法", "加法",
        "频率", "角度", "颜色", "食物", "天气", "固体", "液体", "气体",
    }
)


def _infer_legacy_subject(eid: str, entity: dict) -> str:
    meta_subj = (entity.get("metadata") or {}).get("subject")
    if meta_subj:
        return str(meta_subj)
    prefix = eid.split("_", 1)[0]
    if prefix in {"math", "phys", "chem", "bio", "geo", "his", "chn", "eng"}:
        return {
            "math": "math",
            "phys": "physics",
            "chem": "chemistry",
            "bio": "biology",
            "geo": "geography",
            "his": "history",
            "chn": "chinese",
            "eng": "english",
        }[prefix]
    if eid.startswith("high_"):
        return "general"
    # Fallback heuristics for legacy elem_/mid_ IDs without subject metadata
    name = entity.get("name", "")
    if any(k in eid for k in ("pinyin", "literacy", "reading", "writing", "poetry")) and "english" not in eid:
        return "chinese"
    if any(k in eid for k in ("alphabet", "vocabulary", "dialogue", "english")):
        return "english"
    if any(k in eid for k in ("force", "pressure", "buoyancy", "machine", "work_power", "internal_energy", "ohm", "electric", "physics")):
        return "physics"
    if any(k in eid for k in ("chemical", "oxygen", "water", "carbon", "metal", "acids", "chemistry")):
        return "chemistry"
    if any(k in eid for k in ("cell", "photosynthesis", "respiration", "digestion", "circulation", "nervous", "biology")):
        return "biology"
    if any(k in eid for k in ("earth", "climate", "china_topography", "china_climate", "china_agriculture", "geography")):
        return "geography"
    if any(k in eid for k in ("xia_shang", "qin_han", "sui_tang", "song_yuan", "ming_qing", "modern_history")):
        return "history"
    if any(k in eid for k in ("morality", "rule_of_law", "national_conditions", "reform_opening")):
        return "general"
    if name:
        return "math"
    return "unknown"


def audit_kg(
    kg: KnowledgeGraph,
    eval_path: str = "benchmarks/datasets/k12_eval_v2.jsonl",
) -> dict:
    """Compute complete structural and eval-linking audit of a KnowledgeGraph."""
    ents = kg._entities
    rels = kg._relations
    g = kg.to_networkx()
    comps = list(nx.connected_components(g)) if ents else []
    degrees = [d for _, d in g.degree()] or [0]
    isolated = sorted(eid for eid, d in g.degree() if d == 0)
    rel_counts = collections.Counter(r for _, r, _ in rels)
    total_rels = max(len(rels), 1)

    prereq_g = nx.DiGraph([(s, t) for s, r, t in rels if r == "prerequisite"])
    prereq_cycles = list(nx.simple_cycles(prereq_g))

    by_name: dict[str, list[dict]] = collections.defaultdict(list)
    subject_counts = collections.Counter()
    meta_subject_present = 0
    meta_stage_present = 0
    alias_entities = 0
    total_aliases = 0

    for eid, e in ents.items():
        meta = e.get("metadata") or {}
        if meta.get("subject"):
            meta_subject_present += 1
        if meta.get("stage"):
            meta_stage_present += 1
        aliases = meta.get("aliases") or []
        if aliases:
            alias_entities += 1
            total_aliases += len(aliases)
        subject_counts[_infer_legacy_subject(eid, e)] += 1
        by_name[e["name"]].append({"id": eid, "type": e["type"], "degree": g.degree(eid)})

    duplicate_names = {name: items for name, items in sorted(by_name.items()) if len(items) > 1}

    # Eval linking coverage (100 answerable items)
    eval_items = [
        json.loads(line)
        for line in Path(eval_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [x for x in eval_items if not x.get("is_unanswerable", False)]
    retriever = KGRetriever(kg=kg, vector_store=None, use_ppr=True)
    per_subj: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    zero_seed_questions: list[dict] = []
    for item in answerable:
        seeds = retriever._find_entities(item["question"])
        subj = item["subject"]
        per_subj[subj][1] += 1
        if seeds:
            per_subj[subj][0] += 1
        else:
            zero_seed_questions.append(
                {
                    "id": item["id"],
                    "subject": subj,
                    "question": item["question"],
                    "expected_keywords": item.get("expected_keywords", []),
                }
            )

    return {
        "timestamp": datetime.now().isoformat(),
        "llm_calls": 0,
        "summary": {
            "entities": len(ents),
            "relations": len(rels),
            "components": len(comps),
            "largest_component": max((len(c) for c in comps), default=0),
            "isolated_nodes_count": len(isolated),
            "avg_degree": round(sum(degrees) / len(degrees), 3),
            "relation_counts": dict(rel_counts),
            "related_to_ratio": round(rel_counts.get("related_to", 0) / total_rels, 4),
            "prerequisite_ratio": round(rel_counts.get("prerequisite", 0) / total_rels, 4),
            "prerequisite_cycles": len(prereq_cycles),
            "duplicate_name_groups": len(duplicate_names),
            "entities_with_aliases": alias_entities,
            "total_aliases": total_aliases,
            "entities_with_subject_meta": meta_subject_present,
            "entities_with_stage_meta": meta_stage_present,
            "eval_seed_hit_count": len(answerable) - len(zero_seed_questions),
            "eval_seed_total": len(answerable),
            "eval_seed_hit_rate": round((len(answerable) - len(zero_seed_questions)) / max(len(answerable), 1), 4),
        },
        "subject_distribution": dict(sorted(subject_counts.items())),
        "type_distribution": dict(collections.Counter(e["type"] for e in ents.values())),
        "isolated_nodes": [{"id": eid, "name": ents[eid]["name"], "type": ents[eid]["type"]} for eid in isolated],
        "duplicate_names": duplicate_names,
        "prerequisite_cycles_detail": [[ents[n]["name"] for n in cyc] for cyc in prereq_cycles],
        "eval_seed_coverage_by_subject": {
            s: {"hits": h, "total": tot, "rate": round(h / max(tot, 1), 4)}
            for s, (h, tot) in sorted(per_subj.items())
        },
        "eval_zero_seed_questions": zero_seed_questions,
    }


def parse_curriculum_concepts(curriculum_path: str = "src/kag_pro/data/curriculum_standards.txt") -> dict[str, dict]:
    """Deterministically parse curriculum concepts from curriculum_standards.txt."""
    text = Path(curriculum_path).read_text(encoding="utf-8")
    concepts: dict[str, dict] = collections.OrderedDict()
    cur_stage = ""
    cur_subj = ""
    in_mistake = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("="):
            continue
        if line.startswith("一、小学"):
            cur_stage, in_mistake = "primary", False
            continue
        if line.startswith("二、初中"):
            cur_stage, in_mistake = "middle", False
            continue
        if line.startswith("三、高中"):
            cur_stage, in_mistake = "high", False
            continue
        if line.startswith("[") and line.endswith("]"):
            cur_subj, in_mistake = line[1:-1], False
            continue
        if "常见错误类型" in line:
            in_mistake = True
            continue
        if in_mistake:
            continue

        tokens: list[str] = []
        m = re.match(r"^([^:：()（）]+)(?:\(([^()]+)\))?$", line)
        if m:
            main = m.group(1).strip()
            if 2 <= len(main) <= 12:
                tokens.append(main)
            if m.group(2):
                for sub in m.group(2).split("/"):
                    sub = re.sub(r"[=<>a-zA-Z0-9₀₁₂₃₄₅₆₇₈₉²½ρ+-]+$", "", sub.strip()).strip()
                    if 2 <= len(sub) <= 12:
                        tokens.append(sub)
        elif "/" in line and not line.endswith(":"):
            for sub in line.split("/"):
                sub = sub.strip()
                if 2 <= len(sub) <= 12:
                    tokens.append(sub)

        for tok in tokens:
            if tok in _GENERIC_STOPWORDS:
                continue
            if tok not in concepts:
                concepts[tok] = {"concept": tok, "stage": cur_stage, "curriculum_subject": cur_subj}
    return concepts


def analyze_coverage_gaps(
    kg: KnowledgeGraph,
    persist_dir: str = "data/chroma_db",
    collection_name: str = "kagpro_education",
    curriculum_path: str = "src/kag_pro/data/curriculum_standards.txt",
    eval_path: str = "benchmarks/datasets/k12_eval_v2.jsonl",
) -> dict:
    """Rank missing curriculum concepts by live 2,606-chunk frequency, chapter titles, and eval mentions."""
    existing_surfaces: set[str] = set()
    for ent in kg._entities.values():
        existing_surfaces.add(ent["name"].lower())
        for alias in (ent.get("metadata") or {}).get("aliases") or []:
            existing_surfaces.add(alias.lower())

    concepts = parse_curriculum_concepts(curriculum_path)
    missing = {k: v for k, v in concepts.items() if k.lower() not in existing_surfaces}

    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_collection(collection_name)
    data = col.get(include=["documents", "metadatas"])
    docs, metas = data["documents"], data["metadatas"]

    seen_src: set[str] = set()
    file_titles: list[tuple[str, str, str, str]] = []
    for doc, md in zip(docs, metas):
        src = md.get("source", "")
        if src not in seen_src:
            seen_src.add(src)
            first = (doc or "").splitlines()[0].strip() if doc else ""
            topic = first.split(" - ", 1)[1].strip() if " - " in first else first
            file_titles.append((src, str(md.get("stage") or ""), str(md.get("subject") or ""), topic))

    eval_items = [
        json.loads(line)
        for line in Path(eval_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_ans = [x for x in eval_items if not x.get("is_unanswerable", False)]
    eval_qs = [x["question"] for x in eval_ans]
    eval_kws = [" ".join(x.get("expected_keywords") or []) for x in eval_ans]

    ranked: list[dict] = []
    for tok, info in missing.items():
        chunk_freq = sum(1 for d in docs if tok in (d or ""))
        title_freq = sum(1 for _, _, _, t in file_titles if tok in t)
        eval_q_freq = sum(1 for q in eval_qs if tok in q)
        eval_kw_freq = sum(1 for kw in eval_kws if tok in kw)
        if chunk_freq == 0 and title_freq == 0 and eval_q_freq == 0:
            continue
        ranked.append(
            {
                "concept": tok,
                "stage": info["stage"],
                "curriculum_subject": info["curriculum_subject"],
                "corpus_chunk_freq": chunk_freq,
                "textbook_title_freq": title_freq,
                "eval_question_freq": eval_q_freq,
                "eval_keyword_freq": eval_kw_freq,
            }
        )

    ranked.sort(key=lambda r: (-r["corpus_chunk_freq"], -r["textbook_title_freq"], -r["eval_question_freq"]))

    uncovered_chapters = [
        {"source": src, "stage": stg, "subject": subj, "title": topic}
        for src, stg, subj, topic in sorted(file_titles)
        if not any(surf in topic.lower() for surf in existing_surfaces if len(surf) >= 2)
    ]

    return {
        "timestamp": datetime.now().isoformat(),
        "llm_calls": 0,
        "corpus_chunks": len(docs),
        "textbook_files": len(file_titles),
        "curriculum_concepts_parsed": len(concepts),
        "missing_curriculum_concepts_with_hits": len(ranked),
        "uncovered_textbook_chapters_count": len(uncovered_chapters),
        "uncovered_chapters_by_subject": dict(collections.Counter(x["subject"] for x in uncovered_chapters)),
        "top_missing_candidates": ranked[:80],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic audit & gap analysis for the handwritten KG.")
    parser.add_argument("--kg", default=None, help="Optional KG JSON path (default: EntityExtractor.build_default_kg())")
    parser.add_argument("--audit-out", default="benchmarks/results/kg_handwritten_audit.json")
    parser.add_argument("--gap-out", default="benchmarks/results/kg_handwritten_gap_analysis.json")
    parser.add_argument("--skip-gap", action="store_true")
    args = parser.parse_args()

    kg = KnowledgeGraph.load(args.kg) if args.kg else EntityExtractor.build_default_kg()
    audit_report = audit_kg(kg)
    audit_path = Path(args.audit_out)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = audit_report["summary"]
    print(
        f"[Audit] entities={s['entities']} relations={s['relations']} comps={s['components']} "
        f"largest={s['largest_component']} isolated={s['isolated_nodes_count']} avg_deg={s['avg_degree']} "
        f"related_to={s['related_to_ratio']*100:.1f}% prereq_cycles={s['prerequisite_cycles']} "
        f"dup_names={s['duplicate_name_groups']} aliases={s['entities_with_aliases']}/{s['entities']} "
        f"eval_seeds={s['eval_seed_hit_count']}/{s['eval_seed_total']}"
    )
    print(f"Saved audit: {audit_path}")

    if not args.skip_gap:
        gap_report = analyze_coverage_gaps(kg)
        gap_path = Path(args.gap_out)
        gap_path.parent.mkdir(parents=True, exist_ok=True)
        gap_path.write_text(json.dumps(gap_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[Gap] missing_curriculum_candidates={gap_report['missing_curriculum_concepts_with_hits']} "
            f"uncovered_chapters={gap_report['uncovered_textbook_chapters_count']}/{gap_report['textbook_files']}"
        )
        print(f"Saved gap analysis: {gap_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
