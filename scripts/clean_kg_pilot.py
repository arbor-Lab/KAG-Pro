#!/usr/bin/env python3
"""Deterministic stop-bleeding cleanup pipeline for the 4-subject KG pilot.

Zero LLM API calls. Read-only against frozen baseline artifacts (`data/kg_pilot_4subj.json`,
`benchmarks/results/kg_pilot_4subj_checkpoint.jsonl`, and `data/chroma_db`).

Pipeline stages:
1. Subject pollution purge & evidence_chunk_id alignment:
   - Maps all 1,394 pilot checkpoint chunks to live ChromaDB IDs via MD5 prefix.
   - Recomputes canonical subject using `infer_subject_with_rule` (file/title/keyword rules).
   - Drops triples from non-4-subject polluted chunks (政治/语文/英语/科学综合).
   - Relabels within-4-subject mislabeled chunks (e.g., chemistry/physics swaps).
   - Rewrites stale `<md5>_<batch_idx>` evidence_chunk_ids to live ChromaDB IDs.
2. Entity name normalization & safe guarded deduplication:
   - Deterministic normalization (full-width->half-width, spaces/hyphens, 图象->图像,
     座标->坐标, particles 的/之, exact normalized match into curated base KG).
   - Guarded within-subject local BGE clustering (`BAAI/bge-large-zh-v1.5`, zero API) with
     formula, negation-prefix, antonym/modifier contrast, numeral, and length-diff guards.
3. Prerequisite direction & cycle repair (guaranteed acyclic prerequisite subgraph):
   - Demotes method/action/mistake heads (e.g. 画示意图 -> 火车过桥问题) to `related_to`.
   - Reverses derived-attribute inversions (e.g. 二元一次方程组的解 -> 二元一次方程组).
   - Breaks all bidirectional prerequisite pairs and remaining directed cycles deterministically.
4. `related_to` redundancy & low-quality pruning (produces two saved variants):
   - `cleaned_v1`: drops `related_to` redundant with stronger relations (`prerequisite`/`contains`),
     deduplicates bidirectional `related_to`, removes self-loops/duplicate edges, prunes dead
     degree-0 auto entities.
   - `cleaned_v2`: on top of `v1`, drops low-confidence (`<0.90`) `related_to` edges and isolated
     2-node `related_to`-only fragments, then prunes any newly orphaned auto entities.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import chromadb
import networkx as nx
import numpy as np

# Allow running both as `python scripts/clean_kg_pilot.py` and via pytest import
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from audit_and_fix_subject_labels import PILOT_SUBJECTS, _title_line, infer_subject_with_rule  # noqa: E402

from kag_pro.kg.extractor import EntityExtractor  # noqa: E402
from kag_pro.kg.graph import KnowledgeGraph  # noqa: E402
from kag_pro.kg.structured_extractor import ExtractedTriple, merge_triples_into_kg  # noqa: E402

DEFAULT_MODEL = "BAAI/bge-large-zh-v1.5"

_SUB_SUP_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
_FULLWIDTH_MAP = str.maketrans(
    {
        "（": "(",
        "）": ")",
        "＋": "+",
        "－": "-",
        "＝": "=",
        "，": ",",
        "：": ":",
        "；": ";",
        "　": " ",
    }
)
_TYPO_MAP = str.maketrans({"象": "像"})
_PARTICLES = str.maketrans("", "", "的之")
_NUMERAL_GE_RE = re.compile(r"([一二两三四五六七八九十])个")
_SEPARATOR_RE = re.compile(r"[\s\-—–·•_《》“”\"']+")
_FORMULA_CHARS = set("=+÷×√^_<>≤≥∈∉∪∩")
_NUMERALS = "一二三四五六七八九十零百千万两0123456789"
_NEGATION_TOKENS = ("非", "不", "无", "未", "反")

_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ("显", "隐"),
    ("向上", "向下"),
    ("上升", "下降"),
    ("增大", "减小"),
    ("极大", "极小"),
    ("阳极", "阴极"),
    ("正", "负"),
    ("吸热", "放热"),
    ("氧化", "还原"),
    ("加法", "减法"),
    ("乘法", "除法"),
    ("平行", "垂直"),
    ("实数", "虚数"),
    ("匀速", "匀变速"),
    ("匀速", "匀加速"),
    ("匀速", "匀减速"),
    ("匀加速", "匀减速"),
    ("加速", "减速"),
    ("入射", "反射"),
    ("反射", "折射"),
    ("串联", "并联"),
    ("有氧", "无氧"),
    ("光合", "呼吸"),
    ("真核", "原核"),
    ("单细胞", "多细胞"),
    ("导体", "绝缘体"),
    ("导体", "半导体"),
    ("饱和", "不饱和"),
    ("酸性", "碱性"),
    ("强酸", "弱酸"),
    ("强碱", "弱碱"),
    ("盐酸", "硫酸"),
    ("硝酸", "硫酸"),
    ("盐酸", "硝酸"),
    ("氧化物", "氢氧化物"),
    ("周长", "面积"),
    ("面积", "表面积"),
    ("面积", "体积"),
    ("质数", "合数"),
    ("奇数", "偶数"),
    ("最大", "最小"),
    ("公因数", "公倍数"),
    ("真分数", "假分数"),
    ("同分母", "异分母"),
    ("一次", "二次"),
    ("一元", "二元"),
    ("金属", "非金属"),
    ("完全", "不完全"),
    ("都栽", "都不栽"),
    ("纯电阻", "非纯电阻"),
    ("特异性", "非特异性"),
    ("整倍数", "非整倍数"),
    ("分子", "分母"),
    ("横轴", "纵轴"),
    ("经线", "纬线"),
    ("空心", "实心"),
    ("亚铁", "铁"),
    ("电功率", "电功"),
    ("基因型", "基因"),
    ("对应角", "对角"),
    ("小数", "整数"),
    ("正弦型", "正弦"),
    ("加", "减"),
    ("东", "西"),
    ("南", "北"),
    ("内", "外"),
    ("前", "后"),
    ("左", "右"),
)

_GENERIC_HEAD_SUFFIXES = (
    "函数",
    "方程",
    "不等式",
    "运动",
    "反应",
    "定律",
    "定理",
    "公式",
    "电路",
    "问题",
    "数",
)

_METHOD_HEAD_PREFIXES = (
    "画",
    "用",
    "通过",
    "利用",
    "列举法",
    "列方程",
    "验证",
    "区分",
    "记住",
    "检查",
    "忽略",
    "混淆",
    "误认为",
)

_DERIVED_ATTR_SUFFIXES = (
    "的解",
    "判定定理",
    "的性质",
    "的图像",
    "的图象",
    "的应用",
    "的公式",
    "的解法",
    "的计算",
    "的证明",
    "的推导",
)

_COMPOUND_TARGET_SUFFIXES = (
    "公式",
    "定律",
    "定理",
    "方程",
    "方程组",
    "判定",
    "应用",
    "计算",
    "问题",
    "坐标",
    "性质",
    "图像",
)

_ELEMENTARY_MARKERS = ("同分母", "总", "基本", "定义", "基础", "配方法", "自发")
_DERIVED_MARKERS = ("异分母", "平均", "一般", "复合", "原电池")


def canonical_surface_key(name: str) -> str:
    """Deterministic canonical key for exact-equivalent Chinese/math entity surfaces."""
    s = (name or "").strip().translate(_FULLWIDTH_MAP).translate(_SUB_SUP_MAP)
    s = s.replace("图象", "图像").replace("座标", "坐标")
    s = _NUMERAL_GE_RE.sub(r"\1", s)
    s = _SEPARATOR_RE.sub("", s)
    s = s.translate(_PARTICLES)
    return s.lower()


def _numeral_signature(name: str) -> str:
    return "".join(ch for ch in name if ch in _NUMERALS)


def is_safe_entity_merge(a: str, b: str, similarity: float | None = None) -> tuple[bool, str]:
    """Strict identity guard preventing antonym, negation, formula, and subtype false merges."""
    ka, kb = canonical_surface_key(a), canonical_surface_key(b)
    if not ka or not kb:
        return False, "empty"
    if ka == kb:
        return True, "exact_normalized"

    # Never fuzzy-merge formulas/equations or very short strings
    if any(ch in _FORMULA_CHARS for ch in a) or any(ch in _FORMULA_CHARS for ch in b):
        return False, "formula_guard"
    if min(len(ka), len(kb)) < 3:
        return False, "too_short"

    # Negation token asymmetry (blocks 纯电阻/非纯电阻, 特异性/非特异性, 完全/不完全, etc.)
    for neg in _NEGATION_TOKENS:
        if (neg in ka) != (neg in kb):
            return False, f"negation_guard:{neg}"

    # "比" vs "比例" guard
    if ("比例" in ka) != ("比例" in kb):
        return False, "contrast_guard:比/比例"

    # Explicit antonym / domain contrast pairs
    for left, right in _CONTRAST_PAIRS:
        if (left in ka) != (left in kb) or (right in ka) != (right in kb):
            return False, f"contrast_guard:{left}/{right}"

    # Numeral sequence must match identically
    if _numeral_signature(ka) != _numeral_signature(kb):
        return False, "numeral_guard"

    # Prevent merging a qualified subtype into a generic parent (e.g. 幂函数单调性 vs 函数单调性)
    shorter, longer = (ka, kb) if len(ka) <= len(kb) else (kb, ka)
    if shorter in longer and len(longer) - len(shorter) >= 1:
        diff = longer.replace(shorter, "", 1)
        # Allow only trivial filler characters ("个", "式", "法" only if not domain-changing? No: block substantive modifiers!)
        if diff not in {"个", "的", "之", "数"}:
            return False, f"subtype_modifier_guard:{diff}"

    # Length delta & high character similarity
    if abs(len(ka) - len(kb)) > 2:
        return False, "length_diff_guard"

    ratio = difflib.SequenceMatcher(None, ka, kb).ratio()
    if ratio < 0.88:
        return False, f"lexical_ratio_guard:{ratio:.3f}"

    if similarity is not None and similarity < 0.90:
        return False, f"cosine_guard:{similarity:.4f}"

    return True, "guarded_semantic"


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _is_base_entity(eid: str) -> bool:
    return not eid.startswith("auto_")


def _mention_count(entity: dict) -> int:
    return len((entity.get("metadata") or {}).get("evidence_chunk_ids") or [])


def compute_graph_health(kg: KnowledgeGraph) -> dict:
    """Compute standardized structural health metrics for before/after comparison."""
    g = kg.to_networkx()
    n = g.number_of_nodes()
    comps = list(nx.connected_components(g)) if n else []
    degrees = [d for _, d in g.degree()] or [0]
    rel_counts = collections.Counter(r for _, r, _ in kg._relations)
    total_rels = max(len(kg._relations), 1)

    prereq_g = nx.DiGraph([(s, t) for s, r, t in kg._relations if r == "prerequisite"])
    prereq_cycles = list(nx.simple_cycles(prereq_g))

    pair_rels: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for s, r, t in kg._relations:
        pair_rels[(s, t)].append(r)

    redundant_related = sum(
        1
        for s, r, t in kg._relations
        if r == "related_to"
        and (
            any(x != "related_to" for x in pair_rels.get((s, t), []))
            or any(x != "related_to" for x in pair_rels.get((t, s), []))
        )
    )
    bidir_related = (
        sum(1 for s, r, t in kg._relations if r == "related_to" and "related_to" in pair_rels.get((t, s), [])) // 2
    )
    isolated_related_pairs = sum(
        1
        for s, r, t in kg._relations
        if r == "related_to" and g.has_node(s) and g.has_node(t) and g.degree(s) == 1 and g.degree(t) == 1
    )

    return {
        "entities": kg.entity_count(),
        "relations": kg.relation_count(),
        "components": len(comps),
        "largest_component": max((len(c) for c in comps), default=0),
        "isolated_nodes": sum(1 for c in comps if len(c) == 1),
        "avg_degree": round(sum(degrees) / len(degrees), 3),
        "relation_counts": dict(rel_counts),
        "related_to_ratio": round(rel_counts.get("related_to", 0) / total_rels, 4),
        "prerequisite_cycles": len(prereq_cycles),
        "redundant_related_to": redundant_related,
        "bidirectional_related_to_pairs": bidir_related,
        "isolated_2node_related_to_pairs": isolated_related_pairs,
    }


def _consolidate_entities(
    kg: KnowledgeGraph,
    edge_conf: dict[tuple[str, str, str], float],
    model_name: str = DEFAULT_MODEL,
    cosine_threshold: float = 0.90,
    use_embeddings: bool = True,
) -> tuple[KnowledgeGraph, dict[tuple[str, str, str], float], list[dict], dict]:
    """Merge exact-normalized duplicates and guarded within-subject semantic near-duplicates."""
    ids = list(kg._entities)
    base_ids = {eid for eid in ids if _is_base_entity(eid)}
    index_of = {eid: i for i, eid in enumerate(ids)}
    uf = _UnionFind(len(ids))

    # Track common_mistake targets so long mistake descriptions are never fuzzy-clustered
    mistake_targets = {t for _, r, t in kg._relations if r == "common_mistake"}

    # Step 2a: deterministic exact-normalized merge (auto -> base, and auto <-> auto within subject)
    base_by_key: dict[str, str] = {}
    for eid in ids:
        if eid not in base_ids:
            continue
        ent = kg._entities[eid]
        for surface in [ent["name"], *((ent.get("metadata") or {}).get("aliases") or [])]:
            k = canonical_surface_key(surface)
            if k:
                base_by_key.setdefault(k, eid)

    auto_by_subj_key: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    exact_pairs: list[tuple[str, str, str]] = []
    for eid in ids:
        if eid in base_ids:
            continue
        ent = kg._entities[eid]
        k = canonical_surface_key(ent["name"])
        if not k:
            continue
        if k in base_by_key:
            uf.union(index_of[base_by_key[k]], index_of[eid])
            exact_pairs.append((base_by_key[k], eid, "exact_norm_to_base"))
        else:
            subj = str((ent.get("metadata") or {}).get("subject") or "__unknown__")
            auto_by_subj_key[(subj, k)].append(eid)

    for group in auto_by_subj_key.values():
        if len(group) > 1:
            head = index_of[group[0]]
            for other in group[1:]:
                uf.union(head, index_of[other])
                exact_pairs.append((group[0], other, "exact_norm_within_subject"))

    # Step 2b: guarded within-subject semantic clustering with local BGE embeddings (zero LLM)
    sim_lookup: dict[tuple[str, str], float] = {}
    guard_blocks = collections.Counter()
    semantic_merges = 0

    if use_embeddings and len(ids) > 1:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, local_files_only=True)
        eligible_by_subj: dict[str, list[int]] = collections.defaultdict(list)
        for idx, eid in enumerate(ids):
            if eid in base_ids or eid in mistake_targets:
                continue
            ent = kg._entities[eid]
            if ent.get("type") == "common_mistake" or len(ent.get("name") or "") > 16:
                continue
            subj = str((ent.get("metadata") or {}).get("subject") or "__unknown__")
            eligible_by_subj[subj].append(idx)

        all_eligible = sorted({i for idxs in eligible_by_subj.values() for i in idxs})
        if all_eligible:
            emb_rows = model.encode(
                [kg._entities[ids[i]]["name"] for i in all_eligible],
                batch_size=256,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
            pos_map = {idx: pos for pos, idx in enumerate(all_eligible)}

            for group_idx in eligible_by_subj.values():
                if len(group_idx) < 2:
                    continue
                sub_emb = emb_rows[[pos_map[i] for i in group_idx]]
                mat = sub_emb @ sub_emb.T
                iu, ju = np.triu_indices(len(group_idx), k=1)
                sims = mat[iu, ju]
                keep = sims >= cosine_threshold
                for sim_val, gi, gj in zip(sims[keep], iu[keep], ju[keep]):
                    idx_a, idx_b = group_idx[gi], group_idx[gj]
                    if uf.find(idx_a) == uf.find(idx_b):
                        continue
                    na, nb = kg._entities[ids[idx_a]]["name"], kg._entities[ids[idx_b]]["name"]
                    ok, reason = is_safe_entity_merge(na, nb, similarity=float(sim_val))
                    if not ok:
                        guard_blocks[reason.split(":")[0]] += 1
                        continue
                    uf.union(idx_a, idx_b)
                    semantic_merges += 1
                    pair_key = (min(ids[idx_a], ids[idx_b]), max(ids[idx_a], ids[idx_b]))
                    sim_lookup[pair_key] = float(sim_val)

    # Materialize clusters
    clusters_map: dict[int, list[str]] = collections.defaultdict(list)
    for idx, eid in enumerate(ids):
        clusters_map[uf.find(idx)].append(eid)

    def _canon_rank(eid: str) -> tuple:
        ent = kg._entities[eid]
        return (
            0 if eid in base_ids else 1,
            -_mention_count(ent),
            len(ent.get("name") or ""),
            ent.get("name") or "",
        )

    id_map: dict[str, str] = {}
    merged = KnowledgeGraph()
    merge_records: list[dict] = []

    for cluster in clusters_map.values():
        if len(cluster) == 1:
            eid = cluster[0]
            ent = kg._entities[eid]
            id_map[eid] = eid
            merged.add_entity(eid, ent["name"], ent["type"], json.loads(json.dumps(ent.get("metadata") or {})))
            continue

        canon_id = min(cluster, key=_canon_rank)
        canon = kg._entities[canon_id]
        meta = json.loads(json.dumps(canon.get("metadata") or {}))
        aliases = list(meta.get("aliases") or [])
        evidence = list(meta.get("evidence_chunk_ids") or [])
        member_names: list[str] = []
        id_map[canon_id] = canon_id

        for eid in cluster:
            if eid == canon_id:
                continue
            other = kg._entities[eid]
            id_map[eid] = canon_id
            member_names.append(other["name"])
            for alias in [other["name"], *((other.get("metadata") or {}).get("aliases") or [])]:
                if alias and alias != canon["name"] and alias not in aliases:
                    aliases.append(alias)
            for cid in (other.get("metadata") or {}).get("evidence_chunk_ids") or []:
                if cid not in evidence:
                    evidence.append(cid)

        if aliases:
            meta["aliases"] = aliases
        if evidence:
            meta["evidence_chunk_ids"] = evidence
        meta["merged_from"] = member_names
        merged.add_entity(canon_id, canon["name"], canon["type"], meta)

        max_sim = max(
            (sim_lookup.get((min(canon_id, eid), max(canon_id, eid)), 1.0) for eid in cluster if eid != canon_id),
            default=1.0,
        )
        merge_records.append(
            {
                "canonical_id": canon_id,
                "canonical": canon["name"],
                "members": member_names,
                "subject": meta.get("subject"),
                "max_similarity": round(max_sim, 4),
                "evidence_count": len(evidence),
            }
        )

    new_edge_conf: dict[tuple[str, str, str], float] = {}
    dropped_self_loops = 0
    dropped_duplicates = 0
    for src, rel, tgt in kg._relations:
        s = id_map.get(src, src)
        t = id_map.get(tgt, tgt)
        if s == t:
            dropped_self_loops += 1
            continue
        key = (s, rel, t)
        conf = edge_conf.get((src, rel, tgt), 1.0)
        if key in new_edge_conf:
            dropped_duplicates += 1
            new_edge_conf[key] = max(new_edge_conf[key], conf)
            continue
        new_edge_conf[key] = conf
        merged.add_relation(s, rel, t)

    stats = {
        "clusters_merged": len(merge_records),
        "entities_collapsed": sum(len(r["members"]) for r in merge_records),
        "exact_norm_pairs": len(exact_pairs),
        "semantic_pairs": semantic_merges,
        "guard_blocks": dict(guard_blocks),
        "dropped_self_loops": dropped_self_loops,
        "dropped_duplicate_edges": dropped_duplicates,
    }
    return merged, new_edge_conf, merge_records, stats


def _direction_score(
    src_id: str,
    tgt_id: str,
    entities: dict[str, dict],
    edge_conf: dict[tuple[str, str, str], float],
    base_edges: set[tuple[str, str, str]],
) -> float:
    """Heuristic pedagogical score for `src_id --prerequisite--> tgt_id` (higher = more plausible)."""
    score = 0.0
    if (src_id, "prerequisite", tgt_id) in base_edges:
        score += 10.0
    score += edge_conf.get((src_id, "prerequisite", tgt_id), 0.85) * 2.0

    sn = entities[src_id]["name"]
    tn = entities[tgt_id]["name"]
    # Theorems/laws/formulas are prerequisites for solving tasks ("解三角形", "解方程")
    if sn.endswith(("定理", "定律", "公式")) and tn.startswith("解"):
        score += 2.5
    elif any(tn.endswith(suf) for suf in _COMPOUND_TARGET_SUFFIXES) and not any(
        sn.endswith(suf) for suf in _COMPOUND_TARGET_SUFFIXES
    ):
        score += 1.5
    if sn.endswith("对齐") and tn.endswith(("加法", "减法", "加减法")):
        score += 1.5
    if any(m in sn for m in _ELEMENTARY_MARKERS) and any(m in tn for m in _DERIVED_MARKERS):
        score += 1.5
    if any(m in sn for m in _ELEMENTARY_MARKERS) and not any(m in tn for m in _ELEMENTARY_MARKERS):
        score += 0.6
    # Prefer shorter foundational term -> longer specialized term when names share stem
    if len(sn) < len(tn) and (sn in tn):
        score += 0.8
    return score


def repair_prerequisite_edges(
    kg: KnowledgeGraph,
    edge_conf: dict[tuple[str, str, str], float],
    base_edges: set[tuple[str, str, str]],
) -> tuple[KnowledgeGraph, dict[tuple[str, str, str], float], list[dict]]:
    """Deterministically repair method heads, derived-attribute inversions, and prerequisite cycles."""
    entities = kg._entities
    rel_map: dict[tuple[str, str, str], float] = dict(edge_conf)
    repairs: list[dict] = []

    def _replace_edge(old_edge: tuple[str, str, str], new_edge: tuple[str, str, str] | None, reason: str) -> None:
        conf = rel_map.pop(old_edge, 0.85)
        s, r, t = old_edge
        record = {
            "before": {"source": entities[s]["name"], "relation": r, "target": entities[t]["name"]},
            "after": (
                {"source": entities[new_edge[0]]["name"], "relation": new_edge[1], "target": entities[new_edge[2]]["name"]}
                if new_edge
                else None
            ),
            "action": "demote_or_reverse" if new_edge else "drop",
            "reason": reason,
            "confidence": conf,
        }
        repairs.append(record)
        if new_edge and new_edge[0] != new_edge[2]:
            rel_map[new_edge] = max(rel_map.get(new_edge, 0.0), conf)

    # Pass 1: method/action heads & derived-attribute inversions (never modify curated base edges)
    for edge in list(rel_map):
        s, r, t = edge
        if r != "prerequisite" or edge in base_edges:
            continue
        sn, tn = entities[s]["name"], entities[t]["name"]

        if sn.startswith(_METHOD_HEAD_PREFIXES):
            _replace_edge(edge, (s, "related_to", t), "method_or_action_head_demoted")
            continue

        if tn in sn and len(sn) > len(tn) and (
            sn.startswith(tn + "的") or any(sn.endswith(suf) for suf in _DERIVED_ATTR_SUFFIXES)
        ):
            _replace_edge(edge, (t, "prerequisite", s), "derived_attribute_direction_reversed")
            continue

    # Pass 2: bidirectional prerequisite pairs (u -> v and v -> u)
    prereqs = [(s, t) for s, r, t in rel_map if r == "prerequisite"]
    prereq_set = set(prereqs)
    handled_pairs: set[tuple[str, str]] = set()
    for u, v in sorted(prereqs):
        pair = (min(u, v), max(u, v))
        if pair in handled_pairs or (v, u) not in prereq_set:
            continue
        handled_pairs.add(pair)

        su = _direction_score(u, v, entities, rel_map, base_edges)
        sv = _direction_score(v, u, entities, rel_map, base_edges)
        if abs(su - sv) >= 0.25:
            loser = (v, "prerequisite", u) if su > sv else (u, "prerequisite", v)
            _replace_edge(loser, None, f"bidirectional_cycle_dropped_weaker({su:.2f}_vs_{sv:.2f})")
        else:
            # True symmetric tie (e.g. 乘法原理 <-> 分步计数): demote one to related_to, drop reverse
            _replace_edge((u, "prerequisite", v), (u, "related_to", v), "bidirectional_tie_demoted_to_related_to")
            _replace_edge((v, "prerequisite", u), None, "bidirectional_tie_reverse_dropped")

    # Pass 3: break any remaining longer directed cycles (len >= 3) greedily by lowest confidence
    while True:
        pg = nx.DiGraph([(s, t) for s, r, t in rel_map if r == "prerequisite"])
        cycles = list(nx.simple_cycles(pg))
        if not cycles:
            break
        cyc = cycles[0]
        cyc_edges = [(cyc[i], "prerequisite", cyc[(i + 1) % len(cyc)]) for i in range(len(cyc))]
        non_base = [e for e in cyc_edges if e not in base_edges]
        victim = min(non_base or cyc_edges, key=lambda e: rel_map.get(e, 0.85))
        _replace_edge(victim, (victim[0], "related_to", victim[2]), "cycle_len>=3_demoted_to_related_to")

    rebuilt = KnowledgeGraph()
    for eid, ent in entities.items():
        rebuilt.add_entity(eid, ent["name"], ent["type"], json.loads(json.dumps(ent.get("metadata") or {})))
    for s, r, t in sorted(rel_map):
        rebuilt.add_relation(s, r, t)

    return rebuilt, rel_map, repairs


def prune_related_to_edges(
    kg: KnowledgeGraph,
    edge_conf: dict[tuple[str, str, str], float],
    base_edges: set[tuple[str, str, str]],
    *,
    min_related_confidence: float = 0.0,
    drop_isolated_related_pairs: bool = False,
) -> tuple[KnowledgeGraph, dict[tuple[str, str, str], float], list[dict], dict]:
    """Prune redundant, bidirectional, low-confidence, or isolated-pair `related_to` edges."""
    entities = kg._entities
    rel_map = dict(edge_conf)
    dropped_records: list[dict] = []
    counts = collections.Counter()

    # Build strong-relation unordered pair lookup
    strong_pairs: set[tuple[str, str]] = {
        (min(s, t), max(s, t)) for s, r, t in rel_map if r != "related_to"
    }

    # 1. Drop `related_to` redundant with stronger relation on same node pair
    for edge in list(rel_map):
        s, r, t = edge
        if r != "related_to" or edge in base_edges:
            continue
        if (min(s, t), max(s, t)) in strong_pairs:
            conf = rel_map.pop(edge)
            counts["redundant_with_strong_relation"] += 1
            dropped_records.append(
                {
                    "source": entities[s]["name"],
                    "relation": r,
                    "target": entities[t]["name"],
                    "confidence": conf,
                    "reason": "redundant_with_strong_relation",
                }
            )

    # 2. Deduplicate bidirectional `related_to` pairs (keep canonical direction with max conf)
    seen_undir: dict[tuple[str, str], tuple[str, str, str]] = {}
    for edge in sorted(list(rel_map)):
        s, r, t = edge
        if r != "related_to":
            continue
        pair = (min(s, t), max(s, t))
        if pair in seen_undir:
            keep_edge = seen_undir[pair]
            if edge in base_edges and keep_edge not in base_edges:
                # swap so curated edge is kept
                old_conf = rel_map.pop(keep_edge)
                rel_map[edge] = max(rel_map[edge], old_conf)
                seen_undir[pair] = edge
                dropped_edge = keep_edge
            else:
                old_conf = rel_map.pop(edge)
                rel_map[keep_edge] = max(rel_map[keep_edge], old_conf)
                dropped_edge = edge
            counts["bidirectional_duplicate_related_to"] += 1
            dropped_records.append(
                {
                    "source": entities[dropped_edge[0]]["name"],
                    "relation": "related_to",
                    "target": entities[dropped_edge[2]]["name"],
                    "confidence": old_conf,
                    "reason": "bidirectional_duplicate_related_to",
                }
            )
        else:
            seen_undir[pair] = edge

    # 3. Optional: drop low-confidence `related_to`
    if min_related_confidence > 0.0:
        for edge in list(rel_map):
            s, r, t = edge
            if r != "related_to" or edge in base_edges:
                continue
            conf = rel_map[edge]
            if conf < min_related_confidence:
                rel_map.pop(edge)
                counts["low_confidence_related_to"] += 1
                dropped_records.append(
                    {
                        "source": entities[s]["name"],
                        "relation": r,
                        "target": entities[t]["name"],
                        "confidence": conf,
                        "reason": f"low_confidence<{min_related_confidence}",
                    }
                )

    # 4. Optional: drop isolated 2-node `related_to`-only fragments (both endpoints deg=1 auto nodes)
    if drop_isolated_related_pairs:
        deg = collections.Counter()
        for s, _r, t in rel_map:
            deg[s] += 1
            deg[t] += 1
        for edge in list(rel_map):
            s, r, t = edge
            if r != "related_to" or edge in base_edges:
                continue
            if not _is_base_entity(s) and not _is_base_entity(t) and deg[s] == 1 and deg[t] == 1:
                conf = rel_map.pop(edge)
                counts["isolated_2node_related_to_fragment"] += 1
                dropped_records.append(
                    {
                        "source": entities[s]["name"],
                        "relation": r,
                        "target": entities[t]["name"],
                        "confidence": conf,
                        "reason": "isolated_2node_related_to_fragment",
                    }
                )

    # Rebuild graph and drop degree-0 auto entities (always retain curated base entities)
    connected_nodes: set[str] = set()
    for s, _r, t in rel_map:
        connected_nodes.add(s)
        connected_nodes.add(t)

    pruned_auto_nodes = 0
    rebuilt = KnowledgeGraph()
    for eid, ent in entities.items():
        if _is_base_entity(eid) or eid in connected_nodes:
            rebuilt.add_entity(eid, ent["name"], ent["type"], json.loads(json.dumps(ent.get("metadata") or {})))
        else:
            pruned_auto_nodes += 1

    for s, r, t in sorted(rel_map):
        if s in rebuilt._entities and t in rebuilt._entities:
            rebuilt.add_relation(s, r, t)

    stats = {
        "dropped_edges_by_reason": dict(counts),
        "total_dropped_related_to": sum(counts.values()),
        "pruned_orphan_auto_entities": pruned_auto_nodes,
    }
    return rebuilt, rel_map, dropped_records, stats


def clean_pilot_kg(
    raw_kg_path: str = "data/kg_pilot_4subj.json",
    checkpoint_path: str = "benchmarks/results/kg_pilot_4subj_checkpoint.jsonl",
    persist_dir: str = "data/chroma_db",
    collection_name: str = "kagpro_education",
    out_v1_path: str = "data/kg_pilot_4subj_cleaned_v1.json",
    out_v2_path: str = "data/kg_pilot_4subj_cleaned_v2.json",
    audit_path: str = "benchmarks/results/kg_pilot_4subj_cleanup_audit.json",
    model_name: str = DEFAULT_MODEL,
    cosine_threshold: float = 0.90,
    min_related_confidence_v2: float = 0.90,
    use_embeddings: bool = False,
    seed: int = 42,
) -> dict:
    # 0. Baseline metrics from frozen raw KG (read-only)
    raw_kg = KnowledgeGraph.load(raw_kg_path)
    baseline_health = compute_graph_health(raw_kg)

    # 1. Load ChromaDB mapping (read-only)
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    data = collection.get(include=["metadatas", "documents"])
    ids, metas, docs = data["ids"], data["metadatas"], data["documents"]

    file_head_text: dict[str, str] = {}
    chroma_by_id: dict[str, tuple[str, dict, str]] = {}
    chroma_by_md5: dict[str, tuple[str, dict, str]] = {}
    for cid, md, doc in zip(ids, metas, docs):
        src = md.get("source", "")
        if src not in file_head_text or (" - " in _title_line(doc or "") and " - " not in _title_line(file_head_text[src])):
            file_head_text[src] = doc or ""
        chroma_by_id[cid] = (cid, md, doc or "")
        chroma_by_md5.setdefault(cid.split("_")[0], (cid, md, doc or ""))

    # 2. Rebuild triples from checkpoint with clean subjects + live Chroma evidence IDs
    ckpt_rows = [
        json.loads(line)
        for line in Path(checkpoint_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    kept_triples: list[ExtractedTriple] = []
    triple_conf_lookup: dict[tuple[str, str, str], float] = {}
    stage1_stats = {
        "checkpoint_chunks": len(ckpt_rows),
        "kept_chunks": 0,
        "dropped_non_4subj_chunks": 0,
        "relabeled_in_4subj_chunks": 0,
        "raw_triples": 0,
        "kept_triples": 0,
        "dropped_non_4subj_triples": 0,
        "relabeled_in_4subj_triples": 0,
        "evidence_ids_realigned": 0,
    }

    for row in ckpt_rows:
        old_cid = row["chunk_id"]
        old_subj = row.get("subject")
        triples = row.get("triples") or []
        stage1_stats["raw_triples"] += len(triples)

        match = chroma_by_id.get(old_cid) or chroma_by_md5.get(old_cid.split("_")[0])
        if match is None:
            continue
        live_cid, md, doc = match
        src = md.get("source", "")
        exp_subj, _rule = infer_subject_with_rule(src, file_head_text.get(src, doc))

        if exp_subj not in PILOT_SUBJECTS:
            stage1_stats["dropped_non_4subj_chunks"] += 1
            stage1_stats["dropped_non_4subj_triples"] += len(triples)
            continue

        stage1_stats["kept_chunks"] += 1
        if exp_subj != old_subj:
            stage1_stats["relabeled_in_4subj_chunks"] += 1
            stage1_stats["relabeled_in_4subj_triples"] += len(triples)

        for td in triples:
            t = ExtractedTriple(
                head=td["head"],
                head_type=td.get("head_type", "concept"),
                relation=td["relation"],
                tail=td["tail"],
                tail_type=td.get("tail_type", "concept"),
                confidence=float(td.get("confidence", 0.85)),
                evidence_chunk_id=live_cid,
                subject=exp_subj,
            )
            if live_cid != old_cid:
                stage1_stats["evidence_ids_realigned"] += 1
            kept_triples.append(t)
            stage1_stats["kept_triples"] += 1

    # Merge cleaned triples onto fresh curated base KG
    base_kg = EntityExtractor.build_default_kg()
    base_edges = set(base_kg._relations)
    kg_stage1 = merge_triples_into_kg(kept_triples, base_kg=base_kg)

    # Track per-edge max confidence from triples (base edges get 1.0)
    name_to_id: dict[str, str] = {}
    for eid, ent in kg_stage1._entities.items():
        name_to_id[ent["name"]] = eid
        for alias in (ent.get("metadata") or {}).get("aliases") or []:
            name_to_id.setdefault(alias, eid)

    edge_conf: dict[tuple[str, str, str], float] = {e: 1.0 for e in base_edges}
    for t in kept_triples:
        s_id = name_to_id.get(t.head)
        t_id = name_to_id.get(t.tail)
        if s_id and t_id:
            key = (s_id, t.relation, t_id)
            edge_conf[key] = max(edge_conf.get(key, 0.0), t.confidence)
    for e in kg_stage1._relations:
        edge_conf.setdefault(e, 0.85)
    triple_conf_lookup.update(edge_conf)

    stage1_health = compute_graph_health(kg_stage1)

    # 3. Stage 2: entity normalization & guarded consolidation
    kg_stage2, edge_conf2, merge_records, stage2_stats = _consolidate_entities(
        kg_stage1,
        edge_conf=edge_conf,
        model_name=model_name,
        cosine_threshold=cosine_threshold,
        use_embeddings=use_embeddings,
    )
    stage2_health = compute_graph_health(kg_stage2)

    # 4. Stage 3: prerequisite direction & cycle repair
    kg_stage3, edge_conf3, prereq_repairs = repair_prerequisite_edges(
        kg_stage2,
        edge_conf=edge_conf2,
        base_edges=base_edges,
    )
    stage3_health = compute_graph_health(kg_stage3)

    # 5a. Stage 4a (cleaned_v1): safe related_to pruning (redundant + bidirectional)
    kg_v1, edge_conf_v1, dropped_v1, stage4_v1_stats = prune_related_to_edges(
        kg_stage3,
        edge_conf=edge_conf3,
        base_edges=base_edges,
        min_related_confidence=0.0,
        drop_isolated_related_pairs=False,
    )
    v1_health = compute_graph_health(kg_v1)

    # 5b. Stage 4b (cleaned_v2): stronger related_to pruning (low conf < 0.90 + isolated 2-node fragments)
    kg_v2, _edge_conf_v2, dropped_v2, stage4_v2_stats = prune_related_to_edges(
        kg_v1,
        edge_conf=edge_conf_v1,
        base_edges=base_edges,
        min_related_confidence=min_related_confidence_v2,
        drop_isolated_related_pairs=True,
    )
    v2_health = compute_graph_health(kg_v2)

    # Verify evidence_chunk_ids exact match rate against live ChromaDB
    def _evidence_match_stats(kg_obj: KnowledgeGraph) -> dict:
        total = 0
        exact = 0
        for ent in kg_obj._entities.values():
            for cid in (ent.get("metadata") or {}).get("evidence_chunk_ids") or []:
                total += 1
                if cid in chroma_by_id:
                    exact += 1
        return {"total_evidence_refs": total, "exact_chroma_hits": exact, "hit_rate": round(exact / max(total, 1), 4)}

    Path(out_v1_path).parent.mkdir(parents=True, exist_ok=True)
    kg_v1.save(out_v1_path)
    Path(out_v2_path).parent.mkdir(parents=True, exist_ok=True)
    kg_v2.save(out_v2_path)

    rng = random.Random(seed)
    sampled_merges = sorted(
        rng.sample(merge_records, min(25, len(merge_records))),
        key=lambda r: -r["max_similarity"],
    )
    sampled_dropped_v1 = rng.sample(dropped_v1, min(20, len(dropped_v1)))
    sampled_dropped_v2 = rng.sample(dropped_v2, min(20, len(dropped_v2)))

    audit = {
        "timestamp": datetime.now().isoformat(),
        "llm_calls": 0,
        "inputs": {
            "raw_kg_path": raw_kg_path,
            "checkpoint_path": checkpoint_path,
            "persist_dir": persist_dir,
            "cosine_threshold": cosine_threshold,
            "min_related_confidence_v2": min_related_confidence_v2,
        },
        "outputs": {
            "cleaned_v1_path": out_v1_path,
            "cleaned_v2_path": out_v2_path,
        },
        "health_progression": {
            "baseline_raw": baseline_health,
            "after_stage1_subject_purge": stage1_health,
            "after_stage2_entity_dedup": stage2_health,
            "after_stage3_prereq_repair": stage3_health,
            "cleaned_v1": v1_health,
            "cleaned_v2": v2_health,
        },
        "evidence_id_alignment": {
            "baseline_raw": _evidence_match_stats(raw_kg),
            "cleaned_v1": _evidence_match_stats(kg_v1),
            "cleaned_v2": _evidence_match_stats(kg_v2),
        },
        "stage1_subject_purge": stage1_stats,
        "stage2_entity_dedup": {
            **stage2_stats,
            "all_merges": merge_records,
            "sampled_merges": sampled_merges,
        },
        "stage3_prerequisite_repair": {
            "total_repairs": len(prereq_repairs),
            "repairs": prereq_repairs,
        },
        "stage4_related_to_pruning": {
            "v1": {**stage4_v1_stats, "sampled_dropped": sampled_dropped_v1},
            "v2_incremental": {**stage4_v2_stats, "sampled_dropped": sampled_dropped_v2},
        },
    }

    out_audit = Path(audit_path)
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== KG Pilot Stop-Bleeding Cleanup Summary (LLM calls: 0) ===")
    for label, h in audit["health_progression"].items():
        print(
            f"  {label:<28} | ent={h['entities']:4d} | rel={h['relations']:4d} | "
            f"comps={h['components']:3d} | largest={h['largest_component']:4d} | "
            f"avg_deg={h['avg_degree']:.3f} | related_to={h['related_to_ratio']*100:5.2f}% | "
            f"prereq_cycles={h['prerequisite_cycles']}"
        )
    print(f"Evidence ID exact-hit rate: raw={audit['evidence_id_alignment']['baseline_raw']['hit_rate']*100:.1f}% "
          f"-> v1={audit['evidence_id_alignment']['cleaned_v1']['hit_rate']*100:.1f}% "
          f"-> v2={audit['evidence_id_alignment']['cleaned_v2']['hit_rate']*100:.1f}%")
    print(f"Saved: {out_v1_path}, {out_v2_path}, {out_audit}")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic KG pilot cleanup (zero LLM API calls).")
    parser.add_argument("--raw-kg", default="data/kg_pilot_4subj.json")
    parser.add_argument("--checkpoint", default="benchmarks/results/kg_pilot_4subj_checkpoint.jsonl")
    parser.add_argument("--persist-dir", default="data/chroma_db")
    parser.add_argument("--out-v1", default="data/kg_pilot_4subj_cleaned_v1.json")
    parser.add_argument("--out-v2", default="data/kg_pilot_4subj_cleaned_v2.json")
    parser.add_argument("--audit", default="benchmarks/results/kg_pilot_4subj_cleanup_audit.json")
    parser.add_argument("--cosine-threshold", type=float, default=0.90)
    parser.add_argument("--min-related-conf", type=float, default=0.90)
    parser.add_argument(
        "--enable-semantic-merge",
        action="store_true",
        help="Opt-in local BGE fuzzy merge (default: deterministic normalization only, zero false merges).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clean_pilot_kg(
        raw_kg_path=args.raw_kg,
        checkpoint_path=args.checkpoint,
        persist_dir=args.persist_dir,
        out_v1_path=args.out_v1,
        out_v2_path=args.out_v2,
        audit_path=args.audit,
        cosine_threshold=args.cosine_threshold,
        min_related_confidence_v2=args.min_related_conf,
        use_embeddings=args.enable_semantic_merge,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
