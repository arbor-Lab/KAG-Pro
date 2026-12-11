"""Consolidate an auto-extracted KG by merging near-duplicate entities.

Problem: the 4-subject pilot graph has 5,082 entities / 4,972 relations, 729 connected
components, average degree 1.86 — almost every triple creates new nodes, so PPR has little
structure to propagate over ("一元二次方程" vs "一元二次方程的一般形式" stay isolated).

Strategy (zero API cost, deterministic):
1. Exact-name merge: an auto entity whose surface equals a hand-written base entity name is
   merged into that base node (keeps curated ids/downstream prompt wiring intact).
2. Semantic clustering **strictly within one subject** using local `BAAI/bge-large-zh-v1.5`
   embeddings + Union-Find over a cosine threshold, so 政治 chunks mislabeled as physics can
   at worst merge with physics noise but never with, say, chemistry concepts.
3. Canonical name per cluster = highest mention count (tie: shorter name, then lexicographic).
   Every other surface goes into `metadata["aliases"]`, evidence ids are unioned, edges are
   remapped, self-loops and duplicate edges dropped.

Outputs a merged KG plus an audit file listing sampled merges for human review.
"""

import argparse
import collections
import difflib
import json
import random
from pathlib import Path

import numpy as np

from kag_pro.kg.graph import KnowledgeGraph

DEFAULT_MODEL = "BAAI/bge-large-zh-v1.5"

# Name embeddings capture *topic*, not identity: "一元二次方程" vs "二元一次方程" score 0.986,
# "开口向上" vs "开口向下" 0.898. Pure cosine clustering therefore merges antonyms and
# neighbouring concepts. These guards run after the cosine candidate filter.
_PARTICLES = str.maketrans("", "", "的之")
_TYPO_MAP = str.maketrans({"图": "图", "象": "像"})
_ANTONYM_PAIRS = (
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
)
_NUMERALS = "一二三四五六七八九十零百千万1234567890"


def _norm_name(name: str) -> str:
    return (name or "").translate(_PARTICLES).translate(_TYPO_MAP)


def _numeral_sequence(name: str) -> str:
    return "".join(ch for ch in name if ch in _NUMERALS)


def _lexically_compatible(a: str, b: str) -> bool:
    """Identity guard: near-identical spelling, no antonym flip and no numeral reorder."""
    na, nb = _norm_name(a), _norm_name(b)
    if na == nb:
        return True
    for left, right in _ANTONYM_PAIRS:
        if (left in na) != (left in nb) or (right in na) != (right in nb):
            return False
    if _numeral_sequence(na) != _numeral_sequence(nb):
        return False
    return difflib.SequenceMatcher(None, na, nb).ratio() >= 0.9


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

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


def _mention_count(entity: dict) -> int:
    return len((entity.get("metadata") or {}).get("evidence_chunk_ids") or [])


def _is_base(entity_id: str, entity: dict) -> bool:
    """Hand-written base nodes carry no `subject` metadata and never start with `auto_`."""
    return not entity_id.startswith("auto_")


def _group_key(entity_id: str, entity: dict) -> str:
    meta = entity.get("metadata") or {}
    if _is_base(entity_id, entity):
        return "__base__"
    return str(meta.get("subject") or "__unknown__")


def _cluster_stats(kg: KnowledgeGraph) -> dict:
    """Graph-level health metrics used to compare consolidation thresholds."""
    import networkx as nx

    g = kg.to_networkx()
    n = g.number_of_nodes()
    comps = list(nx.connected_components(g)) if n else []
    degrees = [d for _, d in g.degree()] or [0]
    return {
        "entities": kg.entity_count(),
        "relations": kg.relation_count(),
        "components": len(comps),
        "largest_component": max((len(c) for c in comps), default=0),
        "isolated_nodes": sum(1 for c in comps if len(c) == 1),
        "avg_degree": round(sum(degrees) / len(degrees), 3),
    }


def _canonical_key(entity_id: str, entity: dict, base_ids: set[str]) -> tuple:
    """Rank candidates for the canonical node of a cluster (smaller is better)."""
    return (
        0 if entity_id in base_ids else 1,
        -_mention_count(entity),
        len(entity.get("name") or ""),
        entity.get("name") or "",
    )


def _merge_clusters(
    kg: KnowledgeGraph,
    clusters: list[list[str]],
    sim_lookup: dict[tuple[str, str], float],
) -> tuple[KnowledgeGraph, list[dict], dict]:
    """Build a new KG where each cluster collapses into its canonical entity."""
    base_ids = {eid for eid, ent in kg._entities.items() if _is_base(eid, ent)}
    id_map: dict[str, str] = {}
    merged: KnowledgeGraph = KnowledgeGraph()
    merge_records: list[dict] = []

    for cluster in clusters:
        if len(cluster) == 1:
            eid = cluster[0]
            ent = kg._entities[eid]
            id_map[eid] = eid
            merged.add_entity(eid, ent["name"], ent["type"], json.loads(json.dumps(ent.get("metadata") or {})))
            continue

        members = [kg._entities[eid] for eid in cluster]
        canon_idx = min(range(len(cluster)), key=lambda i: _canonical_key(cluster[i], members[i], base_ids))
        canon_id = cluster[canon_idx]
        canon = kg._entities[canon_id]
        meta = json.loads(json.dumps(canon.get("metadata") or {}))
        aliases = list(meta.get("aliases") or [])
        evidence = list(meta.get("evidence_chunk_ids") or [])
        mention_total = _mention_count(canon)
        member_names = []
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
            mention_total += _mention_count(other)
        if aliases:
            meta["aliases"] = aliases
        if evidence:
            meta["evidence_chunk_ids"] = evidence
        meta["mention_count"] = mention_total
        meta["merged_from"] = member_names
        merged.add_entity(canon_id, canon["name"], canon["type"], meta)
        merge_records.append(
            {
                "canonical": canon["name"],
                "members": member_names,
                "max_similarity": round(
                    max(sim_lookup.get((min(canon_id, eid), max(canon_id, eid)), 0.0) for eid in cluster if eid != canon_id),
                    4,
                ),
                "subject": meta.get("subject"),
                "mention_count": mention_total,
            }
        )

    seen_edges: set[tuple[str, str, str]] = set()
    dropped_self_loops = 0
    dropped_duplicates = 0
    for src, rel, tgt in kg._relations:
        s = id_map.get(src, src)
        t = id_map.get(tgt, tgt)
        if s == t:
            dropped_self_loops += 1
            continue
        key = (s, rel, t)
        if key in seen_edges:
            dropped_duplicates += 1
            continue
        seen_edges.add(key)
        merged.add_relation(s, rel, t)

    edge_stats = {"dropped_self_loops": dropped_self_loops, "dropped_duplicate_edges": dropped_duplicates}
    return merged, merge_records, edge_stats


def consolidate(
    kg_path: str,
    thresholds: list[float],
    model_name: str = DEFAULT_MODEL,
    sample_size: int = 20,
    seed: int = 42,
    out_dir: str = "data",
    audit_dir: str = "benchmarks/results",
) -> dict:
    from sentence_transformers import SentenceTransformer

    kg = KnowledgeGraph.load(kg_path)
    ids = list(kg._entities)
    base_ids = {eid for eid in ids if _is_base(eid, kg._entities[eid])}

    # --- 1) exact-name merge into hand-written base nodes (safe, subject-agnostic) ---
    base_by_name: dict[str, str] = {}
    for eid in base_ids:
        base_by_name.setdefault(kg._entities[eid]["name"], eid)

    name_groups: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for eid in ids:
        ent = kg._entities[eid]
        base_target = None if eid in base_ids else base_by_name.get(ent["name"])
        if base_target:
            bucket = name_groups[("__exact_base__", base_target)]
            if base_target not in bucket:
                bucket.append(base_target)
            bucket.append(eid)
        else:
            name_groups[(_group_key(eid, ent), ent["name"])].append(eid)

    exact_clusters = [sorted(set(g)) for g in name_groups.values() if len(set(g)) > 1]
    exact_collapsed = sum(len(g) - 1 for g in exact_clusters)

    # --- 2) embed every distinct surviving surface once ---
    model = SentenceTransformer(model_name)
    surfaces = list(ids)
    index_of = {eid: i for i, eid in enumerate(surfaces)}
    emb = model.encode(
        [kg._entities[eid]["name"] for eid in surfaces],
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    results = {
        "input": {"path": kg_path, "stats": _cluster_stats(kg), "exact_name_collapsed": exact_collapsed},
        "thresholds": {},
    }

    rng = random.Random(seed)
    guard_blocked: dict[float, int] = collections.defaultdict(int)
    for thr in thresholds:
        uf = UnionFind(len(surfaces))
        # locked clusters: exact name/base merges
        for cluster in exact_clusters:
            head = index_of[cluster[0]]
            for other in cluster[1:]:
                uf.union(head, index_of[other])

        # Hand-written base nodes are curated: only exact-name merges touch them, never semantics.
        by_group: dict[str, list[int]] = collections.defaultdict(list)
        for idx, eid in enumerate(surfaces):
            if eid in base_ids:
                continue
            by_group[_group_key(eid, kg._entities[eid])].append(idx)

        pair_sims: list[tuple[float, int, int]] = []
        for group_idx in by_group.values():
            if len(group_idx) < 2:
                continue
            mat = emb[group_idx] @ emb[group_idx].T
            iu, ju = np.triu_indices(len(group_idx), k=1)
            sims = mat[iu, ju]
            keep = sims >= thr
            blocked = 0
            for s, gi, gj in zip(sims[keep], iu[keep], ju[keep]):
                idx_a, idx_b = group_idx[gi], group_idx[gj]
                if not _lexically_compatible(
                    kg._entities[surfaces[idx_a]]["name"], kg._entities[surfaces[idx_b]]["name"]
                ):
                    blocked += 1
                    continue
                uf.union(idx_a, idx_b)
                pair_sims.append((float(s), idx_a, idx_b))
            guard_blocked[thr] += blocked

        clusters_map: dict[int, list[str]] = collections.defaultdict(list)
        for idx, eid in enumerate(surfaces):
            clusters_map[uf.find(idx)].append(eid)
        clusters = list(clusters_map.values())

        sim_lookup = {
            (min(surfaces[i], surfaces[j]), max(surfaces[i], surfaces[j])): s for s, i, j in pair_sims
        }
        merged_kg, records, edge_stats = _merge_clusters(kg, clusters, sim_lookup)
        stats = _cluster_stats(merged_kg)

        non_singleton = [c for c in clusters if len(c) > 1]
        sizes = collections.Counter(len(c) for c in non_singleton)
        sampled = rng.sample(records, min(sample_size, len(records)))
        sampled = sorted(sampled, key=lambda r: -r["max_similarity"])

        out_path = Path(out_dir) / f"{Path(kg_path).stem}_merged_{str(thr).replace('.', '')}.json"
        merged_kg.save(out_path)

        results["thresholds"][str(thr)] = {
            "stats": stats,
            "clusters_merged": len(non_singleton),
            "entities_collapsed": sum(len(c) - 1 for c in non_singleton),
            "cluster_size_histogram": dict(sorted(sizes.items())),
            "edge_stats": edge_stats,
            "guard_blocked_pairs": guard_blocked[thr],
            "sampled_merges": sampled,
            "output_path": str(out_path),
        }
        print(
            f"[thr={thr}] entities {kg.entity_count()} -> {stats['entities']} | "
            f"relations {kg.relation_count()} -> {stats['relations']} | "
            f"components {stats['components']} | largest {stats['largest_component']} | "
            f"avg_degree {stats['avg_degree']} | merged clusters {len(non_singleton)}"
        )

    audit_path = Path(audit_dir) / f"{Path(kg_path).stem}_consolidation_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved consolidation audit: {audit_path}")
    for thr, payload in results["thresholds"].items():
        print(f"  thr={thr} merged KG -> {payload['output_path']}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge near-duplicate entities in an auto-extracted KG.")
    parser.add_argument("--kg", default="data/kg_pilot_4subj.json")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.88, 0.90, 0.92])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    consolidate(args.kg, args.thresholds, model_name=args.model, sample_size=args.sample, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
