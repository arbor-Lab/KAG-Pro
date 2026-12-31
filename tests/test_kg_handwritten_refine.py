"""Regression tests locking structural quality of the refined handwritten K-12 KG."""

import collections
import json
from pathlib import Path
from unittest.mock import MagicMock

import networkx as nx

from kag_pro.kg.extractor import EntityExtractor
from kag_pro.kg.kg_retriever import KGRetriever


def test_refined_default_kg_structural_invariants():
    kg = EntityExtractor.build_default_kg()
    g = kg.to_networkx()

    # Restrained size: compact backbone (< 200 entities), zero isolated nodes, <= 15 components
    assert 170 <= kg.entity_count() <= 200
    isolated = [eid for eid, deg in g.degree() if deg == 0]
    assert isolated == [], f"Unexpected isolated nodes: {isolated}"
    assert nx.number_connected_components(g) <= 15

    # Zero duplicate entity names
    name_counts = collections.Counter(e["name"] for e in kg._entities.values())
    dups = {n: c for n, c in name_counts.items() if c > 1}
    assert dups == {}, f"Unexpected duplicate entity names: {dups}"

    # Strictly acyclic prerequisite subgraph
    prereq_g = nx.DiGraph([(s, t) for s, r, t in kg._relations if r == "prerequisite"])
    assert nx.is_directed_acyclic_graph(prereq_g)

    # Every entity carries explicit subject & stage metadata
    for eid, ent in kg._entities.items():
        meta = ent.get("metadata") or {}
        assert meta.get("subject"), f"Missing subject metadata on {eid}"
        assert meta.get("stage"), f"Missing stage metadata on {eid}"


def test_refined_default_kg_pedagogical_relation_fixes():
    kg = EntityExtractor.build_default_kg()
    rels = set(kg._relations)

    # Fixed semantic/direction errors from baseline audit
    assert ("bio_photosynthesis", "prerequisite", "bio_respiration") not in rels
    assert ("bio_photosynthesis", "related_to", "bio_respiration") in rels

    assert ("bio_dna", "contains", "bio_genetics") not in rels
    assert ("bio_dna", "prerequisite", "bio_genetics") in rels

    assert ("phys_ohm_law", "contains", "phys_electric_power") not in rels
    assert ("phys_ohm_law", "prerequisite", "phys_electric_power") in rels

    assert ("geo_rotation", "prerequisite", "geo_climate") not in rels
    assert ("geo_earth_motion", "prerequisite", "geo_climate") in rels

    assert ("chem_reaction_rate", "prerequisite", "chem_equilibrium") in rels
    assert ("phys_em_induction", "related_to", "phys_right_hand_rule") in rels


def test_refined_default_kg_aliases_and_no_broad_alias_hijack():
    kg = EntityExtractor.build_default_kg()
    retriever = KGRetriever(kg=kg, vector_store=MagicMock())

    # Strict curriculum aliases link accurately
    assert any(e["id"] == "phys_newton_laws" for e in retriever._find_entities("牛顿第一定律的核心内容是什么？"))
    assert any(e["id"] == "eng_past_tense" for e in retriever._find_entities("What is the past tense of go?"))
    assert any(e["id"] == "eng_plural" for e in retriever._find_entities("The plural form of child"))
    assert any(e["id"] == "mid_quadratic_equations" for e in retriever._find_entities("如何用判别式判断一元二次方程的根？"))

    # Hygiene guard: quadratic equation query must NOT be hijacked by linear-equation entity
    q_seeds = [e["id"] for e in retriever._find_entities("解方程：x² - 5x + 6 = 0")]
    assert "mid_linear_equations" not in q_seeds


def test_refined_default_kg_preserves_all_hard_multihop_entity_ids():
    kg = EntityExtractor.build_default_kg()
    dataset = Path("benchmarks/datasets/k12_hard_multihop.jsonl")
    referenced: set[str] = set()
    for line in dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        referenced.update(row.get("kg_seed_entities") or [])
        referenced.update(row.get("kg_bridge_entities") or [])

    missing = sorted(referenced - set(kg._entities))
    assert missing == [], f"Missing hard_multihop referenced IDs: {missing}"
