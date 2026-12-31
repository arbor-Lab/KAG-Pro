"""Unit tests for deterministic KG pilot cleanup, subject rules, and optional relation weights."""

import sys
from pathlib import Path

from kag_pro.core.loader import DocumentLoader
from kag_pro.kg.graph import KnowledgeGraph
from kag_pro.kg.kg_retriever import KGRetriever

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from audit_and_fix_subject_labels import infer_subject_with_rule  # noqa: E402
from clean_kg_pilot import (  # noqa: E402
    canonical_surface_key,
    compute_graph_health,
    is_safe_entity_merge,
    prune_related_to_edges,
    repair_prerequisite_edges,
)


def test_loader_maps_cross_disciplinary_science_to_general():
    text = "初中科学综合 - 跨学科知识\n光的反射与热传递和力学综合应用。"
    assert DocumentLoader._infer_subject("20_初中科学综合.txt", text) == "general"
    subj, rule = infer_subject_with_rule("20_初中科学综合.txt", text)
    assert subj == "general"
    assert rule == "filename_keyword"


def test_canonical_surface_key_normalizes_orthographic_variants():
    assert canonical_surface_key("一次函数图像") == canonical_surface_key("一次函数的图象")
    assert canonical_surface_key("速度-位移关系") == canonical_surface_key("速度位移关系")
    assert canonical_surface_key("三个集合的容斥公式") == canonical_surface_key("三集合容斥公式")
    assert canonical_surface_key("H₂O") == canonical_surface_key("h2o")


def test_safe_entity_merge_blocks_stem_false_positives():
    # Exact orthographic equivalents must pass
    ok, reason = is_safe_entity_merge("电流方向", "电流的方向")
    assert ok and reason == "exact_normalized"

    # Known Chinese STEM false-merge traps must be rejected
    traps = [
        ("纯电阻电路", "非纯电阻电路"),
        ("特异性免疫", "非特异性免疫"),
        ("氢氧化铁", "氢氧化亚铁"),
        ("电功率公式", "电功公式"),
        ("基因频率", "基因型频率"),
        ("空心方阵总人数公式", "实心方阵总人数公式"),
        ("总路程等于桥长减车长", "总路程等于桥长加车长"),
        ("匀速直线运动", "匀变速直线运动"),
        ("对角相等", "对应角相等"),
        ("比的基本性质", "比例的基本性质"),
        ("log_aMN=log_aM·log_aN", "log_aM+N=log_aM+log_aN"),
    ]
    for a, b in traps:
        allowed, _ = is_safe_entity_merge(a, b, similarity=0.95)
        assert not allowed, f"Expected false merge blocked: {a} vs {b}"


def test_repair_prerequisite_edges_fixes_inversions_methods_and_cycles():
    kg = KnowledgeGraph()
    kg.add_entity("auto_1", "画示意图", "concept")
    kg.add_entity("auto_2", "火车过桥问题", "concept")
    kg.add_entity("auto_3", "二元一次方程组的解", "concept")
    kg.add_entity("auto_4", "二元一次方程组", "concept")
    kg.add_entity("auto_5", "正弦定理", "theorem")
    kg.add_entity("auto_6", "解三角形", "concept")

    edges = [
        ("auto_1", "prerequisite", "auto_2"),
        ("auto_3", "prerequisite", "auto_4"),
        ("auto_5", "prerequisite", "auto_6"),
        ("auto_6", "prerequisite", "auto_5"),
    ]
    for s, r, t in edges:
        kg.add_relation(s, r, t)
    conf = {e: 0.9 for e in edges}

    repaired, _new_conf, records = repair_prerequisite_edges(kg, conf, base_edges=set())
    rels = set(repaired._relations)

    assert ("auto_1", "related_to", "auto_2") in rels
    assert ("auto_1", "prerequisite", "auto_2") not in rels
    assert ("auto_4", "prerequisite", "auto_3") in rels
    assert ("auto_3", "prerequisite", "auto_4") not in rels
    assert ("auto_5", "prerequisite", "auto_6") in rels
    assert ("auto_6", "prerequisite", "auto_5") not in rels
    assert compute_graph_health(repaired)["prerequisite_cycles"] == 0
    assert len(records) == 3


def test_prune_related_to_removes_redundant_low_conf_and_isolated_pairs():
    kg = KnowledgeGraph()
    kg.add_entity("base_1", "勾股定理", "theorem")
    kg.add_entity("auto_1", "直角三角形", "concept")
    kg.add_entity("auto_2", "孤立概念甲", "concept")
    kg.add_entity("auto_3", "孤立概念乙", "concept")
    kg.add_entity("auto_4", "弱相关概念", "concept")

    kg.add_relation("auto_1", "prerequisite", "base_1")
    kg.add_relation("auto_1", "related_to", "base_1")  # redundant with prerequisite
    kg.add_relation("base_1", "related_to", "auto_4")  # low confidence
    kg.add_relation("auto_2", "related_to", "auto_3")  # isolated 2-node related_to pair

    conf = {
        ("auto_1", "prerequisite", "base_1"): 0.95,
        ("auto_1", "related_to", "base_1"): 0.90,
        ("base_1", "related_to", "auto_4"): 0.85,
        ("auto_2", "related_to", "auto_3"): 0.95,
    }
    pruned, _new_conf, _dropped, stats = prune_related_to_edges(
        kg,
        conf,
        base_edges=set(),
        min_related_confidence=0.90,
        drop_isolated_related_pairs=True,
    )

    assert set(pruned._relations) == {("auto_1", "prerequisite", "base_1")}
    assert "base_1" in pruned._entities
    assert "auto_2" not in pruned._entities
    assert "auto_3" not in pruned._entities
    assert "auto_4" not in pruned._entities
    assert stats["pruned_orphan_auto_entities"] == 3


def test_ppr_optional_relation_weights_downweights_related_to():
    kg = KnowledgeGraph()
    kg.add_entity("seed", "牛顿第二定律", "law")
    kg.add_entity("prereq_n", "加速度", "concept")
    kg.add_entity("rel_n", "超重", "concept")
    kg.add_relation("prereq_n", "prerequisite", "seed")
    kg.add_relation("seed", "related_to", "rel_n")

    default_ppr = kg.personalized_pagerank(["seed"], alpha=0.5, top_n=10)
    reweighted_ppr = kg.personalized_pagerank(
        ["seed"], alpha=0.5, top_n=10, relation_weights={"related_to": 0.2}
    )

    assert reweighted_ppr["rel_n"] < default_ppr["rel_n"]
    assert reweighted_ppr["prereq_n"] > reweighted_ppr["rel_n"]

    # KGRetriever accepts optional relation_weights without breaking default init
    retriever = KGRetriever(kg=kg, vector_store=None, relation_weights={"related_to": 0.2})
    assert retriever._relation_weights == {"related_to": 0.2}
