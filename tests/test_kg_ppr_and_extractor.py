"""Offline unit tests for NetworkX PPR, non-penalizing KGRetriever, and StructuredKGExtractor."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from kag_pro.kg.graph import KnowledgeGraph
from kag_pro.kg.kg_retriever import KGRetriever
from kag_pro.kg.structured_extractor import (
    ExtractedTriple,
    StructuredKGExtractor,
    merge_triples_into_kg,
    normalize_entity_name,
)


def _chain_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_entity("e1", "勾股定理", "theorem", metadata={"evidence_chunk_ids": ["chunk_1"]})
    kg.add_entity("e2", "直角三角形", "concept", metadata={"evidence_chunk_ids": ["chunk_2"]})
    kg.add_entity("e3", "余弦定理", "theorem", metadata={"evidence_chunk_ids": ["chunk_3"]})
    kg.add_entity("e4", "光合作用", "concept", metadata={"evidence_chunk_ids": ["chunk_4"]})
    kg.add_relation("e2", "prerequisite", "e1")
    kg.add_relation("e1", "related_to", "e3")
    return kg


def test_personalized_pagerank_orders_seed_1hop_2hop_and_isolated():
    kg = _chain_kg()
    ppr = kg.personalized_pagerank(["e2"], alpha=0.5, top_n=10)
    assert ppr["e2"] == 1.0
    assert ppr["e1"] > ppr["e3"] > 0.0
    assert "e4" not in ppr


def test_kg_retriever_ppr_boost_never_penalizes_strong_vector_hit():
    kg = _chain_kg()
    store = MagicMock()
    store.search.return_value = [
        {"id": "chunk_3", "text": "余弦定理是勾股定理的推广。", "metadata": {"source": "c3.txt"}, "score": 0.72},
        {"id": "chunk_x", "text": "与几何无关的段落。", "metadata": {"source": "cx.txt"}, "score": 0.74},
    ]
    retriever = KGRetriever(kg=kg, vector_store=store, use_ppr=True, graph_boost=0.08)
    hits = retriever.retrieve("直角三角形有什么性质？", top_k=2, threshold=0.0)
    # chunk_3 gets a positive PPR boost from e2 -> e1 -> e3, overtaking 0.74 without penalizing either hit
    assert hits[0]["id"] == "chunk_3"
    assert hits[0]["score"] > 0.72
    assert hits[1]["score"] == 0.74


def test_structured_extractor_parses_fenced_json_and_tracks_tokens():
    mock_payload = {
        "triples": [
            {
                "head": "《直角三角形》",
                "head_type": "concept",
                "relation": "prerequisite",
                "tail": "勾股定理",
                "tail_type": "theorem",
                "confidence": 0.92,
            },
            {
                "head": "低置信词",
                "head_type": "concept",
                "relation": "related_to",
                "tail": "测试词",
                "tail_type": "concept",
                "confidence": 0.4,  # filtered out by min_confidence=0.75
            },
            {
                "head": "勾股定理",
                "head_type": "theorem",
                "relation": "invalid_rel",  # filtered out
                "tail": "余弦定理",
                "tail_type": "theorem",
                "confidence": 0.95,
            },
        ]
    }
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{json.dumps(mock_payload)}\n```"))],
        usage=SimpleNamespace(prompt_tokens=320, completion_tokens=85, total_tokens=405),
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_resp

    extractor = StructuredKGExtractor(client=fake_client, model="test-model", min_confidence=0.75)
    out = extractor.extract_chunk(chunk_id="chunk_99", text="直角三角形满足勾股定理。", subject="math")
    assert out.error is None
    assert len(out.triples) == 1
    assert out.triples[0].head == "直角三角形"
    assert out.triples[0].evidence_chunk_id == "chunk_99"
    assert out.usage.prompt_tokens == 320
    assert out.usage.completion_tokens == 85


def test_merge_triples_deduplicates_entities_and_accumulates_evidence_chunks():
    assert normalize_entity_name("《勾股定理》 ") == "勾股定理"
    t1 = ExtractedTriple(
        head="直角三角形", relation="prerequisite", tail="勾股定理", confidence=0.9, evidence_chunk_id="c1", subject="math"
    )
    t2 = ExtractedTriple(
        head="勾股定理", relation="related_to", tail="余弦定理", confidence=0.88, evidence_chunk_id="c2", subject="math"
    )
    kg = merge_triples_into_kg([t1, t2])
    assert kg.entity_count() == 3
    assert kg.relation_count() == 2
    pythagoras = [e for e in kg._entities.values() if e["name"] == "勾股定理"][0]
    assert set(pythagoras["metadata"]["evidence_chunk_ids"]) == {"c1", "c2"}


def test_ppr_drops_common_mistake_leaf_but_keeps_it_for_enrichment():
    kg = _chain_kg()
    kg.add_entity("m1", "把勾股定理当成万能公式", "mistake")
    kg.add_relation("e1", "common_mistake", "m1")
    with_leaf = kg.personalized_pagerank(["e2"], alpha=0.5, top_n=10)
    without_leaf = kg.personalized_pagerank(["e2"], alpha=0.5, top_n=10, drop_mistake_leaves=True)
    assert "m1" in with_leaf
    assert "m1" not in without_leaf
    # the mistake leaf stays reachable through the adjacency API used by prompts
    enrichment = KGRetriever(kg=kg, vector_store=MagicMock()).get_enrichment("勾股定理")
    assert [m["name"] for m in enrichment["mistakes"]] == ["把勾股定理当成万能公式"]


def test_ppr_hops_subgraph_keeps_ranking_and_skips_far_nodes():
    kg = KnowledgeGraph()
    for i in range(6):
        kg.add_entity(f"n{i}", f"概念{i}", "concept")
    for i in range(5):
        kg.add_relation(f"n{i}", "related_to", f"n{i + 1}")
    full = kg.personalized_pagerank(["n0"], alpha=0.5, top_n=10)
    local = kg.personalized_pagerank(["n0"], alpha=0.5, top_n=10, hops=2)
    assert set(local) <= {"n0", "n1", "n2"}
    assert local["n0"] == 1.0
    assert full["n0"] == 1.0


def test_seed_ranking_prefers_specific_then_core_entity():
    kg = KnowledgeGraph()
    kg.add_entity("auto_1", "函数图像", "concept", metadata={"evidence_chunk_ids": ["c1"]})
    kg.add_entity("auto_2", "函数", "concept", metadata={"evidence_chunk_ids": [f"c{i}" for i in range(2, 8)]})
    kg.add_entity("auto_3", "函数图像平移", "concept", metadata={"evidence_chunk_ids": ["c9"]})
    kg.add_relation("auto_1", "related_to", "auto_2")
    retriever = KGRetriever(kg=kg, vector_store=MagicMock())
    seeds = retriever._find_entities("函数图像平移怎么画")
    # longest (most specific) surface wins, not the most frequent generic one
    assert seeds[0]["name"] == "函数图像平移"


def test_default_kg_lorentz_force_uses_left_hand_rule():
    from kag_pro.kg.extractor import EntityExtractor

    kg = EntityExtractor.build_default_kg()
    assert kg.get_entity("phys_left_hand_rule") is not None
    assert kg.get_entity("phys_lorentz_force") is not None

    relations = set(kg._relations)
    assert ("phys_lorentz_force", "related_to", "phys_left_hand_rule") in relations
    assert ("phys_lorentz_force", "related_to", "phys_right_hand_rule") not in relations


def test_default_kg_english_plural_not_linked_to_irregular_verb():
    from kag_pro.kg.extractor import EntityExtractor

    kg = EntityExtractor.build_default_kg()
    relations = set(kg._relations)
    assert ("eng_plural", "contains", "eng_irregular_verb") not in relations
    assert ("eng_grammar", "contains", "eng_plural") in relations
    assert ("eng_past_tense", "related_to", "eng_irregular_verb") in relations


