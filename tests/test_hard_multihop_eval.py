"""Unit tests for P0-2: hard multi-hop dataset grounding, metrics, bootstrap, and KG bridge expansion."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import run_hard_multihop_eval as eval_mod  # noqa: E402

from kag_pro.kg.extractor import EntityExtractor  # noqa: E402
from kag_pro.kg.graph import KnowledgeGraph  # noqa: E402
from kag_pro.kg.kg_retriever import KGRetriever  # noqa: E402

DATASET_PATH = REPO_ROOT / "benchmarks/datasets/k12_hard_multihop.jsonl"
CHROMA_DIR = REPO_ROOT / "data/chroma_db"


# ---------------------------------------------------------------------------
# 1. Dataset schema & anti-phantom corpus grounding tests
# ---------------------------------------------------------------------------


def test_dataset_schema_balance_and_kg_entities():
    items = eval_mod.load_hard_dataset(DATASET_PATH)
    assert len(items) == 60

    ids = [it["id"] for it in items]
    assert len(set(ids)) == 60

    cat_counts = Counter(it["category"] for it in items)
    assert cat_counts == {
        "prerequisite_chain": 15,
        "cross_concept_synthesis": 15,
        "confusable_distractor": 15,
        "near_boundary_unanswerable": 15,
    }

    default_kg = EntityExtractor.build_default_kg()
    valid_eids = set(default_kg._entities.keys())

    required_keys = {
        "id",
        "category",
        "subject",
        "question",
        "reference_answer",
        "is_unanswerable",
        "kg_seed_entities",
        "kg_bridge_entities",
        "required_evidence_groups",
        "expected_keywords",
    }

    for item in items:
        assert required_keys.issubset(item.keys()), f"Missing keys in {item.get('id')}"
        for eid in item["kg_seed_entities"] + item["kg_bridge_entities"]:
            assert eid in valid_eids, f"{item['id']} references unknown KG entity {eid}"

        if item["category"] == "near_boundary_unanswerable":
            assert item["is_unanswerable"] is True
            assert item["required_evidence_groups"] == []
        else:
            assert item["is_unanswerable"] is False
            assert len(item["required_evidence_groups"]) >= 2

        if item["category"] == "prerequisite_chain":
            bridge_kws = item["required_evidence_groups"][1]["keywords"]
            for kw in bridge_kws:
                assert kw not in item["question"], (
                    f"Prerequisite item {item['id']} leaks bridge keyword {kw!r} literally in question"
                )


def test_dataset_anti_phantom_grounding_in_chroma():
    """Every required evidence group in all 45 answerable items must match >= 1 real Chroma chunk."""
    if not CHROMA_DIR.exists():
        pytest.skip("Local data/chroma_db not present")

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("kagpro_education")
    texts = [t or "" for t in (collection.get(include=["documents"]).get("documents") or [])]
    assert len(texts) > 0

    items = eval_mod.load_hard_dataset(DATASET_PATH)
    for item in items:
        if item["is_unanswerable"]:
            continue
        for group in item["required_evidence_groups"]:
            kws = group["keywords"]
            matched = any(any(kw.lower() in txt.lower() for kw in kws) for txt in texts)
            assert matched, f"Phantom evidence group in {item['id']}: {group}"


# ---------------------------------------------------------------------------
# 2. Multi-hop metrics, AUROC, and Paired Bootstrap tests
# ---------------------------------------------------------------------------


def test_multihop_coverage_metrics_known_values():
    groups = [
        {"label": "target", "keywords": ["定积分"]},
        {"label": "bridge", "keywords": ["导数", "微积分"]},
        {"label": "extra", "keywords": ["极限"]},
    ]
    hits_partial = [
        {"id": "c1", "text": "定积分用于计算曲边梯形面积。"},
        {"id": "c2", "text": "导数刻画函数的瞬时变化率。"},
        {"id": "c3", "text": "这是一段无关文本。"},
    ]
    hits_full = hits_partial + [{"id": "c4", "text": "数列与函数极限是微积分基础。"}]

    assert eval_mod.evidence_group_hits(hits_partial, groups, k=3) == [True, True, False]
    assert eval_mod.all_hop_coverage_at_k(hits_partial, groups, k=3) == 0.0
    assert eval_mod.partial_evidence_coverage_at_k(hits_partial, groups, k=3) == pytest.approx(2.0 / 3.0, abs=1e-6)

    assert eval_mod.all_hop_coverage_at_k(hits_full, groups, k=4) == 1.0
    assert eval_mod.partial_evidence_coverage_at_k(hits_full, groups, k=4) == 1.0
    # Cutoff k=3 excludes c4 at index 3
    assert eval_mod.all_hop_coverage_at_k(hits_full, groups, k=3) == 0.0

    # Empty groups return 0.0 safely
    assert eval_mod.all_hop_coverage_at_k(hits_full, [], k=5) == 0.0
    assert eval_mod.partial_evidence_coverage_at_k(hits_full, [], k=5) == 0.0


def test_auroc_and_paired_bootstrap_determinism():
    assert eval_mod.compute_auroc([0.9, 0.8], [0.4, 0.3]) == 1.0
    assert eval_mod.compute_auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    # Pairs: (0.8>0.7, 0.8>0.3, 0.5<0.7, 0.5>0.3) -> 3/4 = 0.75
    assert eval_mod.compute_auroc([0.8, 0.5], [0.7, 0.3]) == pytest.approx(0.75, abs=1e-6)

    a = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    b = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    r1 = eval_mod.paired_bootstrap_test(a, b, n_bootstrap=2000, seed=42)
    r2 = eval_mod.paired_bootstrap_test(a, b, n_bootstrap=2000, seed=42)
    assert r1 == r2
    assert r1["mean_diff"] == pytest.approx(0.6, abs=1e-4)
    assert r1["ci_low"] > 0.0
    assert r1["p_value"] < 0.05

    zero = eval_mod.paired_bootstrap_test(a, a, n_bootstrap=500, seed=42)
    assert zero["mean_diff"] == 0.0
    assert zero["p_value"] == 1.0
    assert zero["cohens_d"] == 0.0


# ---------------------------------------------------------------------------
# 3. KGRetriever enable_bridge_expansion unit tests
# ---------------------------------------------------------------------------


def _make_multihop_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_entity("math_integral", "定积分", "concept")
    kg.add_entity("math_derivative", "导数", "concept")
    kg.add_entity("math_limit", "极限", "concept")
    kg.add_relation("math_limit", "prerequisite", "math_derivative")
    kg.add_relation("math_derivative", "prerequisite", "math_integral")
    return kg


def test_bridge_expansion_disabled_preserves_legacy_behavior():
    kg = _make_multihop_kg()
    store = MagicMock()
    store.search.return_value = [
        {"id": "c_int", "text": "定积分用于求曲边梯形面积。", "metadata": {}, "score": 0.85},
        {"id": "c_misc", "text": "定积分的几何意义与性质。", "metadata": {}, "score": 0.72},
    ]

    retriever = KGRetriever(kg=kg, vector_store=store, enable_bridge_expansion=False)
    hits = retriever.retrieve("如何理解定积分的几何含义？", top_k=2, threshold=0.0)

    # Only the initial search was executed (no secondary bridge searches)
    assert store.search.call_count == 1
    assert [h["id"] for h in hits] == ["c_int", "c_misc"]
    assert all(not h.get("is_bridge_hit") for h in hits)


def test_bridge_expansion_pulls_missing_prerequisite_and_protects_top1():
    kg = _make_multihop_kg()
    store = MagicMock()

    def _fake_search(query: str, top_k: int = 5, threshold: float = 0.0):
        del top_k, threshold
        if "定积分" in query:
            # Primary vector search completely misses the hidden prerequisite "导数"
            return [
                {"id": "c_int_1", "text": "定积分用于求曲边梯形面积。", "metadata": {}, "score": 0.86},
                {"id": "c_int_2", "text": "定积分的线性运算法则。", "metadata": {}, "score": 0.80},
                {"id": "c_int_3", "text": "定积分区间可加性说明。", "metadata": {}, "score": 0.78},
            ]
        if "导数" in query:
            return [
                {"id": "c_int_1", "text": "定积分用于求曲边梯形面积。", "metadata": {}, "score": 0.70},  # duplicate!
                {"id": "c_deriv_1", "text": "导数是函数瞬时变化率，也是求原函数的逆运算。", "metadata": {}, "score": 0.88},
            ]
        if "极限" in query:
            return [
                {"id": "c_limit_1", "text": "极限刻画无限细分逼近过程。", "metadata": {}, "score": 0.82},
            ]
        return []

    store.search.side_effect = _fake_search

    retriever = KGRetriever(
        kg=kg,
        vector_store=store,
        enable_bridge_expansion=True,
        bridge_top_m=2,
        bridge_per_entity_k=2,
        max_bridge_slots=1,
    )
    hits = retriever.retrieve("如何理解定积分的底层计算工具？", top_k=3, threshold=0.0)

    assert len(hits) == 3
    # Top-1 primary evidence must NOT be dethroned by a bridge hit
    assert hits[0]["id"] == "c_int_1"
    assert not hits[0].get("is_bridge_hit")

    # Hidden prerequisite "导数" chunk must be pulled in and deduplicated (c_int_1 not duplicated)
    hit_ids = [h["id"] for h in hits]
    assert len(set(hit_ids)) == 3
    bridge_hits = [h for h in hits if h.get("is_bridge_hit")]
    assert len(bridge_hits) == 1  # respects max_bridge_slots=1
    assert bridge_hits[0]["id"] == "c_deriv_1"
    assert bridge_hits[0]["bridge_entity"] == "导数"

    # All-Hop Coverage@3 jumps to 1.0 across both target & hidden prerequisite groups
    groups = [
        {"label": "target", "keywords": ["定积分"]},
        {"label": "bridge_prereq", "keywords": ["导数"]},
    ]
    assert eval_mod.all_hop_coverage_at_k(hits, groups, k=3) == 1.0


def test_cli_run_e2e_guard_blocks_external_api_calls():
    rc = eval_mod.main(["--run-e2e"])
    assert rc == 2
