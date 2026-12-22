"""Unit tests for P1-2: DKT masked loss, Temperature Scaling, calibration metrics, and 3-way split."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_kt_models import (  # noqa: E402
    _metrics,
    compute_ece,
    compute_nll,
    load_sequences,
    split_students_three_way,
)

from kag_pro.diagnosis.knowledge_tracing import DeepKnowledgeTracer  # noqa: E402


def test_masked_loss_does_not_crush_probabilities_across_many_skills():
    """With 20 skills and all-positive observations, masked loss must learn P(correct) > 0.85.

    Under the legacy unmasked BCELoss bug, 19/20 unobserved skills received target=0.0 at every
    step, crushing predicted probabilities toward ~0.05 even when every answer was correct.
    """
    skills = [f"skill_{i:02d}" for i in range(20)]
    sequences = []
    for s_idx in range(40):
        seq = [(skills[(s_idx + t) % len(skills)], 1) for t in range(10)]
        sequences.append(seq)

    dkt = DeepKnowledgeTracer(hidden_size=16, learning_rate=0.02)
    dkt.fit(sequences, epochs=15, batch_size=8, seed=42)

    probs = [p for seq in sequences[:10] for _sk, p in dkt.predict_sequence(seq)]
    mean_prob = sum(probs) / len(probs)
    assert mean_prob > 0.85, f"Expected masked DKT mean P(correct) > 0.85 on all-1 data, got {mean_prob:.4f}"


def test_calibration_metrics_known_values():
    # Exact NLL on [0.8, 0.2] with labels [1, 0]: both contribute -log(0.8)
    expected_nll = -math.log(0.8)
    assert compute_nll([0.8, 0.2], [1, 0]) == pytest.approx(expected_nll, abs=1e-9)

    # Extreme 0.0 / 1.0 probabilities must be clipped safely (finite)
    extreme_nll = compute_nll([0.0, 1.0], [1, 0])
    assert math.isfinite(extreme_nll) and extreme_nll > 10.0

    # Perfect calibration inside a single bin -> ECE == 0.0
    perfect_probs = [0.7] * 10
    perfect_labels = [1] * 7 + [0] * 3
    assert compute_ece(perfect_probs, perfect_labels, n_bins=15) == pytest.approx(0.0, abs=1e-9)

    # Known miscalibration: bin has p=0.9, empirical acc=0.5 -> ECE = |0.5 - 0.9| = 0.4
    assert compute_ece([0.9] * 4, [1, 1, 0, 0], n_bins=15) == pytest.approx(0.4, abs=1e-9)

    # Combined _metrics dict matches expected values
    res = _metrics([0.8, 0.8, 0.2, 0.2], [1, 1, 0, 0])
    assert res["n"] == 4
    assert res["auc"] == 1.0
    assert res["acc"] == 1.0
    assert res["brier"] == pytest.approx(0.04, abs=1e-4)
    assert res["nll"] == pytest.approx(expected_nll, abs=1e-4)
    assert res["ece_15"] == pytest.approx(0.2, abs=1e-4)


def test_temperature_scaling_improves_nll_on_overconfident_logits():
    # Build synthetic dataset with ~70% accuracy so strongly scaled logits are severely overconfident
    train_seqs = []
    val_seqs = []
    for i in range(60):
        seq = [
            ("s0", 1 if (i + t) % 3 != 0 else 0) if t % 2 == 0 else ("s1", 1 if (i + t) % 4 != 0 else 0)
            for t in range(8)
        ]
        if i < 40:
            train_seqs.append(seq)
        else:
            val_seqs.append(seq)

    dkt = DeepKnowledgeTracer(hidden_size=12, learning_rate=0.01)
    dkt.fit(train_seqs, epochs=12, batch_size=8, seed=42)

    # Artificially inflate output head weights/biases to induce extreme overconfidence
    with torch.no_grad():
        dkt._model.fc.weight.mul_(8.0)
        dkt._model.fc.bias.mul_(8.0)

    raw_probs = [p for seq in val_seqs for _sk, p in dkt.predict_sequence(seq)]
    raw_logits = [lg for seq in val_seqs for _sk, lg in dkt.predict_logits_sequence(seq)]
    val_labels = [seq[t][1] for seq in val_seqs for t in range(1, len(seq))]
    nll_before = compute_nll(raw_probs, val_labels)
    raw_metrics = _metrics(raw_probs, val_labels)

    cal_info = dkt.fit_temperature(val_seqs)
    assert 0.1 <= dkt.temperature <= 10.0
    assert dkt.temperature > 1.2, f"Expected T > 1.2 for overconfident logits, got {dkt.temperature}"
    assert cal_info["nll_after"] < cal_info["nll_before"]

    cal_probs = [p for seq in val_seqs for _sk, p in dkt.predict_sequence(seq)]
    nll_after = compute_nll(cal_probs, val_labels)
    cal_metrics = _metrics(cal_probs, val_labels)
    assert nll_after < nll_before

    # Verify predict_sequence matches sigmoid(raw_logit / T) and preserves AUC ranking
    for lg, p in zip(raw_logits, cal_probs):
        expected_p = 1.0 / (1.0 + math.exp(-lg / dkt.temperature))
        assert p == pytest.approx(expected_p, abs=1e-6)
    assert cal_metrics["auc"] == pytest.approx(raw_metrics["auc"], abs=1e-4)


def test_save_load_preserves_temperature_and_loads_legacy_checkpoint(tmp_path):
    seqs = [
        [("a", 1), ("b", 0), ("a", 1), ("b", 1), ("a", 0)] * 2,
        [("b", 1), ("a", 0), ("b", 0), ("a", 1), ("b", 1)] * 2,
    ]
    dkt = DeepKnowledgeTracer(hidden_size=8)
    dkt.fit(seqs, epochs=5, batch_size=2, seed=42)
    dkt.temperature = 1.75

    model_path = tmp_path / "dkt_cal.pt"
    skills_path = tmp_path / "dkt_cal.skills.json"
    dkt.save(str(model_path), str(skills_path))

    reloaded = DeepKnowledgeTracer().load(str(model_path))
    assert reloaded.temperature == pytest.approx(1.75, abs=1e-6)
    probe = [("a", 1), ("b", 0), ("a", 1)]
    assert reloaded.predict("b", probe) == pytest.approx(dkt.predict("b", probe), abs=1e-6)
    reloaded_seq = reloaded.predict_sequence(probe)
    orig_seq = dkt.predict_sequence(probe)
    assert [sk for sk, _ in reloaded_seq] == [sk for sk, _ in orig_seq]
    assert [p for _, p in reloaded_seq] == pytest.approx([p for _, p in orig_seq], abs=1e-6)

    # Legacy checkpoint without "temperature" key must still load with T == 1.0
    legacy_path = tmp_path / "dkt_legacy.pt"
    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    payload.pop("temperature")
    torch.save(payload, legacy_path)

    legacy_loaded = DeepKnowledgeTracer().load(str(legacy_path))
    assert legacy_loaded.temperature == 1.0
    p_legacy = legacy_loaded.predict("b", probe)
    assert 0.0 < p_legacy < 1.0

    # Existing repository legacy checkpoint (if present) also loads cleanly
    repo_legacy = REPO_ROOT / "data/kt/dkt_model.pt"
    if repo_legacy.exists():
        loaded_repo = DeepKnowledgeTracer().load(str(repo_legacy))
        assert loaded_repo.is_trained
        assert loaded_repo.temperature == 1.0


def test_student_level_three_way_split_zero_overlap_and_determinism():
    sequences = {f"stu_{i:03d}": [("s0", i % 2)] * 6 for i in range(100)}
    tr1, va1, te1 = split_students_three_way(sequences, seed=42, train_ratio=0.7, val_ratio=0.1)
    tr2, va2, te2 = split_students_three_way(sequences, seed=42, train_ratio=0.7, val_ratio=0.1)

    assert (tr1, va1, te1) == (tr2, va2, te2)
    assert len(tr1) == 70
    assert len(va1) == 10
    assert len(te1) == 20
    assert len(tr1 & va1) == 0
    assert len(tr1 & te1) == 0
    assert len(va1 & te1) == 0
    assert tr1 | va1 | te1 == set(sequences.keys())


def test_load_sequences_dedup_order_id(tmp_path):
    """Verify dedup_order_id=True drops multi-skill duplicate (user_id, order_id) rows."""
    csv_path = tmp_path / "mini_as.csv"
    csv_path.write_text(
        "\n".join(
            [
                "user_id,order_id,skill_name,correct,original",
                # Student u1: 5 distinct order_ids + 2 duplicate multi-skill rows (order_id 102 and 104)
                "u1,105,SkillE,1,1",
                "u1,101,SkillA,1,1",
                "u1,102,SkillB,0,1",
                "u1,102,SkillB_dup,0,1",
                "u1,103,SkillC,1,1",
                "u1,104,SkillD,1,1",
                "u1,104,SkillD_dup,1,1",
                # Student u2 shares order_ids 101..105 (must NOT collide with u1)
                "u2,101,SkillA,0,1",
                "u2,102,SkillB,1,1",
                "u2,103,SkillC,0,1",
                "u2,104,SkillD,1,1",
                "u2,105,SkillE,1,1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    raw_stats: dict = {}
    raw_seqs = load_sequences(str(csv_path), dedup_order_id=False, stats_out=raw_stats)
    assert len(raw_seqs["u1"]) == 7
    assert len(raw_seqs["u2"]) == 5
    assert raw_stats["dedup_order_id"] is False
    assert raw_stats["valid_rows_before_dedup"] == 12
    assert raw_stats["duplicate_order_id_rows_detected"] == 2
    assert raw_stats["duplicate_order_id_rows_dropped"] == 0
    assert raw_stats["duplicate_row_rate"] == pytest.approx(2 / 12, abs=1e-4)

    dedup_stats: dict = {}
    dedup_seqs = load_sequences(str(csv_path), dedup_order_id=True, stats_out=dedup_stats)
    assert dedup_seqs["u1"] == [
        ("SkillA", 1),
        ("SkillB", 0),
        ("SkillC", 1),
        ("SkillD", 1),
        ("SkillE", 1),
    ]
    assert len(dedup_seqs["u2"]) == 5
    assert dedup_stats["dedup_order_id"] is True
    assert dedup_stats["valid_rows_before_dedup"] == 12
    assert dedup_stats["duplicate_order_id_rows_dropped"] == 2
    assert dedup_stats["duplicate_row_rate"] == pytest.approx(2 / 12, abs=1e-4)
