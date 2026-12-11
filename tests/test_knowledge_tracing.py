"""Knowledge tracing tests: hybrid cold start, EM-BKT fitting, DKT persistence, OOV guard."""

from unittest.mock import MagicMock

from kag_pro.diagnosis.knowledge_tracing import DeepKnowledgeTracer, HybridKnowledgeTracer

# --- Knowledge tracing -------------------------------------------------------------

def _tiny_dkt():
    from kag_pro.diagnosis.knowledge_tracing import DeepKnowledgeTracer

    seqs = [
        [("加法", 1), ("加法", 1), ("减法", 0), ("减法", 1), ("减法", 1)] * 3,
        [("加法", 0), ("加法", 1), ("减法", 1), ("减法", 0), ("乘法", 1)] * 3,
    ]
    dkt = DeepKnowledgeTracer(hidden_size=8)
    dkt.fit(seqs, epochs=3)
    return dkt


def test_hybrid_tracer_uses_bkt_for_cold_start_and_dkt_after_threshold():
    from kag_pro.diagnosis.knowledge_tracing import HybridKnowledgeTracer, KnowledgeTracer

    dkt = _tiny_dkt()
    hybrid = HybridKnowledgeTracer(bkt=KnowledgeTracer(), dkt=dkt, min_history=5)
    short = [("加法", 1)] * 3
    hybrid.predict("加法", short)
    assert hybrid.last_source == "bkt"
    long = [("加法", 1), ("加法", 1), ("加法", 1), ("加法", 1), ("加法", 1)]
    hybrid.predict("加法", long)
    assert hybrid.last_source == "dkt"
    # update always maintains the BKT state (fallback predictor)
    rec = hybrid.update("加法", True)
    assert 0.0 <= rec["p_know_after"] <= 1.0


def test_em_bkt_recovers_positive_learning_and_valid_parameters():
    from kag_pro.diagnosis.knowledge_tracing import EMKnowledgeTracer

    # synthetic learners who improve: more 1s later in the sequence
    sequences = [[0, 0, 1, 1, 1, 1] for _ in range(60)] + [[0, 1, 0, 1, 1, 1] for _ in range(60)]
    em = EMKnowledgeTracer(n_iter=12)
    params = em.fit(sequences)
    assert 0.0 < params["p_learn"] < 1.0
    assert 0.0 <= params["p_guess"] <= 0.6
    assert 0.0 <= params["p_slip"] <= 0.6
    assert params["p_init"] > 0.0


def test_dkt_save_load_roundtrip_is_deterministic(tmp_path):
    dkt = _tiny_dkt()
    seq = [("加法", 1), ("减法", 0), ("减法", 1), ("加法", 1)]
    before = [p for _s, p in dkt.predict_sequence(seq)]
    path = tmp_path / "dkt.pt"
    dkt.save(str(path), str(tmp_path / "skills.json"))
    from kag_pro.diagnosis.knowledge_tracing import DeepKnowledgeTracer

    reloaded = DeepKnowledgeTracer().load(str(path))
    after = [p for _s, p in reloaded.predict_sequence(seq)]
    assert len(before) == len(after)
    assert all(abs(a - b) < 1e-6 for a, b in zip(before, after))


def test_oov_knowledge_point_falls_back_to_bkt():
    """DKT was trained on English ASSISTments skills; Chinese KPs must not reach the LSTM."""
    dkt = DeepKnowledgeTracer()
    dkt._skill_map = {"Solving Two-Step Equations": 0}
    dkt._next_id = 1
    dkt._trained = True
    dkt._model = MagicMock()  # in-vocab path is stubbed; OOV must never touch the LSTM
    tracer = HybridKnowledgeTracer(dkt=dkt, min_history=2)
    history = [("Solving Two-Step Equations", True), ("Solving Two-Step Equations", False)]

    dkt.predict = MagicMock(return_value=0.77)
    in_vocab = tracer.predict("Solving Two-Step Equations", history)
    assert tracer.last_source == "dkt"
    assert in_vocab == 0.77

    tracer.predict("一元二次方程", history)
    assert tracer.last_source == "bkt_oov_fallback"
    assert dkt.predict.call_count == 1  # OOV never reached the LSTM
