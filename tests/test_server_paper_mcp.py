"""Regression tests for shared Orchestrator singleton, PaperStore ID validation, and MCP stderr logging."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import frontend.server as server  # noqa: E402

from kag_pro.core.event_bus import EventBus  # noqa: E402
from kag_pro.core.multimodal_pipeline import create_multimodal_pipeline  # noqa: E402
from kag_pro.core.paper_store import PaperStore, validate_paper_id  # noqa: E402
from kag_pro.core.registry import PluginRegistry  # noqa: E402
from kag_pro.mcp_server.server import KAGProMCPServer, serve_stdio  # noqa: E402
from kag_pro.orchestration.orchestrator import EducationOrchestrator  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Shared singleton Orchestrator across server entrypoints
# ---------------------------------------------------------------------------


def test_create_multimodal_pipeline_reuses_injected_orchestrator(monkeypatch):
    fake_store = MagicMock()
    registry = PluginRegistry()
    registry.register("vector-store", lambda: fake_store)
    orch = EducationOrchestrator(registry, EventBus())

    created_embedders = []

    class _FakeEmbedder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.model_type = kwargs.get("model_type", "clip")
            created_embedders.append(self)

    monkeypatch.setattr("kag_pro.core.multimodal_pipeline.MultimodalImageEmbedder", _FakeEmbedder)
    pipeline = create_multimodal_pipeline(use_clip=True, orchestrator=orch)

    assert pipeline._orchestrator is orch
    assert pipeline.vector_store is fake_store
    assert len(created_embedders) == 1


def test_server_entrypoints_share_single_orchestrator_instance(monkeypatch):
    fake_store = MagicMock()
    fake_store.count.return_value = 10

    registry_calls = 0

    def _fake_registry(use_kg: bool = True, persist_dir: str | None = None):
        nonlocal registry_calls
        registry_calls += 1
        reg = PluginRegistry()
        reg.register("vector-store", lambda: fake_store)
        return reg

    class _FakeEmbedder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.model_type = kwargs.get("model_type", "clip")

    monkeypatch.setattr(server, "_orchestrator", None)
    monkeypatch.setattr(server, "_multimodal_pipeline", None)
    monkeypatch.setattr(server, "_vl_pipeline", None)
    monkeypatch.setattr(server, "create_default_registry", _fake_registry)
    monkeypatch.setattr("kag_pro.core.multimodal_pipeline.MultimodalImageEmbedder", _FakeEmbedder)

    orch = server.get_orchestrator()
    mm_pipeline = server.get_multimodal_pipeline()
    vl_pipeline = server.get_vl_pipeline()

    assert mm_pipeline is not None
    assert vl_pipeline is not None
    assert mm_pipeline._orchestrator is orch
    assert vl_pipeline._orchestrator is orch
    assert mm_pipeline.vector_store is fake_store
    assert vl_pipeline.vector_store is fake_store
    assert registry_calls == 1


# ---------------------------------------------------------------------------
# 2. PaperStore ID regex & path boundary checks (unit + FastAPI routes)
# ---------------------------------------------------------------------------


def test_paper_store_valid_ids_and_traversal_rejection(tmp_path: Path):
    store = PaperStore(store_dir=str(tmp_path / "papers"))

    # Auto-generated id succeeds
    saved_auto = store.save({"title": "单元测试卷", "stage": "初中", "subject": "数学"})
    assert validate_paper_id(saved_auto["id"]) == saved_auto["id"]
    assert store.get(saved_auto["id"])["title"] == "单元测试卷"

    # Explicit valid id succeeds
    saved_custom = store.save({"id": "paper_2026-01_A", "title": "期中卷"})
    assert saved_custom["id"] == "paper_2026-01_A"
    assert store.get("paper_2026-01_A")["title"] == "期中卷"
    assert store.delete("paper_2026-01_A") is True
    assert store.get("paper_2026-01_A") is None

    # Path traversal and illegal ids are rejected across save / get / delete
    invalid_ids = [
        "../escape",
        "../../etc/passwd",
        "..secret",
        "sub/dir",
        "sub\\dir",
        "bad id",
        "paper.json",
        "paper$1",
        "   ",
        "a" * 65,
    ]
    for bad_id in invalid_ids:
        with pytest.raises(ValueError):
            store.save({"id": bad_id, "title": "bad"})
        with pytest.raises(ValueError):
            store.get(bad_id)
        with pytest.raises(ValueError):
            store.delete(bad_id)

    # Confirm nothing escaped into parent tmp_path
    assert not (tmp_path / "escape.json").exists()


def test_paper_api_returns_400_on_invalid_ids_and_200_on_valid(monkeypatch, tmp_path: Path):
    store = PaperStore(store_dir=str(tmp_path / "papers"))
    monkeypatch.setattr(server, "get_paper_store", lambda: store)
    client = TestClient(server.app)

    valid_payload = {
        "id": "valid_paper-01",
        "title": "高中物理电磁学练习",
        "stage": "高中",
        "subject": "物理",
        "topics": ["洛伦兹力"],
        "difficulty": "中等",
        "question_types": [],
        "count": 1,
        "questions": [],
    }
    save_resp = client.post("/api/papers", json=valid_payload)
    assert save_resp.status_code == 200
    assert save_resp.json()["id"] == "valid_paper-01"

    get_resp = client.get("/api/papers/valid_paper-01")
    assert get_resp.status_code == 200
    assert get_resp.json()["title"] == "高中物理电磁学练习"

    # Invalid IDs on POST / GET / DELETE return 400
    bad_save = client.post("/api/papers", json={**valid_payload, "id": "../outside"})
    assert bad_save.status_code == 400

    bad_save_spaces = client.post("/api/papers", json={**valid_payload, "id": "   "})
    assert bad_save_spaces.status_code == 400

    bad_get = client.get("/api/papers/..secret")
    assert bad_get.status_code == 400

    bad_get_chars = client.get("/api/papers/bad.id")
    assert bad_get_chars.status_code == 400

    bad_delete = client.delete("/api/papers/..secret")
    assert bad_delete.status_code == 400

    encoded_traversal = client.get("/api/papers/..%2Foutside")
    assert encoded_traversal.status_code in (400, 404)

    del_resp = client.delete("/api/papers/valid_paper-01")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"status": "deleted"}
    assert not (tmp_path / "outside.json").exists()


# ---------------------------------------------------------------------------
# 3. MCP server and Orchestrator stdout hygiene (logs must go to stderr)
# ---------------------------------------------------------------------------


def test_mcp_init_and_tool_errors_never_write_logs_to_stdout(monkeypatch, tmp_path: Path, capsys):
    # Create persisted error_history and malformed mastery_state to trigger all load logs
    err_file = tmp_path / "error_history.json"
    err_file.write_text(
        json.dumps([{"question": "q1", "knowledge_point": "函数", "error_type": "calculation_error"}]),
        encoding="utf-8",
    )
    mastery_file = tmp_path / "mastery_state.json"
    mastery_file.write_text(
        json.dumps({"knowledge": {"函数": {"p_know": 1.8}}, "history": []}),
        encoding="utf-8",
    )

    monkeypatch.setattr("kag_pro.orchestration.orchestrator.get_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        "kag_pro.orchestration.orchestrator.get_config",
        lambda: {
            "error_history_file": "error_history.json",
            "mastery_state_file": "mastery_state.json",
            "retrieval_clarify_threshold": 0.35,
            "qa_cache_similarity": 0.92,
            "qa_cache_enabled": False,
            "confidence_low_threshold": 0.5,
            "self_consistency_samples": 1,
        },
    )

    mcp_server = KAGProMCPServer(use_kg=True)

    # Inject a failing multimodal pipeline to trigger all 3 MCP exception log paths
    class _FailingPipeline:
        def upload_image(self, **kwargs):
            raise RuntimeError("upload boom")

        def visual_question_answering(self, **kwargs):
            raise RuntimeError("vqa boom")

        def search_similar_images(self, **kwargs):
            raise RuntimeError("search boom")

    mcp_server._multimodal_pipeline = _FailingPipeline()

    r1 = mcp_server.handle_tool_call("kag_pro_upload_image", {"image_path": "x.png"})
    r2 = mcp_server.handle_tool_call("kag_pro_vqa", {"image_path": "x.png", "question": "q"})
    r3 = mcp_server.handle_tool_call("kag_pro_search_similar_images", {"image_path": "x.png"})

    assert "error" in r1 and "error" in r2 and "error" in r3

    captured = capsys.readouterr()
    assert captured.out == "", f"Unexpected stdout output in MCP mode: {captured.out!r}"
    assert "[ErrorHistory] Loaded 1 error records" in captured.err
    assert "[BKT] Out-of-range p_know for 函数: 1.8" in captured.err
    assert "[MCP] Image upload failed: upload boom" in captured.err
    assert "[MCP] VQA failed: vqa boom" in captured.err
    assert "[MCP] Image search failed: search boom" in captured.err


def test_mcp_serve_stdio_emits_only_valid_jsonrpc_on_stdout(monkeypatch):
    mcp_server = KAGProMCPServer(use_kg=True)

    class _FailingPipeline:
        def upload_image(self, **kwargs):
            raise RuntimeError("disk full")

    mcp_server._multimodal_pipeline = _FailingPipeline()

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "kag_pro_upload_image", "arguments": {"image_path": "a.png"}},
        },
    ]
    fake_stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
    fake_stdout = io.StringIO()
    fake_stderr = io.StringIO()

    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "stdout", fake_stdout)
    monkeypatch.setattr(sys, "stderr", fake_stderr)

    serve_stdio(mcp_server)

    lines = [line for line in fake_stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["id"] == 1
    assert parsed[1]["id"] == 2
    assert "[MCP] Image upload failed: disk full" in fake_stderr.getvalue()
