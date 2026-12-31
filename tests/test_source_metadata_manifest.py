"""Validation and integration tests for the centralized source metadata manifest.

Covers:
1. Manifest completeness (1-to-1 coverage of every `.txt` file under
   `src/kag_pro/data/textbooks/`, zero missing, zero extra, zero duplicates).
2. Schema integrity & Wenzhou edition policy compliance (no fabricated chapter/
   page/volume markers, no raw filenames in `display_name` or `knowledge_point`).
3. Reproducibility against `scripts/generate_source_metadata_manifest.py`.
4. Backend pass-through & fallback across `resolve_source_display_metadata`,
   `build_citations`, `EducationOrchestrator`, FastAPI `/api/query` &
   `/api/query/stream`, and MCP `kag_pro_query`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import frontend.server as server  # noqa: E402
from scripts.generate_source_metadata_manifest import build_manifest  # noqa: E402

from kag_pro.core.event_bus import EventBus  # noqa: E402
from kag_pro.core.generator import build_citations  # noqa: E402
from kag_pro.core.registry import PluginRegistry  # noqa: E402
from kag_pro.core.source_metadata import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    DEFAULT_TEXTBOOKS_DIR,
    WENZHOU_TEXTBOOK_EDITIONS,
    clear_manifest_cache,
    lookup_wenzhou_edition,
    resolve_source_display_metadata,
)
from kag_pro.mcp_server.server import KAGProMCPServer  # noqa: E402
from kag_pro.orchestration.orchestrator import EducationOrchestrator  # noqa: E402
from kag_pro.stage.detector import EducationStage  # noqa: E402

_FABRICATED_LOCATOR_RE = re.compile(
    r"(?:第[一二三四五六七八九十百\d]+[章节单元课讲页]|必修[一二三四五\d]|选修[一二三四五\d]|[上下]册|P\d+)"
)
_RAW_FILENAME_RE = re.compile(r"(?:gen_[a-z]+_[a-z]+_\d+|\.txt\b)", re.IGNORECASE)


class TestSourceMetadataManifestIntegrity:
    def test_manifest_covers_all_textbook_files_with_no_extra_entries(self):
        assert DEFAULT_MANIFEST_PATH.is_file(), "source_metadata_manifest.json must exist"
        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))

        corpus_files = sorted(p.name for p in DEFAULT_TEXTBOOKS_DIR.glob("*.txt"))
        entries = manifest["entries"]
        manifest_ids = [e["source_id"] for e in entries]

        assert len(manifest_ids) == len(set(manifest_ids)), "Duplicate source_id in manifest"
        assert set(manifest_ids) == set(corpus_files), (
            f"Mismatch between manifest and corpus: "
            f"missing={set(corpus_files) - set(manifest_ids)}, "
            f"extra={set(manifest_ids) - set(corpus_files)}"
        )
        assert manifest["total_sources"] == len(corpus_files)

        # Deterministic reproducibility check
        regenerated = build_manifest(DEFAULT_TEXTBOOKS_DIR)
        assert manifest == regenerated

    def test_every_entry_has_required_fields_and_no_raw_filename_or_fake_chapters(self):
        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        required_keys = {
            "source_id",
            "stage",
            "subject",
            "edition",
            "knowledge_point",
            "display_name",
            "needs_manual_review",
        }
        for entry in manifest["entries"]:
            assert required_keys.issubset(entry.keys()), f"Missing keys in {entry}"
            assert entry["stage"] in ("小学", "初中", "高中"), f"Invalid stage: {entry}"
            assert entry["subject"], f"Empty subject: {entry}"
            assert entry["knowledge_point"], f"Empty knowledge_point: {entry}"
            assert entry["display_name"], f"Empty display_name: {entry}"
            assert isinstance(entry["needs_manual_review"], bool)
            assert not _RAW_FILENAME_RE.search(entry["display_name"]), (
                f"Raw filename leaked into display_name: {entry}"
            )
            assert not _RAW_FILENAME_RE.search(entry["knowledge_point"]), (
                f"Raw filename leaked into knowledge_point: {entry}"
            )
            assert not _FABRICATED_LOCATOR_RE.search(entry["display_name"]), (
                f"Fabricated chapter/page/volume in display_name: {entry}"
            )

    def test_wenzhou_edition_policy_and_unmapped_fallback(self):
        # 小学
        assert lookup_wenzhou_edition("小学", "语文") == "统编版"
        assert lookup_wenzhou_edition("小学", "道德与法治") == "统编版"
        assert lookup_wenzhou_edition("小学", "数学") == "人教版"
        assert lookup_wenzhou_edition("小学", "英语") == "人教版（PEP）"
        assert lookup_wenzhou_edition("小学", "科学") == "教科版"
        # 初中（温州用外研版，不是人教版）
        assert lookup_wenzhou_edition("初中", "语文") == "统编版"
        assert lookup_wenzhou_edition("初中", "道德与法治") == "统编版"
        assert lookup_wenzhou_edition("初中", "历史") == "统编版"
        assert lookup_wenzhou_edition("初中", "数学") == "浙教版"
        assert lookup_wenzhou_edition("初中", "科学") == "浙教版"
        assert lookup_wenzhou_edition("初中", "英语") == "外研版"
        assert lookup_wenzhou_edition("初中", "历史与社会") == "人教版"
        assert lookup_wenzhou_edition("初中", "地理") == "人教版"
        # 高中
        assert lookup_wenzhou_edition("高中", "语文") == "统编版"
        assert lookup_wenzhou_edition("高中", "思想政治") == "统编版"
        assert lookup_wenzhou_edition("高中", "历史") == "统编版"
        assert lookup_wenzhou_edition("高中", "数学") == "人教A版"
        assert lookup_wenzhou_edition("高中", "英语") == "人教版（2019新版）"
        assert lookup_wenzhou_edition("高中", "物理") == "人教版"
        assert lookup_wenzhou_edition("高中", "化学") == "苏教版"
        assert lookup_wenzhou_edition("高中", "生物") == "浙科版"
        assert lookup_wenzhou_edition("高中", "地理") == "湘教版"
        assert lookup_wenzhou_edition("高中", "信息技术") == "浙教版"
        assert lookup_wenzhou_edition("高中", "通用技术") == "苏教版"
        # 表外兜底（不带版本）
        assert lookup_wenzhou_edition("小学", "奥数") is None
        assert set(WENZHOU_TEXTBOOK_EDITIONS.keys()) == {"小学", "初中", "高中"}


class TestBackendSourceMetadataPassThrough:
    def test_resolve_registered_and_unregistered_or_missing_manifest_fallback(self, tmp_path):
        # 1. Registered corpus files resolve from manifest
        bio = resolve_source_display_metadata("gen_hig_bio_02.txt")
        assert bio["stage"] == "高中"
        assert bio["subject"] == "生物"
        assert bio["edition"] == "浙科版"
        assert bio["knowledge_point"] == "细胞的结构与功能"
        assert bio["display_name"] == "高中生物 · 浙科版 — 细胞的结构与功能"

        oly = resolve_source_display_metadata("gen_ele_oly_16.txt")
        assert oly["stage"] == "小学"
        assert oly["subject"] == "奥数"
        assert oly["edition"] is None
        assert oly["display_name"] == "小学奥数 — 浓度问题"

        eng = resolve_source_display_metadata("gen_ele_eng_15.txt")
        assert eng["edition"] == "人教版（PEP）"
        assert eng["display_name"] == "小学英语 · 人教版（PEP） — 一般现在时"

        # 2. Missing manifest gracefully falls back without exposing raw filename
        clear_manifest_cache()
        missing_manifest = tmp_path / "does_not_exist.json"
        fallback = resolve_source_display_metadata(
            "gen_hig_bio_02.txt",
            manifest_path=missing_manifest,
        )
        assert fallback["stage"] == "高中"
        assert fallback["subject"] == "生物"
        assert fallback["edition"] is None
        assert "高中生物" in fallback["display_name"]
        assert "gen_" not in fallback["display_name"]
        assert ".txt" not in fallback["display_name"]

        # 3. Unregistered opaque ID never leaks raw filename
        opaque = resolve_source_display_metadata("unknown_doc_999.txt")
        assert "unknown_doc_999" not in opaque["display_name"]
        assert ".txt" not in opaque["display_name"]

    def test_build_citations_and_api_and_mcp_passthrough_are_backward_compatible(self, monkeypatch):
        class _FakeDetector:
            def analyze(self, question, generator=None):
                return {"stage": "高中", "subject": "biology", "knowledge_module": "核酸"}

            def detect(self, question, generator=None):
                return EducationStage.HIGH

        class _FakeRetriever:
            def retrieve(self, query, stage=None, subject=None):
                return [
                    {
                        "text": "核酸是细胞内携带遗传信息的物质。",
                        "metadata": {"source": "gen_hig_bio_02.txt"},
                        "score": 0.93,
                    },
                    {
                        "text": "浓度问题公式。",
                        "metadata": {"source": "gen_ele_oly_16.txt"},
                        "score": 0.85,
                    },
                ]

        class _FakeGenerator:
            def generate(self, question, context_chunks, **kwargs):
                return "遗传信息的主要携带者是核酸 [1]。"

            def generate_stream(self, question, context_chunks, **kwargs):
                yield "遗传信息的主要携带者是核酸 [1]。"

            def call(self, system, user, **kwargs):
                return "ok"

        class _FakeVerifier:
            def verify(self, question, answer):
                return {"faith_score": 1.0, "verdict": "HIGH"}

        class _FakeStore:
            def count(self):
                return 2

            def cache_lookup(self, query, stage="", threshold=0.95):
                return None

            def cache_store(self, query, answer, stage="", faith_score=1.0):
                return None

        reg = PluginRegistry()
        reg.register("stage-detector", _FakeDetector())
        reg.register("retriever", _FakeRetriever())
        reg.register("generator", _FakeGenerator())
        reg.register("verifier", _FakeVerifier())
        reg.register("vector-store", _FakeStore())
        orch = EducationOrchestrator(reg, EventBus())

        # 1. build_citations preserves legacy keys + adds optional display metadata
        cites = build_citations(_FakeRetriever().retrieve("q"))
        assert cites[0]["index"] == 1
        assert cites[0]["marker"] == "[1]"
        assert cites[0]["source"] == "gen_hig_bio_02.txt"
        assert cites[0]["display_name"] == "高中生物 · 浙科版 — 细胞的结构与功能"
        assert cites[1]["edition"] is None
        assert cites[1]["display_name"] == "小学奥数 — 浓度问题"

        # 2. FastAPI /api/query & /api/query/stream pass display metadata through
        monkeypatch.setattr(server, "get_orchestrator", lambda: orch)
        client = TestClient(server.app)

        res = client.post("/api/query", json={"question": "细胞中遗传信息的主要携带者是什么？"})
        assert res.status_code == 200
        body = res.json()
        assert body["sources"][0]["source"] == "gen_hig_bio_02.txt"
        assert body["sources"][0]["display_name"] == "高中生物 · 浙科版 — 细胞的结构与功能"
        assert body["sources"][0]["edition"] == "浙科版"
        assert body["citations"][0]["display_name"] == "高中生物 · 浙科版 — 细胞的结构与功能"

        stream_res = client.post(
            "/api/query/stream",
            json={"question": "细胞中遗传信息的主要携带者是什么？"},
        )
        assert stream_res.status_code == 200
        assert "高中生物 · 浙科版 — 细胞的结构与功能" in stream_res.text

        # 3. MCP kag_pro_query preserves old fields and exposes additive metadata
        mcp = object.__new__(KAGProMCPServer)
        mcp._orchestrator = orch
        mcp._indexed = True
        mcp._multimodal_pipeline = None
        mcp_out = mcp.handle_tool_call(
            "kag_pro_query", {"question": "细胞中遗传信息的主要携带者是什么？"}
        )
        assert mcp_out["sources"][0]["source"] == "gen_hig_bio_02.txt"
        assert mcp_out["sources"][0]["display_name"] == "高中生物 · 浙科版 — 细胞的结构与功能"
        assert mcp_out["citations"][1]["display_name"] == "小学奥数 — 浓度问题"
