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

import pytest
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
    DEFAULT_EDITION_PROFILE,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_PROFILES_DIR,
    DEFAULT_REGISTRY_PATH,
    DEFAULT_TEXTBOOKS_DIR,
    EDITION_PROFILE_ENV_VAR,
    clear_manifest_cache,
    get_active_edition_profile,
    list_registered_profile_ids,
    load_edition_profile,
    load_edition_profile_registry,
    lookup_edition_in_profile,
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

    def test_wenzhou_edition_profile_and_region_switch_override(self, tmp_path):
        profile = load_edition_profile(DEFAULT_EDITION_PROFILE)
        assert profile["profile_id"] == "zhejiang_wenzhou"
        assert profile["region"] == "浙江温州"

        # 小学
        assert lookup_edition_in_profile("小学", "语文", profile) == "统编版"
        assert lookup_edition_in_profile("小学", "道德与法治", profile) == "统编版"
        assert lookup_edition_in_profile("小学", "数学", profile) == "人教版"
        assert lookup_edition_in_profile("小学", "英语", profile) == "人教版（PEP）"
        assert lookup_edition_in_profile("小学", "科学", profile) == "教科版"
        # 初中（温州用外研版，不是人教版）
        assert lookup_edition_in_profile("初中", "语文", profile) == "统编版"
        assert lookup_edition_in_profile("初中", "道德与法治", profile) == "统编版"
        assert lookup_edition_in_profile("初中", "历史", profile) == "统编版"
        assert lookup_edition_in_profile("初中", "数学", profile) == "浙教版"
        assert lookup_edition_in_profile("初中", "科学", profile) == "浙教版"
        assert lookup_edition_in_profile("初中", "英语", profile) == "外研版"
        assert lookup_edition_in_profile("初中", "历史与社会", profile) == "人教版"
        assert lookup_edition_in_profile("初中", "地理", profile) == "人教版"
        # 高中
        assert lookup_edition_in_profile("高中", "语文", profile) == "统编版"
        assert lookup_edition_in_profile("高中", "思想政治", profile) == "统编版"
        assert lookup_edition_in_profile("高中", "历史", profile) == "统编版"
        assert lookup_edition_in_profile("高中", "数学", profile) == "人教A版"
        assert lookup_edition_in_profile("高中", "英语", profile) == "人教版（2019新版）"
        assert lookup_edition_in_profile("高中", "物理", profile) == "人教版"
        assert lookup_edition_in_profile("高中", "化学", profile) == "苏教版"
        assert lookup_edition_in_profile("高中", "生物", profile) == "浙科版"
        assert lookup_edition_in_profile("高中", "地理", profile) == "湘教版"
        assert lookup_edition_in_profile("高中", "信息技术", profile) == "浙教版"
        assert lookup_edition_in_profile("高中", "通用技术", profile) == "苏教版"
        # 表外兜底（不带版本）
        assert lookup_edition_in_profile("小学", "奥数", profile) is None
        assert set(profile["editions"].keys()) == {"小学", "初中", "高中"}

        # 换地区测试：仅覆盖差异学科（extends 继承温州默认配置），语料与地区无关字段保持不变
        custom_profile_path = tmp_path / "beijing_demo.json"
        custom_profile_path.write_text(
            json.dumps(
                {
                    "profile_id": "beijing_demo",
                    "region": "北京示例",
                    "extends": "zhejiang_wenzhou",
                    "editions": {
                        "初中": {"英语": "人教版"},
                        "高中": {"生物": "人教版", "化学": "人教版"},
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        default_manifest = build_manifest(DEFAULT_TEXTBOOKS_DIR)
        switched_manifest = build_manifest(
            DEFAULT_TEXTBOOKS_DIR, profile=custom_profile_path
        )
        assert switched_manifest["profile_id"] == "beijing_demo"
        assert switched_manifest["region"] == "北京示例"
        assert switched_manifest["total_sources"] == default_manifest["total_sources"]

        default_by_id = {e["source_id"]: e for e in default_manifest["entries"]}
        switched_by_id = {e["source_id"]: e for e in switched_manifest["entries"]}

        # 地区无关字段（source_id / stage / subject / knowledge_point）全量不变
        for sid, base_entry in default_by_id.items():
            other = switched_by_id[sid]
            assert other["stage"] == base_entry["stage"]
            assert other["subject"] == base_entry["subject"]
            assert other["knowledge_point"] == base_entry["knowledge_point"]

        # 被覆盖的高中生物/高中化学版本随 profile 切换，未覆盖的小学英语仍继承
        assert switched_by_id["gen_hig_bio_02.txt"]["edition"] == "人教版"
        assert (
            switched_by_id["gen_hig_bio_02.txt"]["display_name"]
            == "高中生物 · 人教版 — 细胞的结构与功能"
        )
        assert switched_by_id["gen_hig_che_04.txt"]["edition"] == "人教版"
        assert switched_by_id["gen_ele_eng_15.txt"]["edition"] == "人教版（PEP）"
        # 表外学科（小学奥数）依然不带版本
        assert switched_by_id["gen_ele_oly_16.txt"]["edition"] is None
        assert switched_by_id["gen_ele_oly_16.txt"]["display_name"] == "小学奥数 — 浓度问题"

    def test_all_11_zhejiang_city_profiles_and_registry(self):
        expected_cities = {
            "zhejiang_wenzhou",
            "zhejiang_hangzhou",
            "zhejiang_ningbo",
            "zhejiang_shaoxing",
            "zhejiang_huzhou",
            "zhejiang_jiaxing",
            "zhejiang_jinhua",
            "zhejiang_quzhou",
            "zhejiang_zhoushan",
            "zhejiang_taizhou",
            "zhejiang_lishui",
        }
        registry = load_edition_profile_registry(DEFAULT_REGISTRY_PATH)
        assert registry["default_profile"] == "zhejiang_wenzhou"

        registered_ids = list_registered_profile_ids(DEFAULT_REGISTRY_PATH)
        assert len(registered_ids) == 11
        assert set(registered_ids) == expected_cities

        defaults = [p for p in registry["profiles"] if p.get("is_default")]
        assert len(defaults) == 1
        assert defaults[0]["profile_id"] == "zhejiang_wenzhou"

        # Every profile file exists, loads cleanly, and satisfies exact provincial diff rules
        bnu_ele_math = {"zhejiang_jinhua", "zhejiang_quzhou", "zhejiang_lishui"}
        fltrp_mid_eng = {
            "zhejiang_wenzhou",
            "zhejiang_jiaxing",
            "zhejiang_jinhua",
            "zhejiang_quzhou",
        }

        for item in registry["profiles"]:
            pid = item["profile_id"]
            file_path = DEFAULT_PROFILES_DIR / item["file"]
            assert file_path.is_file(), f"Missing profile file: {file_path}"
            assert item["region"]
            assert item["diff_from_wenzhou"]

            loaded = load_edition_profile(pid)
            assert loaded["profile_id"] == pid

            # 1. 小学数学：金华/衢州/丽水=北师大版，其余人教版
            expected_ele_math = "北师大版" if pid in bnu_ele_math else "人教版"
            assert lookup_edition_in_profile("小学", "数学", loaded) == expected_ele_math

            # 2. 初中科学：宁波=华师大版，其余浙教版
            expected_mid_sci = "华师大版" if pid == "zhejiang_ningbo" else "浙教版"
            assert lookup_edition_in_profile("初中", "科学", loaded) == expected_mid_sci

            # 3. 初中英语：温州/嘉兴/金华/衢州=外研版，其余人教版
            expected_mid_eng = "外研版" if pid in fltrp_mid_eng else "人教版"
            assert lookup_edition_in_profile("初中", "英语", loaded) == expected_mid_eng

            # 4. 高中地理：宁波=人教版，其余湘教版
            expected_hig_geo = "人教版" if pid == "zhejiang_ningbo" else "湘教版"
            assert lookup_edition_in_profile("高中", "地理", loaded) == expected_hig_geo

            # 5. 其余学科全省统一沿用温州口径
            assert lookup_edition_in_profile("高中", "生物", loaded) == "浙科版"
            assert lookup_edition_in_profile("高中", "化学", loaded) == "苏教版"
            assert lookup_edition_in_profile("高中", "数学", loaded) == "人教A版"
            assert lookup_edition_in_profile("小学", "英语", loaded) == "人教版（PEP）"
            assert lookup_edition_in_profile("小学", "科学", loaded) == "教科版"
            assert lookup_edition_in_profile("小学", "奥数", loaded) is None

        # 杭州 profile 备注明确记录余杭等区县小学数学北师大情况
        hz_raw = json.loads(
            (DEFAULT_PROFILES_DIR / "zhejiang_hangzhou.json").read_text(encoding="utf-8")
        )
        assert "余杭" in hz_raw.get("notes", "")
        assert "北师大" in hz_raw.get("notes", "")

    def test_runtime_env_profile_overlay_and_invalid_profile_fail_fast(self, monkeypatch):
        clear_manifest_cache()

        # 1. Default (Wenzhou)
        monkeypatch.delenv(EDITION_PROFILE_ENV_VAR, raising=False)
        geo_wz = resolve_source_display_metadata("gen_hig_geo_03.txt")
        sci_wz = resolve_source_display_metadata("20_初中科学综合.txt")
        mat_wz = resolve_source_display_metadata("01_分数初步.txt")
        assert geo_wz["edition"] == "湘教版"
        assert "高中地理 · 湘教版" in geo_wz["display_name"]
        assert sci_wz["edition"] == "浙教版"
        assert sci_wz["display_name"] == "初中科学 · 浙教版 — 跨学科知识"
        assert mat_wz["edition"] == "人教版"
        assert mat_wz["display_name"] == "小学数学 · 人教版 — 分数初步"

        # 2. Runtime switch to Ningbo (NO manifest regeneration needed!)
        monkeypatch.setenv(EDITION_PROFILE_ENV_VAR, "zhejiang_ningbo")
        geo_nb = resolve_source_display_metadata("gen_hig_geo_03.txt")
        sci_nb = resolve_source_display_metadata("20_初中科学综合.txt")
        assert geo_nb["edition"] == "人教版"
        assert "高中地理 · 人教版" in geo_nb["display_name"]
        assert geo_nb["knowledge_point"] == geo_wz["knowledge_point"]
        assert sci_nb["edition"] == "华师大版"
        assert sci_nb["display_name"] == "初中科学 · 华师大版 — 跨学科知识"

        # 3. Runtime switch to Jinhua (小学数学 -> 北师大版)
        monkeypatch.setenv(EDITION_PROFILE_ENV_VAR, "zhejiang_jinhua")
        mat_jh = resolve_source_display_metadata("01_分数初步.txt")
        assert mat_jh["edition"] == "北师大版"
        assert mat_jh["display_name"] == "小学数学 · 北师大版 — 分数初步"

        # 4. Invalid profile fails fast with clear error listing available profiles
        monkeypatch.setenv(EDITION_PROFILE_ENV_VAR, "zhejiang_nonexistent")
        with pytest.raises(ValueError, match="Invalid textbook edition profile") as exc_info:
            get_active_edition_profile()
        assert "zhejiang_wenzhou" in str(exc_info.value)
        assert "zhejiang_ningbo" in str(exc_info.value)

        monkeypatch.delenv(EDITION_PROFILE_ENV_VAR, raising=False)
        clear_manifest_cache()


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
