"""HTTP 路由层测试：/api/vqa 拍题闭环 + 校验明细透传 + 识别为空降级。

用 FastAPI TestClient 直连真实路由，视觉管线替换为假桩（不下载 CLIP、不调 VLM）。
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import frontend.server as server  # noqa: E402

from kag_pro.core.multimodal_pipeline import MultimodalQueryResult  # noqa: E402

UPLOADS = Path(server.__file__).resolve().parent / "uploads"


class _FakePipeline:
    """记录调用参数的假管线，直接返回预设结果。"""

    def __init__(self, result: MultimodalQueryResult):
        self._result = result
        self.calls: list[dict] = []

    def solve_from_image(self, **kwargs) -> MultimodalQueryResult:
        self.calls.append(kwargs)
        return self._result


@pytest.fixture
def image_file():
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{uuid.uuid4()}.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    try:
        yield path.stem
    finally:
        path.unlink(missing_ok=True)


@pytest.fixture
def client():
    with TestClient(server.app) as c:
        yield c


def test_vqa_returns_rag_sources_and_contradiction_details(client, image_file, monkeypatch):
    result = MultimodalQueryResult(
        question="求解一元二次方程 x^2-5x+6=0",
        answer="x=2 或 x=3。判别式为 1。",
        stage="high_school",
        sources=[
            {"text": "一元二次方程求根公式……", "source": "math_必修1.pdf", "score": 0.83},
        ],
        kg_enrichment={"concepts": ["一元二次方程"]},
        verification={
            "faith_score": 0.633,
            "verdict": "MEDIUM",
            "details": "2/3 supported, 0 neutral, 1 contradicted",
            "supported": [{"claim": "x=2 或 x=3"}, {"claim": "系数为 1, -5, 6"}],
            "unsupported": [],
            "contradicted": [{"claim": "判别式为 5", "evidence": "Δ=b²-4ac=1"}],
        },
        timings={"vlm_extract_ms": 812.4, "retrieval_ms": 41.0, "total_ms": 1500.2},
        error=None,
    )
    fake = _FakePipeline(result)
    monkeypatch.setattr(server, "get_vl_pipeline", lambda: fake)

    resp = client.post("/api/vqa", json={"image_id": image_file, "question": "这题怎么做"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"].startswith("x=2")
    assert body["sources"][0]["source"] == "math_必修1.pdf"
    assert body["timings"]["vlm_extract_ms"] == 812.4
    v = body["verification"]
    assert v["verdict"] == "MEDIUM"
    assert v["supported_count"] == 2
    assert v["contradicted_count"] == 1
    assert v["contradicted_claims"] == ["判别式为 5"]
    assert v["total_claims"] == 3
    assert fake.calls[0]["verify"] is True


def test_vqa_degrades_when_vlm_extracts_nothing(client, image_file, monkeypatch):
    result = MultimodalQueryResult(
        question="",
        answer="",
        stage="unknown",
        sources=[],
        error="vlm_extract_empty",
    )
    fake = _FakePipeline(result)
    monkeypatch.setattr(server, "get_vl_pipeline", lambda: fake)

    resp = client.post("/api/vqa", json={"image_id": image_file})

    assert resp.status_code == 422
    assert "vlm_extract_empty" in resp.json()["detail"]
