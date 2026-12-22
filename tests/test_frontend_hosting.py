"""Tests for FastAPI frontend hosting, image file serving, and proactive image search."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
from frontend import server

_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?"
    b"\x00\x05\xfe\x02\xfeA\xe2\x1b\x8c\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_health_probes_always_ok(monkeypatch, tmp_path: Path):
    """Liveness and API health probes work regardless of frontend/dist state."""
    monkeypatch.setattr(server, "DIST_DIR", tmp_path / "missing-dist")
    client = TestClient(server.app)

    assert client.get("/health").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}


def test_fallback_to_legacy_index_when_dist_missing(monkeypatch, tmp_path: Path):
    """When frontend/dist/index.html is absent, / serves legacy frontend/index.html."""
    monkeypatch.setattr(server, "DIST_DIR", tmp_path / "no-dist")
    client = TestClient(server.app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    # Legacy single-file frontend must remain intact as fallback
    legacy_path = Path(server.__file__).resolve().parent / "index.html"
    assert legacy_path.is_file()
    assert resp.text == legacy_path.read_text(encoding="utf-8")

    # Unknown routes still 404 when dist is missing
    assert client.get("/nonexistent-route").status_code == 404


def test_serves_built_dist_and_spa_routes_when_dist_present(monkeypatch, tmp_path: Path):
    """When frontend/dist/index.html exists, / and SPA routes serve it while /api/* stays protected."""
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    built_html = "<!doctype html><html><body><div id='root'>KAG-PRO-SPA</div></body></html>"
    (dist_dir / "index.html").write_text(built_html, encoding="utf-8")
    (dist_dir / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")

    monkeypatch.setattr(server, "DIST_DIR", dist_dir)
    client = TestClient(server.app)

    # Root serves built SPA
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "KAG-PRO-SPA" in root_resp.text

    # Static file inside dist/ is served directly
    icon_resp = client.get("/favicon.svg")
    assert icon_resp.status_code == 200
    assert "<svg>" in icon_resp.text

    # Client-side SPA route falls back to dist/index.html
    spa_resp = client.get("/chat/session-123")
    assert spa_resp.status_code == 200
    assert "KAG-PRO-SPA" in spa_resp.text

    # Unknown /api/* route must still return 404 JSON, never index.html
    api_404 = client.get("/api/does-not-exist")
    assert api_404.status_code == 404
    assert api_404.json()["detail"] == "Not Found"


def test_real_dist_assets_served_if_built():
    """If frontend/dist has been built on disk, / and /assets/* return 200."""
    dist_dir = Path(server.__file__).resolve().parent / "dist"
    if not (dist_dir / "index.html").is_file():
        return

    client = TestClient(server.app)
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert '<div id="root"></div>' in root_resp.text

    assets_dir = dist_dir / "assets"
    asset_files = list(assets_dir.glob("*")) if assets_dir.is_dir() else []
    assert len(asset_files) > 0
    first_asset = asset_files[0]
    asset_resp = client.get(f"/assets/{first_asset.name}")
    assert asset_resp.status_code == 200


def test_upload_image_graceful_fallback_and_file_serving(monkeypatch, tmp_path: Path):
    """Upload succeeds without CLIP, writes sidecar, serves file, and blocks traversal."""
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setattr(server, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(server, "get_multimodal_pipeline", lambda: None)

    client = TestClient(server.app)

    # Upload PNG without CLIP pipeline available
    upload_resp = client.post(
        "/api/upload-image",
        files={"file": ("circuit_demo.png", _PNG_1X1, "image/png")},
        data={"description": "串联与并联电路示意图", "metadata_json": json.dumps({"subject": "物理"})},
    )
    assert upload_resp.status_code == 200
    body = upload_resp.json()
    assert body["success"] is True
    image_id = body["image_id"]

    # Sidecar written alongside image
    meta_path = uploads_dir / f"{image_id}.meta.json"
    assert meta_path.is_file()
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_data["description"] == "串联与并联电路示意图"
    assert meta_data["metadata"]["subject"] == "物理"

    # Normal image retrieval returns 200 and exact bytes
    file_resp = client.get(f"/api/images/{image_id}/file")
    assert file_resp.status_code == 200
    assert file_resp.content == _PNG_1X1

    # Missing image returns 404
    missing_resp = client.get("/api/images/nonexistent_id_123/file")
    assert missing_resp.status_code == 404

    # Path traversal attempts are rejected safely (400 or 404, never 200)
    traversal_encoded = client.get("/api/images/..%2Fserver/file")
    assert traversal_encoded.status_code in (400, 404)
    traversal_dot = client.get("/api/images/..secret/file")
    assert traversal_dot.status_code == 400


def test_search_images_by_text_empty_and_matching(monkeypatch, tmp_path: Path):
    """Proactive image search returns empty list safely and matches sidecar metadata by score."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    monkeypatch.setattr(server, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(server, "_multimodal_pipeline", None)

    client = TestClient(server.app)

    # Empty query and empty uploads dir both return 200 {"images": []}
    empty_q = client.post("/api/search-images-by-text", json={"query": "   "})
    assert empty_q.status_code == 200
    assert empty_q.json() == {"images": []}

    empty_dir = client.post("/api/search-images-by-text", json={"query": "牛顿第二定律受力分析"})
    assert empty_dir.status_code == 200
    assert empty_dir.json() == {"images": []}

    # Seed two images with sidecar metadata
    (uploads_dir / "img_force.png").write_bytes(_PNG_1X1)
    (uploads_dir / "img_force.meta.json").write_text(
        json.dumps(
            {
                "image_id": "img_force",
                "filename": "force_diagram.png",
                "description": "牛顿第二定律斜面受力分析示意图",
                "metadata": {"subject": "物理", "source": "人教版物理必修一"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (uploads_dir / "img_cell.png").write_bytes(_PNG_1X1)
    (uploads_dir / "img_cell.meta.json").write_text(
        json.dumps(
            {
                "image_id": "img_cell",
                "filename": "plant_cell.png",
                "description": "植物细胞叶绿体与线粒体结构图",
                "metadata": {"subject": "生物", "source": "人教版生物必修一"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Matching query returns only matching image above min_score
    hit_resp = client.post(
        "/api/search-images-by-text",
        json={"query": "牛顿第二定律受力分析", "subject": "物理", "top_k": 3, "min_score": 0.28},
    )
    assert hit_resp.status_code == 200
    images = hit_resp.json()["images"]
    assert len(images) == 1
    assert images[0]["image_id"] == "img_force"
    assert images[0]["url"] == "/api/images/img_force/file"
    assert images[0]["source"] == "人教版物理必修一"
    assert images[0]["score"] >= 0.28

    # Completely unrelated query returns empty list
    miss_resp = client.post(
        "/api/search-images-by-text",
        json={"query": "古诗词格律平仄规律", "top_k": 3, "min_score": 0.28},
    )
    assert miss_resp.status_code == 200
    assert miss_resp.json() == {"images": []}
