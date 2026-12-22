"""Tests for FastAPI frontend hosting (React dist/ serving + legacy index.html fallback)."""

from pathlib import Path

from fastapi.testclient import TestClient
from frontend import server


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
