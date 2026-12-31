"""Tests for the stateless OpenAI-compatible `/api/models` proxy helper & endpoint."""

from __future__ import annotations

import io
import json
import os
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from kag_pro.core.model_proxy import (
    ModelProxyError,
    extract_model_ids,
    fetch_openai_compatible_models,
    redact_api_secret,
    validate_https_base_url,
)


def test_validate_https_base_url_normalizes_and_blocks_ssrf():
    assert (
        validate_https_base_url("https://api.deepseek.com/v1/")
        == "https://api.deepseek.com/v1"
    )
    assert (
        validate_https_base_url("https://api.deepseek.com/v1/chat/completions")
        == "https://api.deepseek.com/v1"
    )
    assert (
        validate_https_base_url("https://api.deepseek.com/v1/models")
        == "https://api.deepseek.com/v1"
    )

    for bad in (
        "http://api.deepseek.com/v1",
        "https://localhost/v1",
        "https://127.0.0.1/v1",
        "https://169.254.169.254/latest",
        "https://user:pass@api.deepseek.com/v1",
        "https://api.deepseek.com/v1?api_key=abc",
    ):
        with pytest.raises(ModelProxyError) as exc_info:
            validate_https_base_url(bad)
        assert exc_info.value.status_code == 400


def test_extract_model_ids_parses_openai_and_deduplicates():
    payload = {
        "object": "list",
        "data": [
            {"id": "deepseek-reasoner", "object": "model"},
            {"id": "deepseek-chat", "object": "model"},
            {"id": "deepseek-chat", "object": "model"},
            {"id": "  "},
        ],
    }
    assert extract_model_ids(payload) == ["deepseek-chat", "deepseek-reasoner"]


def test_fetch_models_forwards_header_only_and_redacts_errors():
    fake_secret = "sk-proxysecretvalue999888777"

    # Empty key rejected with 401
    with pytest.raises(ModelProxyError) as missing_exc:
        fetch_openai_compatible_models(
            base_url="https://api.deepseek.com/v1", api_key=""
        )
    assert missing_exc.value.status_code == 401

    # Success path verifies URL & Authorization header
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.read.return_value = json.dumps(
        {"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]}
    ).encode("utf-8")

    captured_requests = []

    def fake_urlopen(req, timeout=15):
        captured_requests.append((req, timeout))
        return mock_resp

    with (
        patch("kag_pro.core.model_proxy.socket.getaddrinfo", return_value=[]),
        patch("kag_pro.core.model_proxy.urllib.request.urlopen", side_effect=fake_urlopen),
    ):
        models = fetch_openai_compatible_models(
            base_url="https://api.deepseek.com/v1",
            api_key=fake_secret,
        )

    assert models == ["deepseek-chat", "deepseek-reasoner"]
    assert len(captured_requests) == 1
    req, _ = captured_requests[0]
    assert req.full_url == "https://api.deepseek.com/v1/models"
    assert req.get_header("Authorization") == f"Bearer {fake_secret}"

    # Error echo redacts secret strictly
    err_fp = io.BytesIO(f"Invalid key {fake_secret} in Bearer {fake_secret}".encode("utf-8"))
    http_err = urllib.error.HTTPError(
        url="https://api.deepseek.com/v1/models",
        code=500,
        msg="Server Error",
        hdrs=None,  # type: ignore[arg-type]
        fp=err_fp,
    )
    with (
        patch("kag_pro.core.model_proxy.socket.getaddrinfo", return_value=[]),
        patch("kag_pro.core.model_proxy.urllib.request.urlopen", side_effect=http_err),
    ):
        with pytest.raises(ModelProxyError) as err_exc:
            fetch_openai_compatible_models(
                base_url="https://api.deepseek.com/v1",
                api_key=fake_secret,
            )

    assert fake_secret not in err_exc.value.detail
    assert "sk-proxy" not in err_exc.value.detail
    assert redact_api_secret(f"Bearer {fake_secret}", fake_secret).find(fake_secret) == -1


def test_fastapi_models_endpoint_stateless_proxy():
    import frontend.server as server_mod
    from fastapi.testclient import TestClient

    env_before = os.environ.get("OPENAI_API_KEY")
    client = TestClient(server_mod.app)

    with patch(
        "frontend.server.fetch_openai_compatible_models",
        return_value=["deepseek-chat", "deepseek-reasoner"],
    ) as mock_fetch:
        resp = client.post(
            "/api/models",
            json={"base_url": "https://api.deepseek.com/v1"},
            headers={"X-LLM-API-Key": "sk-header-only-token"},
        )

    assert resp.status_code == 200
    assert resp.json() == {"models": ["deepseek-chat", "deepseek-reasoner"]}
    mock_fetch.assert_called_once_with(
        base_url="https://api.deepseek.com/v1",
        api_key="sk-header-only-token",
    )
    assert os.environ.get("OPENAI_API_KEY") == env_before
