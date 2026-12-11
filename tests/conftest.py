"""Shared pytest fixtures — isolate persistent state from real dev data."""

import pytest


@pytest.fixture(autouse=True)
def _isolate_error_history(monkeypatch, tmp_path):
    """隔离错题历史与掌握度持久化文件，避免测试间/与开发数据互相污染。"""
    monkeypatch.setenv("ERROR_HISTORY_FILE", str(tmp_path / "error_history.json"))
    monkeypatch.setenv("MASTERY_STATE_FILE", str(tmp_path / "knowledge_state.json"))


@pytest.fixture(autouse=True)
def _no_dedicated_verifier_model(monkeypatch):
    """Tests inject judge fakes; a VERIFIER_MODEL from .env would replace them with a real client."""
    monkeypatch.delenv("VERIFIER_MODEL", raising=False)
