"""Entrypoint wiring: the processor contract is honoured before any LLM work."""
from __future__ import annotations

import pytest

from scout import main as entry


@pytest.fixture(autouse=True)
def processor_env(monkeypatch, tmp_path):
    monkeypatch.setenv("INPUT_DIR", str(tmp_path / "in"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LLM_GOVERNOR_FUNCTION_NAME", "governor-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8765")
    monkeypatch.delenv("DEPLOYMENT_MODE", raising=False)


def test_missing_seed_doi_exits_before_any_network_call(monkeypatch, capsys):
    monkeypatch.delenv("SEED_DOI", raising=False)
    assert entry.main() == 2
    assert "SEED_DOI" in capsys.readouterr().err


def test_exit_zero_on_error_keeps_a_failed_run_uploadable(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SEED_DOI", raising=False)
    monkeypatch.setenv("VP_EXIT_ZERO_ON_ERROR", "true")
    assert entry.run() == 0
    marker = (tmp_path / "out" / "FAILED.txt").read_text()
    assert "stage: scout" in marker and "exit_code: 2" in marker
    assert "SEED_DOI" in capsys.readouterr().err


def test_a_failed_run_exits_non_zero_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("SEED_DOI", raising=False)
    monkeypatch.delenv("VP_EXIT_ZERO_ON_ERROR", raising=False)
    assert entry.run() == 2
    assert not (tmp_path / "out" / "FAILED.txt").exists()
