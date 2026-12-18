"""CLI integration smoke tests for Phase 1 diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from chomu.main import main


def test_cli_check_json_runs_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    monkeypatch.setenv("CHOMU_ROOT", str(tmp_path))

    rc = main(["--profile", "low", "--check", "--json"])
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["app"] == "Chomu"
    assert payload["active_profile"] == "low"
    assert payload["llm_local_only"] is True
    assert payload["pin_enabled_for_sensitive"] is True
    assert (tmp_path / "logs" / "chomu.jsonl").exists()
