"""Portability tests: zero hardcoded user paths and relocated-copy execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil

import pytest

from chomu.main import main

_FORBIDDEN_PATH_RE = re.compile(r"(/home/[a-zA-Z0-9_-]+|C:\\\\Users\\\\|C:/Users/)")


def test_no_hardcoded_user_paths_in_source_config_or_scripts() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    scan_dirs = [repo_root / "src", repo_root / "config", repo_root / "scripts"]
    offenders: list[str] = []

    for root in scan_dirs:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".sh", ".ps1"}:
                text = path.read_text(encoding="utf-8", errors="replace")
                if _FORBIDDEN_PATH_RE.search(text):
                    offenders.append(str(path.relative_to(repo_root)))

    assert offenders == [], f"Hardcoded user paths found in: {offenders}"


def test_relocated_project_copy_with_spaces_runs_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    relocated = tmp_path / "Portable Copy" / "CHOMU Agent"
    shutil.copytree(repo_root / "config", relocated / "config")
    shutil.copy2(repo_root / "pyproject.toml", relocated / "pyproject.toml")

    monkeypatch.setenv("CHOMU_ROOT", str(relocated))
    rc = main(["--check", "--json"])
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["project_root"]) == relocated.resolve()
    assert (relocated / "data").is_dir()
    assert (relocated / "logs" / "chomu.jsonl").is_file()
    assert (relocated / "models").is_dir()
