"""Tests for portable configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from chomu.config import load_config
from chomu.errors import ConfigError


def _copy_config_tree(tmp_path: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    return tmp_path


def test_loads_default_config_and_resolves_relative_paths(tmp_path: Path) -> None:
    root = _copy_config_tree(tmp_path)
    cfg = load_config(project_root=root)

    assert cfg.app.name == "Chomu"
    assert cfg.app.active_profile == "balanced"
    assert cfg.llm.local_only is True
    assert cfg.llm.require_permission_for_cloud is True
    assert cfg.security.pin.enabled_for_sensitive is True
    assert cfg.privacy.store_raw_audio is False
    assert cfg.privacy.default_long_term_memory is False
    assert cfg.data_path == (root / "data").resolve()
    assert cfg.logs_path == (root / "logs").resolve()
    assert cfg.models_path == (root / "models").resolve()


def test_profile_override(tmp_path: Path) -> None:
    root = _copy_config_tree(tmp_path)
    cfg = load_config(project_root=root, profile_override="low")
    assert cfg.app.active_profile == "low"
    assert cfg.current_profile.stt_model == "tiny"
    assert cfg.current_profile.cpu_threads == 2


def test_rejects_absolute_and_escaping_paths(tmp_path: Path) -> None:
    root = _copy_config_tree(tmp_path)
    cfg = load_config(project_root=root)

    with pytest.raises(ConfigError):
        cfg.resolve_path("/etc/passwd")
    with pytest.raises(ConfigError):
        cfg.resolve_path("../outside")


def test_missing_or_invalid_yaml_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(project_root=tmp_path)

    bad_dir = tmp_path / "config"
    bad_dir.mkdir()
    (bad_dir / "default.yaml").write_text(":::invalid: [yaml", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(project_root=tmp_path)


def test_reads_cloud_key_from_env_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy_config_tree(tmp_path)
    cfg = load_config(project_root=root)
    monkeypatch.delenv("CHOMU_CLOUD_API_KEY", raising=False)
    assert cfg.get_cloud_api_key() is None

    monkeypatch.setenv("CHOMU_CLOUD_API_KEY", "sk-test-secret-12345")
    assert cfg.get_cloud_api_key() == "sk-test-secret-12345"
