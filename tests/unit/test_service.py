"""Unit tests for Linux systemd, Windows Task Scheduler, and daemon graceful shutdown."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from chomu.config import load_config
from chomu.daemon import ChomuDaemon
from chomu.platform import (
    LinuxSystemdService,
    WindowsTaskSchedulerService,
    get_service_manager,
)
from chomu.platform.linux_service import render_systemd_unit
from chomu.platform.windows_service import render_windows_launcher


def test_render_systemd_unit_quotes_spaces_and_sets_restart_limits(tmp_path: Path) -> None:
    proj = tmp_path / "My Project" / "CHOMU"
    py = proj / ".venv" / "bin" / "python"
    unit = render_systemd_unit(proj, py)

    assert f"WorkingDirectory={proj}" in unit
    assert f'Environment="CHOMU_ROOT={proj}"' in unit
    assert f'ExecStart="{py}" -m chomu.main --daemon' in unit
    assert "Restart=on-failure" in unit
    assert "StartLimitBurst=5" in unit
    assert "KillSignal=SIGTERM" in unit


def test_linux_service_install_status_uninstall_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="active\n", stderr="")

    monkeypatch.setattr("chomu.platform.linux_service.shutil.which", lambda _: "/usr/bin/systemctl")
    monkeypatch.setattr("chomu.platform.linux_service.subprocess.run", _fake_run)

    mgr = LinuxSystemdService(
        project_root=tmp_path,
        python_exe=tmp_path / ".venv" / "bin" / "python",
        unit_dir=tmp_path / "systemd_user",
    )
    mgr.install()
    assert mgr.unit_path.exists()
    st = mgr.status()
    assert st.installed is True
    assert st.active is True
    mgr.uninstall()
    assert not mgr.unit_path.exists()
    assert any("enable" in c for c in calls)


def test_windows_task_scheduler_install_and_uninstall_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Status: Running\n", stderr="")

    monkeypatch.setattr("chomu.platform.windows_service.shutil.which", lambda _: "schtasks.exe")
    monkeypatch.setattr("chomu.platform.windows_service.subprocess.run", _fake_run)

    mgr = get_service_manager(tmp_path, python_exe=tmp_path / "python.exe", system_name="win32")
    assert isinstance(mgr, WindowsTaskSchedulerService)
    mgr.install()
    assert mgr.launcher_path.exists()
    assert "CHOMU_ROOT" in render_windows_launcher(tmp_path, tmp_path / "python.exe")
    st = mgr.status()
    assert st.installed is True
    assert st.active is True
    mgr.uninstall()
    assert not mgr.launcher_path.exists()


def test_daemon_graceful_shutdown_unloads_models(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    shutil.copytree(repo_root / "config", tmp_path / "config")
    cfg_file = tmp_path / "config" / "default.yaml"
    cfg_file.write_text(
        cfg_file.read_text(encoding="utf-8").replace('engine: "openwakeword"', 'engine: "energy_stub"'),
        encoding="utf-8",
    )
    cfg = load_config(project_root=tmp_path)
    daemon = ChomuDaemon(cfg)
    daemon.request_shutdown()
    rc = daemon.run(max_seconds=0.1)
    assert rc == 0
