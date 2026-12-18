"""Unit tests for ResourceMonitor, thread budgeting, and rotating secret-safe logs."""

from __future__ import annotations

import os
from pathlib import Path

from chomu.telemetry import ResourceMonitor, apply_thread_limits, get_logger


def test_apply_thread_limits_sets_blas_openmp_env(monkeypatch) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    apply_thread_limits(4)
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
    assert os.environ["MKL_NUM_THREADS"] == "4"
    assert os.environ["NUMEXPR_NUM_THREADS"] == "4"


def test_resource_monitor_triggers_unload_when_over_budget(tmp_path: Path) -> None:
    logger = get_logger(logs_dir=tmp_path, level="INFO", redact=True, name="chomu.mon.test")
    # Tiny 1 MB process budget forces pressure detection cleanly
    mon = ResourceMonitor(max_process_ram_mb=1, min_system_free_mb=64.0, logger=logger)
    unloaded = []
    idle_checked = []

    snap = mon.enforce_budget(
        unload_callbacks=[lambda: unloaded.append("evicted")],
        idle_checks=[lambda: idle_checked.append("checked") or False],
    )
    assert idle_checked == ["checked"]
    assert unloaded == ["evicted"]
    assert snap.process_rss_mb > 1
    assert "resource_pressure_unload" in (tmp_path / "chomu.jsonl").read_text(encoding="utf-8")


def test_rotating_logger_rotates_and_keeps_redaction(tmp_path: Path) -> None:
    logger = get_logger(
        logs_dir=tmp_path,
        level="INFO",
        redact=True,
        name="chomu.rot.test",
        max_bytes=1024,
        backup_count=2,
    )
    for i in range(40):
        logger.info(f"turn_{i} pin=9999 sk-secret-token-12345678")

    rotated = list(tmp_path.glob("chomu.jsonl*"))
    assert len(rotated) >= 2
    for path in rotated:
        content = path.read_text(encoding="utf-8")
        assert "9999" not in content
        assert "sk-secret-token-12345678" not in content
