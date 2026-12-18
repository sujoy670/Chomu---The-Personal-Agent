"""CPU thread budgeting and RAM/CPU monitoring for 8GB-RAM laptops."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
import os
from typing import Callable, Iterable

import psutil


def apply_thread_limits(cpu_threads: int) -> None:
    """Cap BLAS/OpenMP worker threads to keep desktop usage responsive."""
    val = str(max(1, cpu_threads))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = val


@dataclass(frozen=True)
class ResourceSnapshot:
    process_rss_mb: float
    system_ram_available_mb: float
    system_ram_percent: float
    cpu_percent: float


class ResourceMonitor:
    """Tracks process RSS and system RAM, triggering lazy unloads under pressure."""

    def __init__(
        self,
        max_process_ram_mb: int,
        min_system_free_mb: float = 512.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self.max_process_ram_mb = max_process_ram_mb
        self.min_system_free_mb = min_system_free_mb
        self._logger = logger
        self._process = psutil.Process(os.getpid())

    def snapshot(self) -> ResourceSnapshot:
        rss_mb = round(self._process.memory_info().rss / (1024 * 1024), 1)
        vm = psutil.virtual_memory()
        avail_mb = round(vm.available / (1024 * 1024), 1)
        cpu = round(self._process.cpu_percent(interval=None), 1)
        return ResourceSnapshot(
            process_rss_mb=rss_mb,
            system_ram_available_mb=avail_mb,
            system_ram_percent=float(vm.percent),
            cpu_percent=cpu,
        )

    def is_under_pressure(self, snap: ResourceSnapshot | None = None) -> bool:
        current = snap or self.snapshot()
        return (
            current.process_rss_mb > self.max_process_ram_mb
            or current.system_ram_available_mb < self.min_system_free_mb
        )

    def enforce_budget(
        self,
        unload_callbacks: Iterable[Callable[[], None]] = (),
        idle_checks: Iterable[Callable[[], bool]] = (),
    ) -> ResourceSnapshot:
        """Run idle unloads and force model eviction if RAM budget is exceeded."""
        for idle_fn in idle_checks:
            idle_fn()

        snap = self.snapshot()
        if self.is_under_pressure(snap):
            for unload_fn in unload_callbacks:
                unload_fn()
            gc.collect()
            after = self.snapshot()
            if self._logger:
                self._logger.warning(
                    "resource_pressure_unload",
                    extra={
                        "extra_data": {
                            "before_rss_mb": snap.process_rss_mb,
                            "after_rss_mb": after.process_rss_mb,
                            "sys_avail_mb": after.system_ram_available_mb,
                            "budget_mb": self.max_process_ram_mb,
                        }
                    },
                )
            return after
        return snap
