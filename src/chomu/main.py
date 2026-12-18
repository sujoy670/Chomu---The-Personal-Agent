"""Chomu CLI entrypoint (Phase 1: config, platform, and environment diagnostics)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import Sequence

from chomu import __version__
from chomu.config import ProfileName, load_config
from chomu.errors import ChomuError
from chomu.platform import detect_platform
from chomu.telemetry import get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chomu", description="Chomu Personal AI Agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--profile",
        choices=("low", "balanced", "performance"),
        default=None,
        help="Override active hardware performance profile.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration, paths, hardware, audio, and OS dependencies.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print diagnostic output as JSON.",
    )
    return parser


def run_check(profile: ProfileName | None = None, as_json: bool = False) -> int:
    """Validate configuration, initialize runtime dirs, and run platform diagnostics."""
    cfg = load_config(profile_override=profile)
    platform_adapter = detect_platform()
    platform_adapter.ensure_runtime_dirs((cfg.data_path, cfg.logs_path, cfg.models_path))

    logger = get_logger(
        logs_dir=cfg.logs_path,
        level=cfg.logging.level,
        redact=cfg.logging.redact_secrets,
    )
    logger.info(
        "chomu_startup_check",
        extra={"extra_data": {"profile": cfg.app.active_profile, "platform": platform_adapter.name}},
    )

    report = platform_adapter.collect_system_report()
    summary = {
        "app": cfg.app.name,
        "version": __version__,
        "project_root": str(cfg.project_root),
        "active_profile": cfg.app.active_profile,
        "profile_limits": cfg.current_profile.model_dump(),
        "llm_local_only": cfg.llm.local_only,
        "pin_enabled_for_sensitive": cfg.security.pin.enabled_for_sensitive,
        "cloud_api_key_configured": cfg.get_cloud_api_key() is not None,
        "system": asdict(report),
    }

    if as_json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"{cfg.app.name} v{__version__} ({report.distro})")
        print(f"Root:    {cfg.project_root}")
        print(
            f"Profile: {cfg.app.active_profile} "
            f"(max_ram={cfg.current_profile.max_ram_mb}MB, "
            f"threads={cfg.current_profile.cpu_threads}, "
            f"llm={cfg.current_profile.llm_model})"
        )
        print(
            f"System:  {report.cpu_logical_cores} threads | "
            f"RAM {report.ram_available_gb}/{report.ram_total_gb} GiB free"
        )
        print(
            f"Audio:   {report.audio_backend} | "
            f"mic={'ok' if report.audio_input_available else 'missing'} | "
            f"speaker={'ok' if report.audio_output_available else 'missing'}"
        )
        deps_str = ", ".join(f"{k}={'ok' if v else 'missing'}" for k, v in report.dependencies.items())
        print(f"Deps:    {deps_str}")
        if report.warnings:
            for warn in report.warnings:
                print(f"Warning: {warn}")

    logger.info("chomu_shutdown_check")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_check(profile=args.profile, as_json=args.json)
    except ChomuError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
