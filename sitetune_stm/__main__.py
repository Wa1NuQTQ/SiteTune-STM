from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path

from sitetune_stm.config import AppConfig
from sitetune_stm.runtime import application_root, config_file
from sitetune_stm.domain.serialization import diagnostic_value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiteTune-STM desktop and read-only STM diagnostics")
    parser.add_argument("command", nargs="?", choices=("desktop", "diagnostics"), default="desktop")
    parser.add_argument("--config", type=Path,
                        help="Runtime TOML; relative data and model paths use its directory")
    parser.add_argument("--host", help="Override the configured Nanonis host")
    parser.add_argument("--port", type=int, help="Override the configured measurement port")
    parser.add_argument("--iv-live-port", type=int, help="Override the configured I-V live read port")
    parser.add_argument("--iv-stop-port", type=int, help="Override the configured I-V stop port")
    parser.add_argument("--simulator", action="store_true",
                        help="Legacy Simulator mode (unavailable with the current device controller)")
    parser.add_argument("--operator-read-confirmed", action="store_true",
                        help="Operator has confirmed hardware is ready for read-only queries")
    parser.add_argument("--actual-build", type=int,
                        help="RT Engine build verified in the device Nanonis About screen")
    parser.add_argument("--version-evidence",
                        help="Actual version and source of operator confirmation for this instrument")
    parser.add_argument("--output", type=Path,
                        help="Save the full read-only capture, including partial results and errors")
    parser.add_argument("--amplifier-evidence",
                        help="Operator-verified actual amplifier gain and source; records evidence only")
    args = parser.parse_args(argv)
    path = args.config.resolve() if args.config is not None else config_file(application_root())
    if args.config is not None and not path.is_file():
        parser.error(f"Runtime configuration file does not exist: {path}")
    try:
        config = AppConfig.load(path)
        overrides = {name: getattr(args, name) for name in ("host", "port", "iv_live_port", "iv_stop_port")
                     if getattr(args, name) is not None}
        if args.actual_build is not None:
            overrides["nanonis_version"] = args.actual_build
        if args.simulator:
            overrides["connection_mode"] = "simulator"
        config = replace(config, **overrides)
        config.require_supported_endpoint()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.command == "desktop":
        if args.version_evidence is not None and (args.actual_build is None or not args.version_evidence.strip()):
            parser.error("Verify the build in About, then supply --actual-build and nonempty --version-evidence")
        from sitetune_stm.app import main as desktop_main

        return desktop_main(config=config, config_path=path, version_evidence=args.version_evidence)
    from sitetune_stm.bootstrap import build_device_service
    from sitetune_stm.device.diagnostics import read_device_report

    try:
        if not args.operator_read_confirmed:
            raise PermissionError("Confirm that the instrument is ready for read-only diagnostics using --operator-read-confirmed")
        if args.actual_build is None or not args.version_evidence or not args.version_evidence.strip():
            raise PermissionError("Verify the build in About and supply --actual-build and --version-evidence")
        report = read_device_report(
            build_device_service(config), operator_read_confirmed=args.operator_read_confirmed,
            actual_build=args.actual_build, version_evidence=args.version_evidence,
            amplifier_evidence=args.amplifier_evidence,
        )
    except Exception as error:
        report = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    report = diagnostic_value(report)
    if args.output is not None:
        try:
            output = args.output.resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                         allow_nan=False), encoding="utf-8")
        except OSError as error:
            report["ok"] = False
            report["output_error"] = str(error)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
