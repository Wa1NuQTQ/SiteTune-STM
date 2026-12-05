from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from sitetune_stm.config import AppConfig
from sitetune_stm.domain.serialization import diagnostic_value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SiteTune-STM desktop and read-only STM diagnostics")
    parser.add_argument("command", nargs="?", choices=("desktop", "diagnostics"), default="desktop")
    parser.add_argument("--host", default=AppConfig.host, help="Nanonis host (default: %(default)s)")
    parser.add_argument("--port", type=int, default=AppConfig.port,
                        help="Nanonis measurement port (default: %(default)s)")
    parser.add_argument("--iv-live-port", type=int, default=AppConfig.iv_live_port,
                        help="I–V live read port (default: %(default)s)")
    parser.add_argument("--iv-stop-port", type=int, default=AppConfig.iv_stop_port,
                        help="I–V stop port (default: %(default)s)")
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
    build = AppConfig.nanonis_version if args.actual_build is None else args.actual_build
    settings = dict(host=args.host, port=args.port, iv_live_port=args.iv_live_port,
                    iv_stop_port=args.iv_stop_port, nanonis_version=build)
    if args.command == "desktop":
        if args.version_evidence is not None and (args.actual_build is None or not args.version_evidence.strip()):
            parser.error("请核实 About 中的真实版本，同时提供 --actual-build 和非空的 --version-evidence")
        try:
            config = AppConfig(**settings)
        except ValueError as error:
            parser.error(str(error))
        from sitetune_stm.app import main as desktop_main

        return desktop_main(config=config, version_evidence=args.version_evidence)
    from sitetune_stm.bootstrap import build_device_service
    from sitetune_stm.device.diagnostics import read_device_report

    try:
        if not args.operator_read_confirmed:
            raise PermissionError("执行真机只读诊断前，操作人员须确认设备可读取：--operator-read-confirmed")
        if args.actual_build is None or not args.version_evidence or not args.version_evidence.strip():
            raise PermissionError("请核实 About 中的真实版本，提供 --actual-build 和 --version-evidence")
        config = AppConfig(**settings)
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
