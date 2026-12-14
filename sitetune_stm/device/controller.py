from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from copy import deepcopy
from functools import wraps
from datetime import datetime, timezone
from ipaddress import ip_address
import json
import logging
from pathlib import Path
from queue import SimpleQueue
import time
from collections.abc import Callable
from concurrent.futures import CancelledError
from threading import Event, RLock, Thread, local
from typing import Any
from uuid import uuid4

import numpy as np

from sitetune_stm.device.diagnostics import DiagnosticLog, diagnostic_value
from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.tip_recovery import (
    TIP_SHAPER_RECIPE_FIELDS as _TIP_SHAPER_RECIPE_FIELDS,
    tip_shaper_nominal_duration,
    tip_shaper_recipe as _tip_shaper_recipe,
    validate_tip_shaper_device as _tip_shaper_device,
)
from sitetune_stm.domain.workpoint import Workpoint, tip_lift_value

from nanonis.ExperimentClient import NanonisExperimentClient
from nanonis.nanonisTCP import NanonisCommandError
from sitetune_stm.domain.scan import ScanConfig
from sitetune_stm.device.scan_acquisition import (
    AcquiredScan, NativeScanAcquisition, align_scan_config as _align_scan_config, scan_buffer_tuple,
)
from sitetune_stm.device.scan_preview import NativeScanPreview
from sitetune_stm.device.spectroscopy import (
    FROZEN_Z_TOLERANCE_M, iv_frozen_z_matches, iv_snapshot_fingerprint, iv_snapshots_match,
    native_setting_writes, require_idle_linear_iv,
)
from sitetune_stm.domain.values import finite_float, integer_at_least
from sitetune_stm.device.discovery import (
    local_connection_owners, local_simulator_owns_port, ni_service_locator_state,
)


_logger = logging.getLogger(__name__)


@contextmanager
def _tip_position_preview(callback: Callable[[tuple[float, float]], None] | None):
    if callback is None:
        yield None
        return

    updates: SimpleQueue[tuple[float, float] | None] = SimpleQueue()
    expired = Event()

    def deliver():
        try:
            while (xy := updates.get()) is not None and not expired.is_set():
                callback(xy)
        except Exception:
            _logger.exception("Could not publish tip position preview")

    sender = Thread(target=deliver, name="tip-position-preview", daemon=True)
    try:
        sender.start()
    except RuntimeError:
        _logger.exception("Could not start tip position preview")
        yield None
        return
    try:
        yield updates.put
    finally:
        updates.put(None)
        sender.join(timeout=0.02)
        expired.set()


class TipShaperExecutionUnknown(RuntimeError):
    """A native Start may have run; its final device state needs human review."""

    def __init__(self, message: str, evidence: dict) -> None:
        super().__init__(message)
        self.evidence = deepcopy(evidence)


_TIP_SHAPER_BLOCKED_WRITES = frozenset({
    "acquire_scan", "move_tip", "set_z_feedback_enabled", "apply_workpoint",
    "prepare_iv_tip_lift", "restore_iv_tip_lift",
    "set_bias_voltage", "apply_voltage_pulse",
    "ensure_native_iv_module", "configure_native_iv",
    "start_native_bias_spectroscopy", "run_tip_shaper",
})


def _serialized(operation):
    @wraps(operation)
    def run(self, *args, **kwargs):
        with self._operation_lock:
            guard = getattr(self, "corral_guard", None)
            if guard and operation.__name__ in _TIP_SHAPER_BLOCKED_WRITES and not getattr(self._corral_access, "active", False):
                guard()
            unknown = getattr(self, "_tip_shaper_unknown", None)
            if unknown is not None and operation.__name__ in _TIP_SHAPER_BLOCKED_WRITES:
                raise TipShaperExecutionUnknown(
                    "针尖处理执行状态尚未核实，已阻止后续设备操作；请人工检查设备", unknown
                )
            depth = getattr(self, "_serialized_depth", 0)
            if depth == 0 and operation.__name__ != "is_connected":
                self.diagnostic_phase(operation.__name__)
            self._serialized_depth = depth + 1
            try:
                return operation(self, *args, **kwargs)
            finally:
                self._serialized_depth = depth

    return run


@dataclass(frozen=True)
class NanonisConnection:
    host: str = "127.0.0.1"
    port: int = 6501
    version: int = 13520
    connect_timeout: float = 5.0
    response_timeout: float = 10.0
    scan_timeout_ms: int = 600_000
    move_timeout_s: float = 120.0
    iv_live_port: int = 6502
    iv_stop_port: int = 6503

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("Nanonis host must be a non-empty string")
        object.__setattr__(self, "host", self.host.strip())
        try:
            address = ip_address(self.host)
        except ValueError:
            address = None
        if address is not None and address.version == 6 and not address.is_loopback:
            raise ValueError(
                "The existing Nanonis TCP client supports IPv4 addresses only"
            )
        port = integer_at_least(self.port, "Nanonis port", 1)
        if port > 65535:
            raise ValueError("Nanonis port must be an integer from 1 to 65535")
        object.__setattr__(self, "port", port)
        for name in ("iv_live_port", "iv_stop_port"):
            value = integer_at_least(getattr(self, name), name, 1)
            if value > 65535:
                raise ValueError(f"{name} must be between 1 and 65535")
            object.__setattr__(self, name, value)
        version = integer_at_least(self.version, "Nanonis version", 1)
        object.__setattr__(self, "version", version)
        for name in ("connect_timeout", "response_timeout", "move_timeout_s"):
            value = finite_float(getattr(self, name), name)
            if value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        scan_timeout_ms = integer_at_least(
            self.scan_timeout_ms, "Scan timeout", 1
        )
        object.__setattr__(self, "scan_timeout_ms", scan_timeout_ms)


class NanonisService:
    """Thin application-facing wrapper around the existing ``nanonis/`` API."""

    _SCAN_DATA_TIMEOUT_S = 60.0
    TIP_XY_READBACK_TOLERANCE_M = 0.02e-9
    IV_FROZEN_Z_TOLERANCE_M = FROZEN_Z_TOLERANCE_M

    def __init__(self, connection: NanonisConnection | None = None) -> None:
        self.connection = connection or NanonisConnection()
        self._client: NanonisExperimentClient | None = None
        self._operation_lock = RLock()
        self.corral_guard: Callable[[], None] | None = None
        self._corral_access = local()
        self.corral_coordinate_id: str | None = None
        self._hardware_version_evidence: dict[str, Any] | None = None
        self._diagnostic: DiagnosticLog | None = None
        self._diagnostic_phase = "idle"
        self._native_start_token: tuple[str, int] | None = None
        self._amplifier_gain_evidence: dict | None = None
        self._tip_shaper_unknown: dict | None = None

    @_serialized
    def connect(self) -> None:
        if self._client is not None:
            return
        connection = self.connection
        host, port = connection.host, connection.port
        if local_simulator_owns_port(host, port):
            raise ConnectionError(f"{host}:{port} 由本机 Nanonis STM Simulator 监听，请核对真机端口")
        owners = local_connection_owners(host, port)
        if owners:
            _logger.warning("Connection slot occupied at %s:%s; client_pids=%s", host, port, owners)
            if self._diagnostic is not None:
                self._diagnostic.record(
                    "connection_readonly_handshake", "local_connection_occupied",
                    host=host, port=port, client_pids=owners,
                )
            # Each native Connection slot must remain with its current client.
            pids = ", ".join(str(pid) for pid in owners)
            raise ConnectionError(
                f"{host}:{port} 已有本机客户端连接（PID {pids}）。"
                "请在旧 SiteTune-STM 窗口或其他 TCP 客户端中断开连接后重试"
            )
        _logger.info("Connecting to %s:%s; RT=%s", host, port, connection.version)
        client = NanonisExperimentClient(
            ip="127.0.0.1" if host == "::1" else host,
            port=port,
            version=connection.version,
            connect_timeout=connection.connect_timeout,
            response_timeout=connection.response_timeout,
        )
        step = "TCP connect"
        try:
            client.connect()
            self._attach_diagnostics(client, "connection_readonly_handshake")
            # A TCP handshake can succeed even if the protocol port cannot reply.
            step = "Bias.Get"
            bias_v = finite_float(client.bias.Get(), "Nanonis bias readback")
            step = "Signals.NamesGet"
            if not client.signal_names():
                raise ConnectionError("Nanonis returned no signal names")
        except Exception as error:
            _logger.warning("Device handshake failed on port %s during %s", port, step, exc_info=True)
            client.close()
            if self._diagnostic is not None:
                self._diagnostic.record(
                    "connection_readonly_handshake", "connection_failed",
                    host=host, port=port, operation=step,
                    error=f"{type(error).__name__}: {error}",
                )
            hint = self._connection_failure_hint(step, error)
            raise ConnectionError(
                f"无法从 Nanonis Programming Interface 读取设备状态；{port} / {step}: {error}{hint}"
            ) from error
        self._client = client
        self.corral_coordinate_id = uuid4().hex
        _logger.info("Device connection established at %s:%s; bias=%g V", host, port, bias_v)

    def _connection_failure_hint(self, step: str, error: Exception) -> str:
        hint = ""
        if isinstance(error, TimeoutError) and step != "TCP connect":
            hint = (
                "。TCP 连接已建立，但未在时限内收齐 Nanonis 只读握手响应。"
                "请核对原生 System → Main Options → TCP Programming Interface "
                "中本次端口的连接状态，并检查是否有旧窗口或其他客户端占用；"
                "仅增加扫描超时不能解决此握手问题"
            )
        if isinstance(error, ConnectionResetError):
            hint = (
                "。连接在只读握手时被重置（10054）。请检查 Nanonis 原生错误提示及 "
                "System → Main Options → TCP Programming Interface 的连接状态；"
                "排除其他客户端占用。软件没有更改设备参数，不会自动重启 Nanonis"
            )
        if (
            self.connection.host.lower() in {"127.0.0.1", "localhost", "::1"}
            and isinstance(error, (ConnectionError, TimeoutError, OSError))
        ):
            locator_state = ni_service_locator_state()
            _logger.info("NI Service Locator state after connection failure: %s", locator_state)
            if self._diagnostic is not None:
                self._diagnostic.record(
                    "connection_readonly_handshake", "local_service_status",
                    service="NiSvcLoc", state=locator_state,
                )
            if locator_state == "STOPPED":
                hint = (
                    "。检测到本机 NI Service Locator（NiSvcLoc）已停止，"
                    "这会影响 Nanonis TCP 接口注册。请在 Windows 服务中启动"
                    "“NI Service Locator”，待原生 TCP 状态就绪后重新连接。"
                    "SiteTune-STM 不会自动启动系统服务或重启 Nanonis"
                )
        return hint

    @_serialized
    def disconnect(self) -> None:
        self.corral_coordinate_id = None
        client, self._client = self._client, None
        self._native_start_token = None
        self._amplifier_gain_evidence = None
        if client is not None:
            _logger.info("Disconnecting device")
            client.close()

    @contextmanager
    def corral_access(self):
        """Allow only the thread executing a claimed corral run past its write interlock."""
        self._corral_access.active = True
        try:
            yield
        finally:
            self._corral_access.active = False

    @_serialized
    def confirm_hardware_version(self, build: int, evidence: str, *, update_protocol: bool = False) -> None:
        """Record an operator's About-screen evidence for this endpoint."""
        build = integer_at_least(build, "Actual Nanonis build", 1)
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("请提供 About 中的完整版本及确认来源")
        if build != self.connection.version:
            if not update_protocol:
                raise ValueError(f"实际 R{build} 与当前协议配置 R{self.connection.version} 不一致")
            if self._client is not None:
                raise ValueError("请先断开 STM 连接，再更新 RT Engine 版本")
            self.connection = replace(self.connection, version=build)
        self._hardware_version_evidence = {
            "build": build, "source": "operator_about_screen",
            "evidence": evidence.strip(), "confirmed_at": _utc_now(),
            "host": self.connection.host, "port": self.connection.port,
        }

    @property
    def has_confirmed_version(self) -> bool:
        try:
            self._version_evidence()
            return True
        except PermissionError:
            return False

    @_serialized
    def confirm_amplifier_gain(self, evidence: str) -> None:
        """Record the actual preamp setting observed by the operator; no write."""
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("请填写现场放大器型号、实际增益及核对来源")
        self._amplifier_gain_evidence = {
            "source": "operator_preamp_observation", "evidence": evidence.strip(),
            "confirmed_at": _utc_now(), "host": self.connection.host,
            "port": self.connection.port,
        }
        self._native_start_token = None

    def _version_evidence(self) -> dict[str, Any]:
        evidence = self._hardware_version_evidence
        if (evidence is None or evidence["build"] != self.connection.version
                or evidence["host"] != self.connection.host
                or evidence["port"] != self.connection.port):
            raise PermissionError("尚未核对 Nanonis 的实际 RT Engine 版本，请在连接时输入 Help → About 中显示的版本号")
        return dict(evidence)

    def diagnostic_phase(self, phase: str) -> None:
        self._diagnostic_phase = phase
        transport = getattr(self._client, "ntcp", None)
        if transport is not None:
            transport.diagnostic_phase = phase
        if self._diagnostic is not None:
            self._diagnostic.record(phase, "phase")

    def _attach_diagnostics(self, client, phase: str) -> None:
        if self._diagnostic is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            self._diagnostic = DiagnosticLog(Path("data/diagnostics") / f"iv-{stamp}.jsonl")
        transport = getattr(client, "ntcp", None)
        if transport is not None:
            transport.diagnostic = self._diagnostic
            transport.diagnostic_phase = phase
        self._diagnostic_phase = phase

    def _diagnostic_read(self, command: str, operation: Callable[[], Any]) -> Any:
        assert self._diagnostic is not None
        self._diagnostic.record(self._diagnostic_phase, command, parameters={})
        try:
            value = self._execute(operation)
            self._diagnostic.record(self._diagnostic_phase, command, readback=value)
            return value
        except Exception as error:
            self._diagnostic.record(self._diagnostic_phase, command,
                                    error=f"{type(error).__name__}: {error}")
            raise

    @_serialized
    def capture_iv_diagnostics(self, *, operator_read_confirmed: bool = False) -> dict:
        """Read and save exposed I–V state once; never send a setter or retry."""
        if operator_read_confirmed is not True:
            raise PermissionError("请操作人员先确认设备可读取，再查询 I–V 状态")
        self._native_start_token = None
        version = self._version_evidence()
        client = self._require_client()
        if self._diagnostic is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            self._diagnostic = DiagnosticLog(Path("data/diagnostics") / f"iv-{stamp}.jsonl")
        if client.ntcp is not None:
            client.ntcp.diagnostic = self._diagnostic
        self.diagnostic_phase("read_only_snapshot")
        report = {
            "captured_at": _utc_now(), "endpoint": {
                "host": self.connection.host, "port": self.connection.port},
            "version": version, "configured_build": self.connection.version,
            "device": {}, "spectroscopy": {}, "errors": {}, "warnings": {},
            "unread_settings": [
                "已读取本库支持的原生设置；实际版本新增的 GUI/Advanced 选项仍需现场逐项核对",
                "电流校准、外部前放实际档位及安全阈值未查询或更改；需核对现场记录",
            ],
            "diagnostic_path": str(self._diagnostic.path.resolve()),
        }
        spectr = client.get_module("BiasSpectr")

        def amplifier():
            gains, index = client.current.GainsGet()
            if (gains and not 0 <= index < len(gains)) or (not gains and index != 0):
                raise ValueError("Current.GainsGet returned an invalid gain index")
            observed = self._amplifier_gain_evidence
            if observed and (observed["host"] != self.connection.host
                             or observed["port"] != self.connection.port):
                observed = None
            return {"gains": gains, "gain_index": index,
                    "selected_gain": gains[index] if gains else None,
                    "gain_known": bool(gains) or observed is not None,
                    "operator_evidence": observed,
                    "filters": client.current.last_filters,
                    "filter_index": client.current.last_filter_index,
                    "response_schema": getattr(client.current, "last_gain_schema", "unknown")}

        reads = [
            ("device", "bias_v", "Bias.Get", client.bias.Get),
            ("device", "current_a", "Current.Get", client.current.Get),
            ("device", "z_m", "ZCtrl.ZPosGet", client.zctrl.ZPosGet),
            ("device", "z_feedback", "ZCtrl.OnOffGet", self.z_feedback_enabled),
            ("device", "z_status", "ZCtrl.StatusGet", lambda: client.zctrl.StatusGet()[0]),
            ("device", "setpoint_a", "ZCtrl.SetpntGet", client.zctrl.SetpntGet),
            ("device", "switch_off_delay_s", "ZCtrl.SwitchOffDelayGet", client.zctrl.SwitchOffDelayGet),
            ("device", "tip_lift_m", "ZCtrl.TipLiftGet", client.zctrl.TipLiftGet),
            ("device", "scan_status", "Scan.StatusGet", client.scan.StatusGet),
            ("device", "tip_xy_m", "FolMe.XYPosGet", lambda: client.get_module("FolMe").XYPosGet(
                Wait_for_newest_data=False)),
            ("device", "amplifier", "Current.GainsGet", amplifier),
            ("spectroscopy", "status", "BiasSpectr.StatusGet", spectr.StatusGet),
            ("spectroscopy", "channels", "BiasSpectr.ChsGet", spectr.ChsGet),
            ("spectroscopy", "props", "BiasSpectr.PropsGet", spectr.PropsGet),
            ("spectroscopy", "advanced", "BiasSpectr.AdvPropsGet", spectr.AdvPropsGet),
            ("spectroscopy", "limits", "BiasSpectr.LimitsGet", spectr.LimitsGet),
            ("spectroscopy", "timing", "BiasSpectr.TimingGet", spectr.TimingGet),
            ("spectroscopy", "alternate_z", "BiasSpectr.AltZCtrlGet", spectr.AltZCtrlGet),
            ("spectroscopy", "sweep_mode", "BiasSpectr.MLSModeGet", spectr.MLSModeGet),
            ("spectroscopy", "segments", "BiasSpectr.MLSValsGet", spectr.MLSValsGet),
            ("spectroscopy", "lockin_per_segment", "BiasSpectr.MLSLockinPerSegGet", spectr.MLSLockinPerSegGet),
            ("device", "signal_names", "Signals.NamesGet", client.signal_names),
        ]
        if self.connection.version < 11798:
            reads.append(("device", "input_slots", "Signals.InSlotsGet", client.input_slots))
        else:
            # R13520 scan/spectroscopy address the complete RT-indexed table.
            # InSlotsGet is unnecessary and rejects requests on this endpoint.
            # Never replace the authoritative NamesGet mapping with a slot guess.
            report["device"]["input_slots"] = {
                "not_applicable": True, "reason": "uses full RT signal indices from Signals.NamesGet"}
        for key, method in (
            ("digital_sync", "DigSyncGet"), ("ttl_sync", "TTLSyncGet"),
            ("pulse_sequence_sync", "PulseSeqSyncGet"), ("z_offset_revert", "ZOffRevertGet"),
            ("safe_condition_1", "SafeCond1Get"), ("safe_condition_2", "SafeCond2Get"),
        ):
            operation = getattr(spectr, method, None)
            if operation is None:
                report["errors"][f"BiasSpectr.{method}"] = "此库未实现该设置读取"
            else:
                reads.append(("spectroscopy", key, f"BiasSpectr.{method}", operation))
        for section, key, command, operation in reads:
            if not self.is_connected():
                report["errors"][command] = "连接已失效，未继续读取"
                continue
            if (command == "BiasSpectr.MLSLockinPerSegGet"
                    and str(report["spectroscopy"].get("sweep_mode", "")).lower() == "linear"):
                value = {"not_applicable": True, "reason": "requires MLS; active mode Linear"}
                report[section][key] = value
                self._diagnostic.record(self._diagnostic_phase, command,
                                        event="not_applicable", readback=value,
                                        request_sent=False)
                continue
            try:
                value = self._diagnostic_read(command, operation)
                # Save invalid values as evidence but block starting a trace.
                # Keep protocol values usable for setters. JSON portability is
                # handled only when saving, never inside the live state model.
                report[section][key] = value
                validation_value = value
                if (command == "BiasSpectr.TimingGet" and isinstance(value, dict)
                        and value.get("maximum_slew_rate") == float("inf")):
                    # Nanonis can advertise an unlimited maximum rate. This
                    # exception does not permit invalid waits or integrations.
                    validation_value = {
                        name: field for name, field in value.items() if name != "maximum_slew_rate"
                    }
                    report[section]["timing_interpretation"] = (
                        "maximum_slew_rate 读回 +∞ V/s，未提供有限的最大变化率上限；"
                        "须与原生界面核对含义；该字段不是等待或积分时间"
                    )
                json.dumps(validation_value, allow_nan=False)
                if command == "Current.GainsGet" and value["gain_known"] is False:
                    report["warnings"][command] = (
                        "实际放大器增益未能由 Current.GainsGet 读取；"
                        "空增益列表为合法回包，增益记录为未知；电流使用 Nanonis 的 Current (A) 读回"
                    )
                    report["unread_settings"].append(
                        "Current.GainsGet 未提供可选增益；实际放大器增益未知，需操作人员现场核实"
                    )
            except Exception as error:
                report["errors"][command] = f"{type(error).__name__}: {error}"
        report["complete"] = not report["errors"]
        if report["complete"]:
            report["fingerprint"] = iv_snapshot_fingerprint(report)
        snapshot_path = self._diagnostic.path.with_name(
            self._diagnostic.path.stem + "-" + datetime.now(timezone.utc).strftime("%H%M%S%f") + ".json")
        report["snapshot_path"] = str(snapshot_path.resolve())
        snapshot_path.write_text(json.dumps(diagnostic_value(report), ensure_ascii=False, indent=2,
                                            allow_nan=False), encoding="utf-8")
        self._diagnostic.record("read_only_snapshot", "snapshot_saved", snapshot_path=str(snapshot_path),
                                complete=report["complete"], version=version,
                                fingerprint=report.get("fingerprint"), errors=report["errors"])
        if report["complete"]:
            self._native_start_token = (report["fingerprint"], id(client))
        return report

    @_serialized
    def start_native_bias_spectroscopy(
        self, *, operator_confirmed: bool = False, operator_settings_reviewed: bool = False,
        expected_fingerprint: str | None = None, timeout_s: float = 600.0,
        on_start_sent: Callable[[], None] | None = None,
    ) -> dict:
        """One blocking native Start; independent connections observe/stop it."""
        if operator_confirmed is not True or operator_settings_reviewed is not True:
            raise PermissionError("启动原生 Bias Spectroscopy 需要操作人员确认操作和完整设置")
        self._version_evidence()
        timeout_s = finite_float(timeout_s, "Native spectroscopy response timeout")
        if timeout_s <= 0:
            raise ValueError("Native spectroscopy timeout must be positive")
        client = self._require_client()
        if (expected_fingerprint is None
                or self._native_start_token != (expected_fingerprint, id(client))):
            raise PermissionError("当前连接没有已保存且未使用的完整谱测状态；请重新读取并确认")
        self._native_start_token = None
        self.diagnostic_phase("native_spectroscopy")
        if self._diagnostic is None:
            raise PermissionError("请先读取并保存原生谱测设置")
        self._diagnostic.record("native_spectroscopy", "BiasSpectr.Start",
                                parameters={"get_data": True, "save_base_name": ""},
                                response_timeout_s=timeout_s)
        try:
            with client.temporary_response_timeout(timeout_s):
                result = self._execute(lambda: client.get_module("BiasSpectr").Start(
                    True, "", on_sent=on_start_sent))
            self._diagnostic.record("native_spectroscopy", "BiasSpectr.Start", readback=result)
            return result
        except Exception as error:
            self._diagnostic.record("native_spectroscopy", "BiasSpectr.Start", error=str(error),
                                    native_state="unknown; inspect Nanonis, do not retry")
            raise

    @_serialized
    def prepare_native_iv_monitor(self):
        """Open read/control streams before Start, without changing the device.

        SPM V5 R10255 introduced parallel TCP connections, each serialized
        independently (manufacturer release notes, 2020-11-20). Each Nanonis
        Connection slot has its own configured server port.
        Keep Stop off both the blocking Start stream and the live read stream.
        """
        from sitetune_stm.device.iv_monitor import NativeIVMonitor

        self._version_evidence()
        if self.connection.version < 10255:
            raise ValueError("实时 I–V 与测量中停止需要 Nanonis R10255 或更新版本")
        self._require_client()
        if len({self.connection.port, self.connection.iv_live_port, self.connection.iv_stop_port}) != 3:
            raise ValueError("测量、实时读取和停止控制端口重复；请在配置中指定三个独立 TCP 端口")
        clients = []
        step = "辅助连接初始化"
        try:
            for phase, port in (("native_live_read", self.connection.iv_live_port),
                                ("native_stop_control", self.connection.iv_stop_port)):
                role = "实时读取" if phase == "native_live_read" else "停止控制"
                step = f"{role}连接 {self.connection.host}:{port} / connect"
                if local_simulator_owns_port(self.connection.host, port):
                    raise ConnectionError("该端口由本机 Nanonis STM Simulator 监听，请核对真机端口")
                client = NanonisExperimentClient(
                    ip="127.0.0.1" if self.connection.host == "::1" else self.connection.host,
                    port=port, version=self.connection.version,
                    connect_timeout=self.connection.connect_timeout,
                    response_timeout=self.connection.response_timeout,
                )
                clients.append(client)
                client.connect()
                self._attach_diagnostics(client, phase)
                step = f"{role}连接 {self.connection.host}:{port} / BiasSpectr.StatusGet"
                if client.get_module("BiasSpectr").StatusGet() != 0:
                    raise ValueError("原生谱测已经运行，未启动新的 I–V")
            monitor = NativeIVMonitor(clients[0], clients[1], self._diagnostic)
            step = f"实时读取连接 {self.connection.host}:{self.connection.iv_live_port} / 信号列表与首帧"
            monitor.validate()
            # Only steady-state observation uses a short deadline, so the
            # watcher can finish promptly when the native Start returns.
            clients[0].ntcp.set_response_timeout(min(self.connection.response_timeout, 1.0))
            clients[1].ntcp.set_response_timeout(min(self.connection.response_timeout, 1.0))
            return monitor
        except Exception as error:
            for client in clients:
                client.close()
            raise ConnectionError(
                f"{step} 失败（握手超时 {self.connection.response_timeout:g} s），"
                f"未启动 I–V：{error}。请检查 Nanonis TCP 接口的并发连接支持和连接占用"
            ) from error

    @_serialized
    def is_connected(self) -> bool:
        return self._client is not None

    @_serialized
    def read_scan_parameters(self) -> dict[str, Any]:
        client = self._require_client()
        return self._execute(
            lambda: {
                "frame": tuple(client.scan.FrameGet()),
                "buffer": scan_buffer_tuple(client.scan.BufferGet()),
                "scanning": client.scan.StatusGet(),
                "signal_names": tuple(client.signal_names()),
            }
        )

    @_serialized
    def acquire_scan(
        self, config: ScanConfig, timeout_ms: int | None = None,
        *, operator_confirmed: bool = False, cancel_event: Event | None = None,
        scan_direction: str = "up", frame_duration_s: float | None = None,
        on_preview: Callable[[ScanConfig, np.ndarray], None] | None = None,
        accept_nonfinite_pixels: bool = False,
    ) -> AcquiredScan:
        """Acquire one frame; scan_direction selects the slow-axis sweep.

        ScanConfig.direction independently selects forward/backward data.
        """
        if operator_confirmed is not True:
            raise PermissionError("扫描参数、开始扫描及结束/超时后 Stop 处理须先获得操作人员确认")
        if type(accept_nonfinite_pixels) is not bool or (accept_nonfinite_pixels and not any(
                all(np.isclose(extent, side, rtol=1e-6, atol=0) for extent in (config.size_x, config.size_y))
                for side in (100e-9, 20e-9))):
            raise ValueError("人工负责图像完整性仅适用于 100 nm 概览或 20 nm 围栏初扫")
        if scan_direction not in ("up", "down"):
            raise ValueError("Scan direction must be up or down")
        if frame_duration_s is not None:
            frame_duration_s = finite_float(frame_duration_s, "单帧扫描用时 (s)")
            if frame_duration_s <= 0:
                raise ValueError("单帧扫描用时必须为正")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("扫描已取消，未启动扫描")
        effective_config = _align_scan_config(config)
        timeout_ms = (
            self.connection.scan_timeout_ms
            if timeout_ms is None
            else integer_at_least(timeout_ms, "timeout_ms", 1)
        )
        if frame_duration_s is not None and timeout_ms / 1000 < frame_duration_s:
            raise ValueError(f"扫描超时 {timeout_ms / 1000:g} s 短于目标单帧用时 {frame_duration_s:g} s")
        client = self._require_client()
        acquisition = NativeScanAcquisition(
            self, client, NativeScanPreview,
            max(self._SCAN_DATA_TIMEOUT_S, float(self.connection.response_timeout)),
        )
        return acquisition.run(effective_config, scan_direction, timeout_ms, cancel_event, on_preview,
                               frame_duration_s=frame_duration_s,
                               **({"accept_nonfinite_pixels": True} if accept_nonfinite_pixels else {}))

    @_serialized
    def tip_position(
        self, *, wait_for_newest_data: bool = False
    ) -> tuple[float, float]:
        client = self._require_client()
        return self._execute(
            lambda: tuple(
                float(value)
                for value in client.get_module("FolMe").XYPosGet(
                    Wait_for_newest_data=wait_for_newest_data
                )
            )
        )

    @property
    def tip_shaper_unknown(self) -> dict | None:
        """Keep an unresolved native action latched across disconnect/reconnect."""
        with self._operation_lock:
            return deepcopy(self._tip_shaper_unknown)

    @_serialized
    def restore_tip_shaper_unknown(self, evidence: dict) -> None:
        """Restore a persisted interruption latch without issuing device commands."""
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("恢复针尖处理阻断需要已保存的执行证据")
        if self._tip_shaper_unknown is None:
            self._tip_shaper_unknown = deepcopy(evidence)

    @_serialized
    def read_tip_shaper_snapshot(self, *, operator_read_confirmed: bool = False) -> dict:
        """Read the existing recipe and working point without opening or setting it."""
        if operator_read_confirmed is not True:
            raise PermissionError("请先确认读取原生针尖处理配方与设备状态")
        version = self._version_evidence()
        client = self._require_client()
        values = self._execute(client.get_module("TipShaper").PropsGet)
        if not isinstance(values, (list, tuple)) or len(values) != len(_TIP_SHAPER_RECIPE_FIELDS):
            raise ValueError("原生针尖处理配方不完整，需要全部 11 项设置")
        recipe = _tip_shaper_recipe(dict(zip(_TIP_SHAPER_RECIPE_FIELDS, values)))
        device = self.read_workpoint()
        device["xy_m"] = list(self.tip_position(wait_for_newest_data=True))
        status = self._execute(client.scan.StatusGet)
        if status not in (0, 1):
            raise ValueError("原生扫描状态无效，无法核对针尖处理条件")
        device["scan_running"] = bool(status)
        _tip_shaper_device(device)
        return {"recipe": recipe, "device": device, "version": version,
                "endpoint": {"host": self.connection.host, "port": self.connection.port},
                "captured_at": _utc_now()}

    @_serialized
    def run_tip_shaper(
        self, *, expected_snapshot: dict, timeout_s: float,
        operator_confirmed: bool = False, cancel_event: Event | None = None,
    ) -> dict:
        """Run one explicitly frozen native recipe at the already approved XY.

        No setters, synthetic Z ramps, retries or undocumented Stop are used.
        Cancellation during the blocking native call takes effect after its
        completion. A missing reply or failed end-state check latches an unknown
        state: closing TCP does not prove that the physical action stopped.
        The caller must persist that state before permitting another session.
        """
        if operator_confirmed is not True:
            raise PermissionError("针尖处理需要确认完整原生配方、位置及一次执行")
        timeout_s = finite_float(timeout_s, "针尖处理超时 (s)")
        if timeout_s <= 0 or timeout_s * 1000 > 2**31 - 1:
            raise ValueError("针尖处理超时须为正值且在原生 int32 毫秒范围内")
        if not isinstance(expected_snapshot, dict):
            raise ValueError("针尖处理需要完整的已确认原生快照")
        expected = deepcopy(expected_snapshot)
        recipe = _tip_shaper_recipe(expected.get("recipe"))
        _tip_shaper_device(expected.get("device"))
        if recipe["restore_feedback"] != 1:
            raise ValueError("自动针尖处理要求原生配方恢复初始 Z 反馈")
        nominal_s = tip_shaper_nominal_duration(recipe)
        if nominal_s <= 0 or nominal_s >= timeout_s:
            raise ValueError("针尖处理超时必须大于配方完整时长；配方时长须为正")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("针尖处理已取消，未发送 Start")
        before = self.read_tip_shaper_snapshot(operator_read_confirmed=True)
        _match_tip_shaper_snapshot(expected, before, self.TIP_XY_READBACK_TOLERANCE_M)
        client = self._require_client()
        shaper = client.get_module("TipShaper")
        evidence = {"recipe": recipe, "before": before, "after": None,
                    "timeout_s": timeout_s, "nominal_duration_s": nominal_s,
                    "start_attempted": False, "completed": False,
                    "cancel_requested": False, "started_at": None}
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("针尖处理已取消，未发送 Start")
        try:
            with client.temporary_response_timeout(timeout_s + self.connection.response_timeout):
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("针尖处理已取消，未发送 Start")
                # Set this before calling: a send failure can occur after delivery.
                evidence["start_attempted"] = True
                evidence["started_at"] = _utc_now()
                started = time.monotonic()
                shaper.Start(wait_until_finished=1, timeout=int(np.ceil(timeout_s * 1000)))
            evidence["native_wait_acknowledged"] = True
            evidence["elapsed_s"] = time.monotonic() - started
            if evidence["elapsed_s"] >= timeout_s:
                raise TimeoutError("原生针尖处理达到等待上限，不能确认正常结束")
            after = self.read_tip_shaper_snapshot(operator_read_confirmed=True)
            evidence["after"] = after
            _match_tip_shaper_snapshot(before, after, self.TIP_XY_READBACK_TOLERANCE_M)
            evidence["completed"] = True
            evidence["finished_at"] = _utc_now()
            evidence["cancel_requested"] = cancel_event is not None and cancel_event.is_set()
            return evidence
        except Exception as error:
            if not evidence["start_attempted"]:
                if not isinstance(error, CancelledError):
                    self.disconnect()
                raise
            evidence["error"] = f"{type(error).__name__}: {error}"
            evidence["cancel_requested"] = cancel_event is not None and cancel_event.is_set()
            evidence["finished_at"] = _utc_now()
            self._tip_shaper_unknown = deepcopy(evidence)
            self.disconnect()
            raise TipShaperExecutionUnknown(
                "针尖处理已尝试启动，但执行或结束状态无法确认；已停止后续动作，禁止自动重试",
                evidence,
            ) from error

    @_serialized
    def move_tip(
        self, x: float, y: float, *, operator_confirmed: bool = False,
        position_ready: Callable[[tuple[float, float]], None] | None = None,
    ) -> tuple[float, float]:
        if operator_confirmed is not True:
            raise PermissionError("Operator confirmation is required before tip movement")
        x = finite_float(x, "Tip X coordinate")
        y = finite_float(y, "Tip Y coordinate")
        client = self._require_client()
        try:
            follow_me = client.get_module("FolMe")
            # Do not make one TCP response wait for the complete physical move:
            # slow Follow Me movement can legitimately take much longer than the
            # ordinary 10-second command timeout. Start asynchronously and poll.
            with _tip_position_preview(position_ready) as publish:
                follow_me.XYPosSet(x, y, Wait_end_of_move=False)
                deadline = time.monotonic() + self.connection.move_timeout_s
                while True:
                    measured = self.tip_position(wait_for_newest_data=False)
                    if publish is not None and np.isfinite(measured).all():
                        publish(measured)
                    if (np.isclose(measured[0], x, rtol=0.0, atol=self.TIP_XY_READBACK_TOLERANCE_M)
                            and np.isclose(measured[1], y, rtol=0.0, atol=self.TIP_XY_READBACK_TOLERANCE_M)):
                        return measured
                    if time.monotonic() >= deadline:
                        follow_me.Stop()
                        raise TimeoutError(
                            "Nanonis tip did not reach the requested XY position within "
                            f"{self.connection.move_timeout_s:g} seconds; movement was stopped"
                        )
                    time.sleep(0.1)
        except (TimeoutError, ConnectionError, OSError):
            self.disconnect()
            raise

    @_serialized
    def bias_voltage(self) -> float:
        client = self._require_client()
        return self._execute(lambda: float(client.bias.Get()))

    @_serialized
    def z_feedback_enabled(self) -> bool:
        client = self._require_client()
        def read() -> bool:
            value = client.zctrl.OnOffGet()
            if value not in (0, 1):
                raise ConnectionError("Invalid Nanonis Z feedback status")
            return bool(value)
        return self._execute(read)

    @_serialized
    def read_z_switch_parameters(self) -> dict:
        """Read the Off transition's actual offset before operator approval."""
        client = self._require_client()
        return {
            "tip_lift_m": finite_float(self._execute(client.zctrl.TipLiftGet), "Tip Lift"),
            "switch_off_delay_s": finite_float(
                self._execute(client.zctrl.SwitchOffDelayGet), "Z switch-off delay"),
            "z_feedback": self.z_feedback_enabled(),
        }

    @_serialized
    def set_z_feedback_enabled(
        self, enabled: bool, *, operator_confirmed: bool = False
    ) -> None:
        if operator_confirmed is not True:
            raise PermissionError("Operator confirmation is required before changing Z feedback")
        if not isinstance(enabled, bool):
            raise ValueError("Z feedback state must be a boolean")
        client = self._require_client()
        def switch() -> None:
            client.zctrl.OnOffSet(int(enabled))
            deadline = time.monotonic() + 5.0
            # The controller's configured switch-off delay can outlive the
            # command reply. Read back the state before acquiring I–V points.
            while self.z_feedback_enabled() is not enabled:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Nanonis Z feedback did not reach the requested state")
                time.sleep(.05)
        self._execute(switch)

    @_serialized
    def prepare_iv_tip_lift(
        self, tip_lift_m: float, *, expected_state: dict, expected_xy: tuple[float, float],
        operator_confirmed: bool = False, cancel_event: Event | None = None,
        feedback_off_wait_s: float = 0.,
    ) -> dict:
        """Verify native TipLift, optionally wait with feedback On, then switch Off once."""
        if operator_confirmed is not True:
            raise PermissionError("I–V 前 Tip Lift 与关闭反馈须包含在本轮授权中")
        tip_lift_m = tip_lift_value(tip_lift_m)
        feedback_off_wait_s = finite_float(feedback_off_wait_s, "Wait before feedback Off")
        if feedback_off_wait_s < 0:
            raise ValueError("设置 Tip Lift 后、关闭反馈前的等待时间不能小于零")
        self._native_start_token = None
        client = self._require_client()
        evidence = {"requested_m": tip_lift_m, "feedback_off_requested": False}

        def check_cancel():
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("I–V 前 Tip Lift 已取消，未执行后续动作")

        try:
            check_cancel()
            before = self.read_relocation_state()
            target = Workpoint(expected_state["bias_v"], expected_state["setpoint_a"])
            if not target.matches(before) or not before["z_feedback"] or before["z_status"] != 2:
                raise ValueError("I–V 前工作点或反馈已改变，未关闭反馈")
            self._check_iv_tip_xy(expected_xy)
            switch = self.read_z_switch_parameters()
            evidence.update(before=before, original_tip_lift_m=switch["tip_lift_m"],
                            switch_off_delay_s=switch["switch_off_delay_s"])
            if not 0 <= switch["switch_off_delay_s"] < self.connection.move_timeout_s:
                raise ValueError("原生关闭反馈等待时间超出本次移动超时，未关闭反馈")
            check_cancel()
            self._execute(lambda: client.zctrl.TipLiftSet(tip_lift_m))
            actual = finite_float(self._execute(client.zctrl.TipLiftGet), "Tip Lift readback")
            evidence["tip_lift_readback_m"] = actual
            if not np.isclose(actual, tip_lift_m, rtol=1e-6, atol=1e-15):
                raise ValueError("Tip Lift 读回不一致，未关闭反馈")
            if feedback_off_wait_s:
                started = time.monotonic()
                deadline = started + feedback_off_wait_s
                waiting = {"requested_s": feedback_off_wait_s,
                           "started_at_utc": datetime.now(timezone.utc).isoformat(), "samples": []}
                evidence["feedback_off_wait"] = waiting
                while True:
                    check_cancel()
                    fresh = self.read_relocation_state()
                    if not target.matches(fresh) or not fresh["z_feedback"] or fresh["z_status"] != 2:
                        raise ValueError("关闭反馈前等待期间工作点或反馈已改变，未关闭反馈")
                    self._check_iv_tip_xy(expected_xy)
                    retained = finite_float(self._execute(client.zctrl.TipLiftGet), "Tip Lift before feedback Off")
                    if not np.isclose(retained, tip_lift_m, rtol=1e-6, atol=1e-15):
                        raise ValueError("关闭反馈前等待期间 Tip Lift 已改变，未关闭反馈")
                    waiting["elapsed_s"] = time.monotonic() - started
                    waiting["samples"].append({"elapsed_s": waiting["elapsed_s"],
                                               "z_m": fresh["z_m"], "current_a": fresh["current_a"]})
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if cancel_event is not None:
                        cancel_event.wait(min(.1, remaining))
                    else:
                        time.sleep(min(.1, remaining))
                waiting["end_readback"] = fresh
                # Closed-loop Z can change during this extra wait. Measure the
                # subsequent native approach from its latest On reference.
                evidence["before_tip_lift_wait"] = before
                before = fresh
                evidence["before"] = before
            fresh = self.read_relocation_state()
            if not target.matches(fresh) or not fresh["z_feedback"] or fresh["z_status"] != 2:
                raise ValueError("设置 Tip Lift 后工作点或反馈已改变，未关闭反馈")
            self._check_iv_tip_xy(expected_xy)
            if feedback_off_wait_s:
                retained = finite_float(self._execute(client.zctrl.TipLiftGet), "Final Tip Lift before feedback Off")
                if not np.isclose(retained, tip_lift_m, rtol=1e-6, atol=1e-15):
                    raise ValueError("关闭反馈前 Tip Lift 已改变，未关闭反馈")
                before = fresh
                evidence["before"] = before
                waiting["end_readback"] = before
                waiting["tip_lift_readback_before_off_m"] = retained
                waiting["elapsed_s"] = time.monotonic() - started
            check_cancel()
            evidence["feedback_off_requested"] = True
            self._execute(lambda: client.zctrl.OnOffSet(0))
            deadline = time.monotonic() + self.connection.move_timeout_s
            while True:
                check_cancel()
                if not self.z_feedback_enabled() and self._execute(client.zctrl.StatusGet)[0] == 1:
                    evidence["feedback_off_confirmed_monotonic"] = time.monotonic()
                    evidence["feedback_off_confirmed_at_utc"] = datetime.now(timezone.utc).isoformat()
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("关闭反馈后未确认 Z 控制器为 Off，未启动 I–V")
                if cancel_event is not None:
                    cancel_event.wait(.05)
                else:
                    time.sleep(.05)
            after = self.read_relocation_state()
            evidence["after"] = after
            evidence["tip_xy_readback_m"] = list(self._check_iv_tip_xy(expected_xy))
            if not target.matches(after) or after["z_feedback"] or after["z_status"] != 1:
                raise ValueError("Tip Lift 后工作点或反馈读回异常，未启动 I–V")
            evidence["z_change_m"] = after["z_m"] - before["z_m"]
            evidence["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
            return evidence
        except Exception as error:
            evidence["error"] = str(error)
            error.tip_lift_evidence = evidence
            raise

    def _check_iv_tip_xy(self, expected_xy) -> tuple[float, float]:
        expected_xy = tuple(finite_float(value, "I–V tip XY") for value in expected_xy)
        xy = self.tip_position()
        if len(expected_xy) != 2 or len(xy) != 2 or not np.allclose(
                xy, expected_xy, rtol=0, atol=self.TIP_XY_READBACK_TOLERANCE_M):
            raise ValueError("Tip Lift 前后 XY 与施压点不一致，未继续 I–V")
        return xy

    @_serialized
    def read_settled_iv_tip_lift(
        self, evidence: dict, *, expected_xy: tuple[float, float],
        cancel_event: Event | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        """After the planned wait, confirm a stable Z using bounded reads only.

        Off acknowledges the feedback state before native TipLift necessarily
        finishes moving Z. Its immediate readback is transition evidence, not
        the frozen-height reference used to authorize spectroscopy.
        The earlier feedback-On Z sample is not the native switch-off latch
        or average either. Its estimated endpoint is diagnostic evidence;
        it cannot bound the final absolute Z at frozen-readback precision.
        """
        requested = tip_lift_value(evidence["requested_m"])
        target = Workpoint(evidence["before"]["bias_v"], evidence["before"]["setpoint_a"])
        estimated_z = finite_float(evidence["before"]["z_m"], "Pre-lift Z") + requested
        client = self._require_client()
        wait_limit_s = min(5.0, self.connection.move_timeout_s)
        bounded_wait = timeout_s is not None
        if bounded_wait:
            timeout_s = finite_float(timeout_s, "Tip Lift read-only wait timeout")
            if timeout_s < 0:
                raise ValueError("Tip Lift 只读等待超时不能小于零")
            wait_limit_s = min(wait_limit_s, timeout_s)
        started = time.monotonic()
        deadline = started + wait_limit_s
        samples = []
        state = span = None

        def bounded_timeout(last_readback=None, span=None):
            elapsed = time.monotonic() - started
            error = TimeoutError("Tip Lift 读回核对超过本次关闭反馈停留期限，未继续接近")
            error.height_check = {"samples": samples, "last_readback": last_readback,
                                  "span_m": span, "tolerance_m": self.IV_FROZEN_Z_TOLERANCE_M,
                                  "requested_timeout_s": timeout_s, "effective_timeout_s": wait_limit_s,
                                  "elapsed_s": elapsed, "overrun_s": max(0., elapsed - wait_limit_s),
                                  "deadline_monotonic": deadline,
                                  "deadline_basis": "bounded_read_only_tip_lift_check"}
            return error

        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Tip Lift 稳定读回已取消，未启动 I–V")
            if bounded_wait and time.monotonic() >= deadline:
                raise bounded_timeout(state, span)
            try:
                state = self.read_relocation_state()
                actual = finite_float(self._execute(client.zctrl.TipLiftGet), "Tip Lift readback")
                self._check_iv_tip_xy(expected_xy)
            except Exception as error:
                if bounded_wait:
                    error.height_check = {**getattr(error, "height_check", {}),
                                          **bounded_timeout(state, span).height_check,
                                          "read_error": f"{type(error).__name__}: {error}"}
                raise
            if state["z_feedback"] or state["z_status"] != 1 or not target.matches(state):
                raise ValueError("Tip Lift 等待后反馈或工作点已改变，未启动 I–V")
            if not np.isclose(actual, requested, rtol=1e-6, atol=1e-15):
                raise ValueError("Tip Lift 等待后设置值已改变，未启动 I–V")
            samples.append({"elapsed_s": time.monotonic() - started, "z_m": state["z_m"]})
            recent = samples[-3:]
            span = max(sample["z_m"] for sample in recent) - min(sample["z_m"] for sample in recent)
            if bounded_wait and time.monotonic() >= deadline:
                # A TCP read cannot be interrupted here. Retain its measured
                # overrun and never treat a late response as permission to hold.
                raise bounded_timeout(state, span)
            if len(recent) == 3 and span <= self.IV_FROZEN_Z_TOLERANCE_M:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Tip Lift 稳定读回已取消，未启动 I–V")
                timing = ({"requested_timeout_s": timeout_s, "effective_timeout_s": wait_limit_s,
                           "elapsed_s": time.monotonic() - started, "deadline_monotonic": deadline}
                          if bounded_wait else {})
                return {"readback": state, "tip_lift_readback_m": actual, "samples": samples,
                        "tolerance_m": self.IV_FROZEN_Z_TOLERANCE_M, "span_m": span,
                        "estimated_target_z_m": estimated_z,
                        "estimated_target_difference_m": state["z_m"] - estimated_z,
                        "measured_change_m": state["z_m"] - evidence["before"]["z_m"],
                        "pre_lift_reference": "feedback_on_sample_not_native_switch_off_reference",
                        "captured_at_utc": _utc_now(), **timing}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if bounded_wait:
                    raise bounded_timeout(state, span)
                error = TimeoutError(f"Tip Lift 等待后 Z 仍未稳定（末三次跨度 {span * 1e12:.3f} pm），未启动 I–V")
                error.height_check = {"samples": samples, "last_readback": state,
                                      "span_m": span, "tolerance_m": self.IV_FROZEN_Z_TOLERANCE_M}
                raise error
            if cancel_event is not None:
                cancel_event.wait(min(.1, remaining))
            else:
                time.sleep(min(.1, remaining))

    @_serialized
    def restore_iv_tip_lift(
        self, evidence: dict, *, expected_xy: tuple[float, float],
        operator_confirmed: bool = False, cancel_event: Event | None = None,
        restored_tip_lift_m: float | None = None,
        reset_tip_lift: bool = True,
        feedback_on_wait_s: float = 0.,
    ) -> dict:
        """Restore feedback On, then optionally reset TipLift before imaging."""
        if operator_confirmed is not True:
            raise PermissionError("I–V 后恢复 Tip Lift 和反馈须包含在本轮授权中")
        feedback_on_wait_s = finite_float(feedback_on_wait_s, "Feedback-On wait")
        if feedback_on_wait_s < 0:
            raise ValueError("开启反馈后的等待时间不能小于零")
        self._native_start_token = None
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("已停止，未恢复反馈或继续复扫")
        requested = tip_lift_value(evidence["requested_m"])
        restore_to = requested
        if reset_tip_lift:
            restore_to = tip_lift_value(
                evidence["original_tip_lift_m"] if restored_tip_lift_m is None else restored_tip_lift_m)
        before = self.read_relocation_state()
        target = Workpoint(evidence["before"]["bias_v"], evidence["before"]["setpoint_a"])
        if not target.matches(before) or before["z_feedback"] or before["z_status"] != 1:
            raise ValueError("I–V 后工作点或反馈状态异常，未恢复反馈或继续复扫")
        self._check_iv_tip_xy(expected_xy)
        client = self._require_client()
        if not np.isclose(self._execute(client.zctrl.TipLiftGet), requested, rtol=1e-6, atol=1e-15):
            raise ValueError("I–V 后 Tip Lift 已改变，未恢复反馈")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("已停止，未恢复反馈或继续复扫")
        self.set_z_feedback_enabled(True, operator_confirmed=True)
        feedback_on = self.read_relocation_state()
        if not target.matches(feedback_on) or not feedback_on["z_feedback"] or feedback_on["z_status"] != 2:
            raise ValueError("恢复时反馈未确认为 On，未改写 Tip Lift 或继续复扫")
        feedback_on_confirmed_monotonic = time.monotonic()
        feedback_on_confirmed_at_utc = datetime.now(timezone.utc).isoformat()
        self._check_iv_tip_xy(expected_xy)
        # Finish the selected restoration after feedback On. The caller checks
        # Stop before any subsequent move or acquisition.
        order = ["feedback_on"]
        feedback_on_wait = None
        if feedback_on_wait_s:
            started = feedback_on_confirmed_monotonic
            deadline = started + feedback_on_wait_s
            feedback_on_wait = {"requested_s": feedback_on_wait_s,
                                "started_at_utc": feedback_on_confirmed_at_utc,
                                "samples": []}
            while True:
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(.1, remaining))
                waiting = self.read_relocation_state()
                if not target.matches(waiting) or not waiting["z_feedback"] or waiting["z_status"] != 2:
                    raise ValueError("反馈开启后等待期间工作点或反馈改变，未重设 Tip Lift")
                self._check_iv_tip_xy(expected_xy)
                feedback_on_wait["samples"].append({"elapsed_s": time.monotonic() - started,
                                                     "z_m": waiting["z_m"], "current_a": waiting["current_a"]})
                if time.monotonic() >= deadline:
                    break
            retained_lift = finite_float(self._execute(client.zctrl.TipLiftGet), "Tip Lift after feedback-On wait")
            if not np.isclose(retained_lift, requested, rtol=1e-6, atol=1e-15):
                raise ValueError("反馈开启后等待期间 Tip Lift 改变，未继续重设或复扫")
            reset_ready = self.read_relocation_state()
            if not target.matches(reset_ready) or not reset_ready["z_feedback"] or reset_ready["z_status"] != 2:
                raise ValueError("反馈开启后的等待已结束，但反馈或工作点已改变，未重设 Tip Lift")
            self._check_iv_tip_xy(expected_xy)
            feedback_on_wait["elapsed_s"] = time.monotonic() - started
            feedback_on_wait["tip_lift_readback_before_reset_m"] = retained_lift
            feedback_on_wait["end_readback"] = reset_ready
            order.append("feedback_on_wait")
        if reset_tip_lift:
            self._execute(lambda: client.zctrl.TipLiftSet(restore_to))
            order.append("tip_lift_set")
        actual = finite_float(self._execute(client.zctrl.TipLiftGet), "Restored Tip Lift")
        if not np.isclose(actual, restore_to, rtol=1e-6, atol=1e-15):
            raise ValueError("反馈已开启，Tip Lift 读回与本次结束设置不一致，未继续复扫")
        after = self.read_relocation_state()
        if not target.matches(after) or not after["z_feedback"] or after["z_status"] != 2:
            raise ValueError("I–V 后反馈未恢复为 On，未继续复扫")
        self._check_iv_tip_xy(expected_xy)
        timing = {"feedback_on_wait": feedback_on_wait} if feedback_on_wait is not None else {}
        return {"before": before, "feedback_on": feedback_on, "after": after, "tip_lift_readback_m": actual,
                "restored_tip_lift_m": restore_to, "tip_lift_reset": reset_tip_lift, "restoration_order": order,
                "feedback_on_confirmed_monotonic": feedback_on_confirmed_monotonic,
                "feedback_on_confirmed_at_utc": feedback_on_confirmed_at_utc,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(), **timing}

    @_serialized
    def read_workpoint(self) -> dict:
        """Read feedback parameters; no spectroscopy module needs opening."""
        self._version_evidence()
        client = self._require_client()
        state = self._read_feedback_parameters(client)
        state["z_status"] = self._execute(client.zctrl.StatusGet)[0]
        return state

    def _read_feedback_parameters(self, client) -> dict:
        return {
            "bias_v": finite_float(self._execute(client.bias.Get), "Bias"),
            "current_a": self.read_current(),
            "setpoint_a": finite_float(self._execute(client.zctrl.SetpntGet), "Z setpoint"),
            "z_m": finite_float(self._execute(client.zctrl.ZPosGet), "Z position"),
            "z_feedback": self.z_feedback_enabled(),
        }

    @_serialized
    def apply_workpoint(self, point: Workpoint, *, expected_state: dict,
                        operator_confirmed: bool = False, cancel_event: Event | None = None) -> dict:
        """Change bias/setpoint only with active feedback, then verify both.

        A smaller current magnitude is set before bias; an increase is set
        afterwards. This is a feedback setpoint, not a current clamp. No
        feedback toggle, gain, calibration, safety limit or retry is added.
        """
        if operator_confirmed is not True:
            raise PermissionError("切换偏压和反馈电流设定值需要确认具体工作点")
        if not isinstance(point, Workpoint) or not point.resolved:
            raise ValueError("需要完整的偏压与反馈电流设定值")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("工作点切换已取消")
        fresh = self.read_relocation_state()
        if not fresh["z_feedback"] or fresh["z_status"] != 2:
            raise ValueError("分阶段工作点需要 Z 反馈为 On；请先在原生界面确认稳定工作点")
        if (not Workpoint(expected_state["bias_v"], expected_state["setpoint_a"]).matches(fresh)
                or fresh["z_feedback"] is not expected_state["z_feedback"]
                or fresh["z_status"] != expected_state["z_status"]):
            raise ValueError("确认后的工作点已改变，未切换")
        client = self._require_client()
        bias_changed = not np.isclose(point.bias_v, fresh["bias_v"], rtol=1e-6, atol=0)
        current_changed = not np.isclose(point.setpoint_a, fresh["setpoint_a"], rtol=1e-6, atol=0)
        operations = []
        if current_changed and abs(point.setpoint_a) <= abs(fresh["setpoint_a"]):
            operations.append(lambda: client.zctrl.SetpntSet(point.setpoint_a))
        if bias_changed:
            operations.append(lambda: client.bias.Set(point.bias_v))
        if current_changed and abs(point.setpoint_a) > abs(fresh["setpoint_a"]):
            operations.append(lambda: client.zctrl.SetpntSet(point.setpoint_a))
        attempted = False
        try:
            for operation in operations:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("工作点切换已取消，未执行后续写入")
                if not self.z_feedback_enabled() or self._execute(client.zctrl.StatusGet)[0] != 2:
                    raise ValueError("Z 反馈已离开 On，未执行后续写入")
                attempted = True
                self._execute(operation)
            result = self.read_relocation_state()
            if not point.matches(result) or not result["z_feedback"] or result["z_status"] != 2:
                raise ValueError("工作点读回不一致，未继续实验")
            return result
        except Exception as error:
            note = "部分设置可能已生效" if attempted else "未发送工作点写入"
            raise RuntimeError(f"工作点切换失败：{error}；{note}，请核对 Nanonis；不自动恢复或重试") from error

    @_serialized
    def read_relocation_state(self) -> dict:
        """Read the workpoint and reject overlapping operations before approval."""
        self._version_evidence()
        client = self._require_client()
        if self._execute(client.scan.StatusGet):
            raise ValueError("扫描仍在运行，不能切换工作点或换位置")
        if self._execute(client.get_module("BiasSpectr").StatusGet) != 0:
            raise ValueError("原生谱测仍在运行，不能切换工作点或换位置")
        z_status = self._execute(client.zctrl.StatusGet)[0]
        if z_status not in (1, 2):
            raise ValueError(f"Z 控制器状态 {z_status} 不适合切换工作点或换位置，请现场核实")
        return {**self._read_feedback_parameters(client), "z_status": z_status}

    @_serialized
    def read_current(self) -> float:
        """Read the instantaneous tunnelling current in amperes."""
        client = self._require_client()
        value = self._execute(lambda: float(client.current.Get()))
        if not np.isfinite(value):
            raise ValueError("Nanonis returned a non-finite current")
        return value

    @_serialized
    def set_bias_voltage(
        self, voltage: float, *, operator_confirmed: bool = False
    ) -> None:
        if operator_confirmed is not True:
            raise PermissionError("Operator confirmation is required before changing bias")
        voltage = finite_float(voltage, "Bias voltage")
        client = self._require_client()
        self._execute(lambda: client.bias.Set(float(voltage)))

    @_serialized
    def apply_voltage_pulse(
        self,
        voltage: float,
        duration_ms: float,
        *,
        operator_confirmed: bool = False,
    ) -> None:
        if operator_confirmed is not True:
            raise PermissionError("Operator confirmation is required before a pulse")
        voltage = finite_float(voltage, "Pulse voltage")
        duration_ms = finite_float(duration_ms, "Pulse duration")
        if duration_ms <= 0:
            raise ValueError("Pulse duration must be positive and finite")
        client = self._require_client()
        duration_s = float(duration_ms) / 1000.0
        pulse_timeout = duration_s + self.connection.response_timeout
        try:
            # Pulse waits for hardware completion, so its TCP reply can take
            # approximately the pulse duration rather than a normal command's
            # short response time. Restore the ordinary timeout before closing
            # the client if the reply fails, keeping socket cleanup ordered.
            with client.temporary_response_timeout(pulse_timeout):
                client.bias.Pulse(
                    duration_s,
                    float(voltage),
                    z_hold=1,
                    rel_abs=2,
                    wait_until_done=True,
                )
        except (TimeoutError, ConnectionError, OSError, ValueError):
            _logger.exception("Device command failed; invalidating TCP connection")
            self.disconnect()
            raise

    def _execute(self, operation: Callable[[], Any]) -> Any:
        """Invalidate a stream after transport or protocol parsing failures."""
        try:
            return operation()
        except (TimeoutError, ConnectionError, OSError, ValueError):
            _logger.exception("Device response failed; invalidating TCP connection")
            self.disconnect()
            raise

    @_serialized
    def read_native_end_state(self) -> dict:
        client = self._require_client()
        return {
            "bias_v": self._diagnostic_read("Bias.Get", client.bias.Get),
            "current_a": self._diagnostic_read("Current.Get", client.current.Get),
            "z_m": self._diagnostic_read("ZCtrl.ZPosGet", client.zctrl.ZPosGet),
            "z_feedback": self._diagnostic_read("ZCtrl.OnOffGet", self.z_feedback_enabled),
            "spectroscopy_status": self._diagnostic_read(
                "BiasSpectr.StatusGet", client.get_module("BiasSpectr").StatusGet),
        }

    def record_iv_outcome(self, **fields) -> None:
        if self._diagnostic is not None:
            self._diagnostic.record("iv_outcome", "IVSweepService", **fields)

    @_serialized
    def ensure_native_iv_module(self, *, operator_confirmed: bool = False) -> None:
        """Open once when unavailable, then wait with bounded read-only probes."""
        if operator_confirmed is not True:
            raise PermissionError("打开原生谱测模块须由明确的测量操作触发")
        self._version_evidence()
        client = self._require_client()
        module = client.get_module("BiasSpectr")
        def module_unavailable(message: str) -> bool:
            return "cannot access" in message and any(
                name in message for name in ("bias spectroscopy", "bias-spectroscopy")
            )

        def module_initializing(message: str) -> bool:
            return module_unavailable(message) or (
                "property node" in message and "biasspectr status get.vi" in message
            )

        try:
            self._execute(module.StatusGet)
            return
        except NanonisCommandError as error:
            message = str(error).lower()
            if not module_initializing(message):
                raise
            # Opening can return before the module's properties are readable.
            if module_unavailable(message):
                self._execute(module.Open)
        deadline = time.monotonic() + 2.0
        while True:
            try:
                self._execute(module.StatusGet)
                break
            except NanonisCommandError as error:
                if not module_initializing(str(error).lower()):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("Bias Spectroscopy 模块初始化未完成；尚未发送 Start") from error
                time.sleep(.05)

    @_serialized
    def configure_native_iv(
        self, config, *, expected_snapshot: dict | None = None, operator_confirmed: bool = False,
    ) -> dict:
        """Apply one approved request and verify its native readback.

        Native requests include timing, one forward sweep, Hold, Reset and no
        save dialog. Legacy batch requests change only range and point count.
        A partial update is never rolled back or retried.
        """
        from sitetune_stm.domain.iv_sweep import IVSweepConfig
        if operator_confirmed is not True:
            raise PermissionError("应用原生谱测参数属于设备写入，须先确认具体操作")
        if not isinstance(config, (IVSweepConfig, NativeIVConfig)):
            raise TypeError("config must be NativeIVConfig or IVSweepConfig")
        if expected_snapshot is None:
            self.ensure_native_iv_module(operator_confirmed=True)
        fresh = self.capture_iv_diagnostics(operator_read_confirmed=True)
        if not fresh["complete"]:
            raise ValueError("原生设置读取不完整，未应用：" + str(fresh["errors"]))
        if expected_snapshot is not None and not iv_snapshots_match(expected_snapshot, fresh):
            self._native_start_token = None
            raise ValueError("设备或原生设置已经变化，未应用；请重新读取和确认")
        require_idle_linear_iv(fresh)
        client = self._require_client()
        module = client.get_module("BiasSpectr")
        operations = native_setting_writes(config, fresh, module)
        for command, parameters, operation in operations:
            self._native_start_token = None
            self.diagnostic_phase("native_configuration")
            self._diagnostic.record("native_configuration", command, parameters=parameters)
            try:
                self._execute(operation)
            except Exception as error:
                self._diagnostic.record("native_configuration", command, error=str(error),
                                        state="configuration may be partially applied; no retry")
                raise
        result = self.capture_iv_diagnostics(operator_read_confirmed=True) if operations else fresh
        if expected_snapshot is not None and not iv_frozen_z_matches(expected_snapshot, result):
            self._native_start_token = None
            raise ValueError("应用原生参数后冻结 Z 或反馈状态已改变，未启动 I–V")
        limits = result.get("spectroscopy", {}).get("limits", {})
        props = result.get("spectroscopy", {}).get("props", {})
        if (not np.isclose(limits.get("start_value", np.nan), config.v_min, rtol=1e-6, atol=1e-6)
                or not np.isclose(limits.get("end_value", np.nan), config.v_max, rtol=1e-6, atol=1e-6)
                or props.get("num_points") != len(config.voltages)):
            raise ValueError("原生范围/点数的写后读回不一致；请检查日志，不自动重试")
        if isinstance(config, NativeIVConfig):
            if result.get("complete") is not True:
                raise ValueError("应用参数后的读取不完整，未启动：" + str(result.get("errors")))
            config.validate_readback(result["spectroscopy"])
        else:
            self._native_start_token = None
        return result

    def _scan_protocol_call(self, operation: Callable[[], Any]) -> Any:
        """Close a stream after malformed scan replies, but not on timeouts.

        Scan timeouts are handled by ``acquire_scan`` which first attempts to
        stop the controller. A malformed binary reply has no safe recovery
        path on the existing byte stream, so it is invalidated immediately.
        """
        try:
            return operation()
        except ValueError:
            self.disconnect()
            raise

    def _require_client(self) -> NanonisExperimentClient:
        if self._client is None:
            raise RuntimeError("Nanonis is not connected")
        self._attach_diagnostics(self._client, self._diagnostic_phase)
        return self._client


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _match_tip_shaper_snapshot(expected: dict, actual: dict, xy_tolerance_m: float) -> None:
    if (not isinstance(expected.get("version"), dict)
            or expected["version"].get("build") != actual["version"]["build"]
            or expected.get("endpoint") != actual["endpoint"]):
        raise ValueError("针尖处理设备连接或版本与确认快照不一致")
    expected_recipe = _tip_shaper_recipe(expected.get("recipe"))
    for name, value in expected_recipe.items():
        if not np.isclose(value, actual["recipe"][name], rtol=1e-6, atol=0):
            raise ValueError(f"原生针尖处理配方 {name} 与确认值不一致")
    before, now = expected["device"], actual["device"]
    _tip_shaper_device(before)
    _tip_shaper_device(now)
    if (before["scan_running"] or now["scan_running"]
            or not before["z_feedback"] or not now["z_feedback"]
            or before["z_status"] != 2 or now["z_status"] != 2):
        raise ValueError("针尖处理要求扫描空闲、Z 反馈开启且处于工作状态")
    for name in ("bias_v", "setpoint_a"):
        if not np.isclose(before[name], now[name], rtol=1e-6, atol=0):
            raise ValueError(f"针尖处理工作点 {name} 与确认值不一致")
    if not np.allclose(before["xy_m"], now["xy_m"], rtol=0, atol=xy_tolerance_m):
        raise ValueError("针尖处理 XY 位置与已授权位置不一致")
