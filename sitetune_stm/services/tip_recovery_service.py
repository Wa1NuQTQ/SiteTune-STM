"""One journaled native tip treatment, followed by a measured quality check."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from copy import deepcopy
from datetime import datetime, timezone
import json
from threading import Event
from typing import TYPE_CHECKING
from uuid import uuid4

from sitetune_stm.domain.scan import ScanConfig, ScanRole
from sitetune_stm.domain.serialization import diagnostic_value
from sitetune_stm.domain.values import finite_float
from sitetune_stm.domain.workpoint import Workpoint, imaging_readback
from sitetune_stm.services.scan_service import validate_tip_scan_resolution
from sitetune_stm.device.controller import (
    TipShaperExecutionUnknown,
    _match_tip_shaper_snapshot,
    _tip_shaper_device,
    _tip_shaper_recipe,
)

if TYPE_CHECKING:
    from sitetune_stm.domain.tip_recovery import TipRecoveryPlan
    from sitetune_stm.services.scan_service import ScanService


_TERMINAL_STATES = ("verified", "failed", "cancelled")
class TipRecoveryService:
    """Keep pending/unknown treatments blocking across sessions and restarts.

    The caller owns the one-treatment-per-run limit and the new molecular
    baseline after success. A clean bare-area scan verifies imaging quality;
    it is not evidence that any earlier molecular before/after pair is valid.
    """

    def __init__(self, scan_service: ScanService) -> None:
        self.scan_service = scan_service
        self.nanonis_service = scan_service.nanonis_service
        self.repository = scan_service.repository

    def assert_ready(self) -> None:
        """Check the whole database, not only the currently selected session."""
        with self.repository.database.connect() as connection:
            row = connection.execute(
                "SELECT id, state FROM tip_recovery_events "
                "WHERE state NOT IN (?, ?, ?) ORDER BY created_at LIMIT 1",
                _TERMINAL_STATES,
            ).fetchone()
        if row is not None:
            raise RuntimeError(
                f"针尖恢复记录 {row['id']} 尚未核实（{row['state']}）；"
                "请先人工检查设备，已阻止新的自动恢复和操纵"
            )
        unknown = self.nanonis_service.tip_shaper_unknown
        if unknown is not None:
            raise TipShaperExecutionUnknown("原生针尖处理结束状态尚未核实", unknown)

    def recover(
        self, plan: TipRecoveryPlan, base_config: ScanConfig,
        workpoint: Workpoint | dict, *,
        authorize: Callable[[str, dict], object], cancel_event: Event,
        progress: Callable[[str], None] | None = None,
        stability_tolerance_px: float = 5.0,
        trigger: dict | None = None,
    ) -> dict:
        plan = deepcopy(plan)
        if plan.confirmed is not True:
            raise PermissionError("自动针尖恢复需要已确认的处理位置及完整原生配方")
        region_config = plan.region_config(base_config)
        validate_tip_scan_resolution(region_config)
        requested = self._workpoint(workpoint)
        stability_tolerance_px = finite_float(stability_tolerance_px, "处理区允许位移")
        if stability_tolerance_px < 0:
            raise ValueError("处理区允许位移不能小于零")
        _tip_shaper_recipe(plan.recipe_snapshot.get("recipe"))
        _tip_shaper_device(plan.recipe_snapshot.get("device"))
        self.assert_ready()
        self._check_cancel(cancel_event)
        evidence = {
            "id": uuid4().hex, "created_at": self._now(),
            "session_id": self.repository.session_id or "",
            "plan": diagnostic_value(plan), "base_config": base_config.to_dict(),
            "region_config": region_config.to_dict(),
            "workpoint": {"bias_v": requested.bias_v, "setpoint_a": requested.setpoint_a},
            "stability_tolerance_px": stability_tolerance_px,
            "trigger": deepcopy(trigger),
            "phase": "preflight", "native_start_attempted": False,
            "verification_frames": [],
        }
        self._begin(evidence)
        try:
            evidence["before"] = self._read_legal_snapshot(plan, requested)
            self._notify(progress, "针尖恢复 · 移至已确认处理区")
            evidence["phase"] = "to_region"
            target = (plan.x_nm * 1e-9, plan.y_nm * 1e-9)
            evidence["at_region"] = self._move(
                plan, requested, target, "to_region", authorize, cancel_event,
            )
            self._write(evidence, "pending")

            expected = deepcopy(plan.recipe_snapshot)
            expected["device"] = deepcopy(evidence["at_region"]["device"])
            expected["device"]["xy_m"] = list(target)
            self._approve(authorize, "tip_condition", {
                "plan": plan, "expected_snapshot": deepcopy(expected),
                "timeout_s": plan.timeout_s,
            }, cancel_event)
            fresh = self._read_legal_snapshot(plan, requested, target)
            _match_tip_shaper_snapshot(expected, fresh, self._xy_tolerance_m)
            self._check_cancel(cancel_event)
            evidence["phase"] = "native_treatment"
            # Commit before the native call. A crash from this point must block
            # another treatment even if the controller received no reply.
            self._write(evidence, "executing")
            self._notify(progress, "针尖恢复 · 执行一次原生配方")
            native = self.nanonis_service.run_tip_shaper(
                expected_snapshot=expected, timeout_s=plan.timeout_s,
                operator_confirmed=True, cancel_event=cancel_event,
            )
            evidence["native"] = deepcopy(native)
            evidence["native_start_attempted"] = native.get("start_attempted") is True
            if native.get("completed") is not True:
                raise TipShaperExecutionUnknown("原生针尖处理未返回已完成证据", native)
            # The tip changed even if a later quality check fails or Stop was
            # requested during the native blocking call. Never compare across it.
            self.scan_service.tip_epoch = evidence["id"]
            evidence["tip_epoch"] = evidence["id"]
            evidence["after_treatment"] = self._read_legal_snapshot(plan, requested, target)
            self._write(evidence, "executing")
            self._check_cancel(cancel_event)

            evidence["phase"] = "verification"
            self._notify(progress, "针尖恢复 · 检查处理区成像")

            def before_frame(number: int) -> None:
                self._approve(authorize, "tip_verification_scan", {
                    "plan": plan, "config": region_config,
                    "frame_number": number,
                    "max_frames": self.scan_service.STABILITY_MAX_FRAMES,
                    "stability_tolerance_px": stability_tolerance_px,
                    "scan_direction": self.scan_service.next_scan_direction,
                }, cancel_event)
                self._read_legal_snapshot(plan, requested)

            def on_frame(number, scan) -> None:
                evidence["verification_frames"].append({
                    "frame_number": number, "scan_id": scan.id,
                    "stability": deepcopy(scan.stability),
                })
                self._write(evidence, "executing")

            verification = self.scan_service.acquire_stable(
                region_config, stability_tolerance_px,
                role=ScanRole.PREPARATION, operator_confirmed=True,
                cancel_event=cancel_event,
                workpoint=deepcopy(evidence["after_treatment"]["device"]),
                before_frame=before_frame, on_frame=on_frame, on_progress=progress,
            )
            evidence["verification_scan_id"] = verification.id
            self._check_cancel(cancel_event)
            self._read_legal_snapshot(plan, requested)
            self._notify(progress, "针尖恢复 · 返回原视野")
            evidence["phase"] = "return"
            evidence["returned"] = self._move(
                plan, requested, (base_config.center_x, base_config.center_y),
                "return", authorize, cancel_event,
            )
            self._check_cancel(cancel_event)
            evidence["phase"] = "complete"
            evidence["finished_at"] = self._now()
            self._write(evidence, "verified")
            return deepcopy(evidence)
        except TipShaperExecutionUnknown as error:
            evidence["native"] = deepcopy(error.evidence)
            evidence["native_start_attempted"] = error.evidence.get("start_attempted") is True
            self.nanonis_service.restore_tip_shaper_unknown(error.evidence)
            self._record_failure(evidence, "unknown", error)
            raise
        except CancelledError as error:
            self._record_failure(evidence, "cancelled", error)
            raise
        except Exception as error:
            self._record_failure(evidence, "failed", error)
            raise

    @property
    def _xy_tolerance_m(self) -> float:
        return self.nanonis_service.TIP_XY_READBACK_TOLERANCE_M

    @staticmethod
    def _workpoint(value: Workpoint | dict) -> Workpoint:
        if isinstance(value, Workpoint):
            point = value
        else:
            measured = imaging_readback(value)
            point = Workpoint(measured.get("bias_v"), measured.get("setpoint_a"))
        if not point.resolved:
            raise ValueError("针尖恢复需要完整且明确的扫描工作点")
        return point

    def _read_legal_snapshot(self, plan, workpoint, xy_m=None) -> dict:
        actual = self.nanonis_service.read_tip_shaper_snapshot(operator_read_confirmed=True)
        _tip_shaper_device(actual.get("device"))
        device = actual["device"]
        if (device["scan_running"] or not device["z_feedback"]
                or device["z_status"] != 2 or not workpoint.matches(device)):
            raise ValueError("针尖恢复需要扫描空闲、反馈 On 且当前工作点与计划一致")
        expected = deepcopy(plan.recipe_snapshot)
        # Live Z/current change over the surface. Their finiteness is checked;
        # only the authorised feedback workpoint is required to stay equal.
        expected["device"] = deepcopy(device)
        if xy_m is not None:
            expected["device"]["xy_m"] = list(xy_m)
        _match_tip_shaper_snapshot(expected, actual, self._xy_tolerance_m)
        return actual

    def _move(self, plan, workpoint, xy_m, phase, authorize, cancel_event) -> dict:
        self._approve(authorize, "tip_recovery_move", {
            "plan": plan, "x_m": xy_m[0], "y_m": xy_m[1], "phase": phase,
        }, cancel_event)
        self._read_legal_snapshot(plan, workpoint)
        self._check_cancel(cancel_event)
        self.nanonis_service.move_tip(*xy_m, operator_confirmed=True)
        return self._read_legal_snapshot(plan, workpoint, xy_m)

    @staticmethod
    def _approve(authorize, action, payload, cancel_event) -> None:
        TipRecoveryService._check_cancel(cancel_event)
        if authorize(action, deepcopy(payload)) is False:
            raise PermissionError(f"未授权针尖恢复操作：{action}")
        TipRecoveryService._check_cancel(cancel_event)

    @staticmethod
    def _check_cancel(cancel_event) -> None:
        if cancel_event.is_set():
            raise CancelledError("针尖恢复已取消；不再执行后续移动、处理或扫描")

    @staticmethod
    def _notify(progress, message) -> None:
        if progress is not None:
            progress(message)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _json(evidence) -> str:
        return json.dumps(diagnostic_value(evidence), ensure_ascii=False, allow_nan=False)

    def _begin(self, evidence) -> None:
        with self.repository.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            pending = connection.execute(
                "SELECT id FROM tip_recovery_events WHERE state NOT IN (?, ?, ?) LIMIT 1",
                _TERMINAL_STATES,
            ).fetchone()
            if pending is not None:
                raise RuntimeError(f"针尖恢复记录 {pending['id']} 尚未核实，未启动新的恢复")
            evidence["state"] = "pending"
            connection.execute(
                "INSERT INTO tip_recovery_events(id, session_id, created_at, state, evidence_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (evidence["id"], evidence["session_id"], evidence["created_at"],
                 "pending", self._json(evidence)),
            )

    def _write(self, evidence, state) -> None:
        evidence["state"] = state
        evidence["updated_at"] = self._now()
        with self.repository.database.connect() as connection:
            cursor = connection.execute(
                "UPDATE tip_recovery_events SET state = ?, evidence_json = ? WHERE id = ?",
                (state, self._json(evidence), evidence["id"]),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("针尖恢复记录丢失，已停止后续操作")

    def _record_failure(self, evidence, state, error) -> None:
        evidence["error"] = f"{type(error).__name__}: {error}"
        evidence["finished_at"] = self._now()
        error.tip_recovery_event_id = evidence["id"]
        try:
            self._write(evidence, state)
        except Exception as journal_error:
            # Keep the original failure and leave the earlier pending/executing
            # row blocking. A journal error must never permit a retry.
            error.add_note(f"恢复记录更新失败：{type(journal_error).__name__}: {journal_error}")
            self.nanonis_service.restore_tip_shaper_unknown({
                "id": evidence["id"], "state": "unknown", "error": evidence["error"],
                "journal_error": f"{type(journal_error).__name__}: {journal_error}",
            })
        error.tip_recovery_evidence = deepcopy(evidence)
