from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
from threading import Event, Thread
from time import monotonic_ns

import numpy as np

from sitetune_stm.domain.iv_sweep import IVPoint, IVSweepConfig, IVSweepStatus
from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.values import finite_float
from sitetune_stm.science.iv_live import (
    EARLY_LEVEL_SIGMA,
    EARLY_STEP_SIGMA,
    EARLY_TREND_HISTORY_POINTS,
    JUMP_DETECTION_METHOD,
    JUMP_SIGMA_THRESHOLD,
    LOCAL_STEP_FRACTION,
    LOCAL_STEP_HISTORY,
    STARTUP_MIN_PLATFORMS,
    STARTUP_RANGE_MULTIPLE,
    TREND_EVIDENCE_SIGMA,
    TREND_HISTORY_POINTS,
    TREND_STRONG_SIGMA,
    WEAK_DROP_SIGMA,
    LiveJumpDetector,
)
from sitetune_stm.device.controller import NanonisService
from sitetune_stm.device.spectroscopy import (
    iv_snapshot_fingerprint, iv_snapshots_match, native_iv_points, validate_native_settings,
)


@dataclass(frozen=True)
class IVSweepResult:
    """Native integrated I–V trace; state verification is read-only."""

    config: NativeIVConfig | IVSweepConfig
    points: tuple[IVPoint, ...]
    status: IVSweepStatus
    initial_bias_v: float | None = None
    initial_z_feedback: bool | None = None
    restored: bool = False  # Legacy field: end bias/feedback matched, no restoration write.
    error: str | None = None
    candidate_voltage_v: float | None = None
    candidate_score: float | None = None
    diagnostic_path: str | None = None
    native_parameters: tuple[float | None, ...] = ()
    started: bool = False
    warnings: tuple[str, ...] = ()
    live_points: tuple[IVPoint, ...] = ()
    stop_reason: str | None = None
    jump_evidence: dict | None = None

    @property
    def completed(self) -> bool:
        return self.status is IVSweepStatus.COMPLETE

    @property
    def cancelled(self) -> bool:
        return self.status is IVSweepStatus.CANCELLED


class IVSweepService:
    """Delegate initialization, Z hold, integration and end handling to Nanonis.

    Apply native parameters, never manually step Bias or switch Z feedback.
    Start returns integrated data on its own stream. Independent connections
    publish live observations and send native Stop while Start is blocked.
    """

    def __init__(self, nanonis: NanonisService) -> None:
        if nanonis is None:
            raise ValueError("IVSweepService requires NanonisService")
        self.nanonis = nanonis

    def run(
        self, config: NativeIVConfig | IVSweepConfig, *, operator_confirmed: bool = False,
        operator_settings_reviewed: bool = False, expected_snapshot: dict | None = None,
        cancel_event: Event | None = None,
        point_ready: Callable[[IVPoint], None] | None = None,
        live_point_ready: Callable[[IVPoint], None] | None = None,
    ) -> IVSweepResult:
        if not isinstance(config, (NativeIVConfig, IVSweepConfig)):
            raise TypeError("config must be NativeIVConfig or IVSweepConfig")
        if operator_confirmed is not True:
            raise PermissionError("Confirm one native Bias Spectroscopy sweep")
        apply_parameters = isinstance(config, NativeIVConfig)
        if not apply_parameters and (operator_settings_reviewed is not True or expected_snapshot is None):
            raise PermissionError("Read and verify native settings for this legacy batch first.")
        event = cancel_event if cancel_event is not None else Event()
        with self.nanonis._operation_lock:
            if not self.nanonis.is_connected():
                raise ConnectionError("Connect the STM before starting I–V")
            if event.is_set():
                return IVSweepResult(config, (), IVSweepStatus.CANCELLED,
                                    error="Native sweep not started. No write sent.")
            initial_bias = None
            initial_feedback = None
            started = False
            points: tuple[IVPoint, ...] = ()
            parameters: tuple[float | None, ...] = ()
            diagnostic_path = expected_snapshot.get("diagnostic_path") if expected_snapshot else None
            warnings = ()
            live_state = {"points": [], "candidate": None, "error": None,
                          "stop_reason": None, "jump": None, "weak_jump": None}
            monitor = None
            try:
                if apply_parameters:
                    fresh = self.nanonis.configure_native_iv(
                        config, operator_confirmed=True, expected_snapshot=expected_snapshot)
                else:
                    validate_native_settings(config, expected_snapshot)
                    if expected_snapshot.get("fingerprint") != iv_snapshot_fingerprint(expected_snapshot):
                        raise ValueError("Native settings changed. Read and verify again.")
                    fresh = self.nanonis.capture_iv_diagnostics(operator_read_confirmed=True)
                    if not iv_snapshots_match(expected_snapshot, fresh):
                        raise ValueError("Settings or setpoint changed. Read and verify again before starting.")
                diagnostic_path = fresh.get("diagnostic_path")
                warnings = tuple(fresh.get("warnings", {}).values())
                validate_native_settings(config, fresh)
                initial_bias = finite_float(fresh["device"]["bias_v"], "Initial bias")
                initial_feedback = fresh["device"]["z_feedback"]
                if not isinstance(initial_feedback, bool):
                    raise ValueError("Initial Z feedback status unknown")
                if event.is_set():
                    return IVSweepResult(config, (), IVSweepStatus.CANCELLED,
                                        initial_bias_v=initial_bias,
                                        initial_z_feedback=initial_feedback,
                                        diagnostic_path=diagnostic_path, warnings=warnings)
                # All auxiliary handshakes and live signal validation precede
                # the first measurement command. No unprotected fallback.
                monitor = self.nanonis.prepare_native_iv_monitor()
                if event.is_set():
                    return IVSweepResult(config, (), IVSweepStatus.CANCELLED,
                                        initial_bias_v=initial_bias, initial_z_feedback=initial_feedback,
                                        diagnostic_path=diagnostic_path)
                done, sent = Event(), Event()
                watcher = Thread(target=self._observe, args=(
                    monitor, config, sent, done, event, live_point_ready, live_state,
                    initial_bias, fresh["spectroscopy"].get("timing", {}).get("z_offset")),
                    name="native-iv-live", daemon=True)
                watcher.start()
                # A missing Start reply cannot establish whether the device is running.
                started = True
                try:
                    raw = self.nanonis.start_native_bias_spectroscopy(
                        operator_confirmed=True, operator_settings_reviewed=True,
                        expected_fingerprint=fresh["fingerprint"], on_start_sent=sent.set)
                except Exception:
                    if sent.is_set():
                        self._stop_monitor(monitor, live_state, "start_failure")
                    raise
                finally:
                    done.set()
                    watcher.join(timeout=3.0)
                    if watcher.is_alive():
                        live_state["error"] = "Live monitor did not stop in time"
                        monitor.close()
                        watcher.join(timeout=1.0)
                # Optional parameters such as Final Z may be unavailable when
                # their native recording option is off. Preserve raw evidence
                # in the transport log and represent missing metadata as None.
                parameters = tuple(float(value) if np.isfinite(float(value)) else None
                                   for value in raw.get("parameters", ()))
                self.nanonis.diagnostic_phase("native_end_readback")
                end = self.nanonis.read_native_end_state()
                verified = (
                    end["spectroscopy_status"] == 0
                    and math.isclose(finite_float(end["bias_v"], "End bias"), initial_bias,
                                     rel_tol=1e-6, abs_tol=1e-6)
                    and end["z_feedback"] is initial_feedback
                )
                points = native_iv_points(config, raw, stopped=live_state["stop_reason"] is not None)
                if point_ready is not None:
                    for point in points:
                        point_ready(point)
                if live_state["error"] is not None:
                    raise ValueError("Live monitoring failed · " + str(live_state["error"]))
                if not verified:
                    raise ValueError("Final bias, feedback or run state unexpected. Check the instrument. No automatic restore.")
                stopped = live_state["stop_reason"] is not None or len(points) != len(config.voltages)
                status = IVSweepStatus.CANCELLED if stopped else IVSweepStatus.COMPLETE
                candidate = live_state["candidate"]
                self._record(config, started=True, status=status.value, point_count=len(points),
                             live_points=live_state["points"], stop_reason=live_state["stop_reason"],
                             jump=live_state["jump"], weak_jump=live_state["weak_jump"],
                             start_reference=live_state.get("start_reference"),
                             bias_feedback_readback_match=True)
                return IVSweepResult(
                    config, points, status,
                    initial_bias_v=initial_bias, initial_z_feedback=initial_feedback,
                    restored=True, diagnostic_path=diagnostic_path,
                    native_parameters=parameters, started=True,
                    warnings=warnings,
                    live_points=tuple(live_state["points"]),
                    candidate_voltage_v=candidate[0] if candidate else None,
                    candidate_score=candidate[1] if candidate else None,
                    stop_reason=live_state["stop_reason"] or ("native_stop" if stopped else None),
                    jump_evidence=live_state["jump"],
                )
            except Exception as error:
                note = (
                    ". Start attempted. Spectroscopy may still be running. Verify in Nanonis. Do not retry automatically."
                    if started else (". Start not sent. Panel settings may have changed. Check the log."
                                     if apply_parameters else ". No spectroscopy write sent.")
                )
                self._record(config, started=started, status="failed", error=str(error),
                             point_count=len(points), live_points=live_state["points"],
                             stop_reason=live_state["stop_reason"], jump=live_state["jump"],
                             weak_jump=live_state["weak_jump"], start_reference=live_state.get("start_reference"),
                             bias_feedback_readback_match=False)
                candidate = live_state["candidate"]
                return IVSweepResult(
                    config, points, IVSweepStatus.FAILED,
                    initial_bias_v=initial_bias, initial_z_feedback=initial_feedback,
                    error=(f"{type(error).__name__}: {error}"
                           + (f". Live monitor · {live_state['error']}" if live_state["error"] else "") + note),
                    diagnostic_path=diagnostic_path, native_parameters=parameters,
                    started=started, warnings=warnings,
                    live_points=tuple(live_state["points"]), stop_reason=live_state["stop_reason"],
                    candidate_voltage_v=candidate[0] if candidate else None,
                    candidate_score=candidate[1] if candidate else None,
                    jump_evidence=live_state["jump"],
                )
            finally:
                if monitor is not None:
                    monitor.close()

    @staticmethod
    def _stop_monitor(monitor, state, reason):
        try:
            if monitor.stop(reason):
                state["stop_reason"] = state["stop_reason"] or reason
        except Exception as error:
            state["error"] = f"{state['error'] or ''}. Stop unconfirmed · {error}"
            # Stop was attempted once even if its reply was lost.
            if monitor.stop_sent:
                state["stop_reason"] = state["stop_reason"] or reason

    @classmethod
    def _observe(cls, monitor, config, sent, done, cancel, callback, state,
                 workpoint_bias=None, z_offset_m=None):
        voltages = config.voltages
        step = config.step
        tolerance = max(1e-6, abs(step) * 1e-4)
        starts_at_workpoint = (workpoint_bias is not None
                               and abs(workpoint_bias - config.v_min) <= tolerance)
        # At identical bias the feed cannot tell pre-offset Z averaging
        # from the first sweep plateau. Keep the noise-based protection.
        ambiguous_start = starts_at_workpoint and z_offset_m != 0.0
        detector = LiveJumpDetector(config, baseline_currents=monitor.baseline_currents,
                                    start_phase_ambiguous=ambiguous_start)
        active_seen = False
        last_voltage = None
        while not sent.wait(0.01):
            if done.is_set():
                return
        try:
            while not done.is_set():
                # Start has been sent, but native positioning/initialization
                # can still report idle. Cancellation must not wait for the
                # first active status or another live sample.
                if cancel.is_set():
                    cls._stop_monitor(monitor, state, "operator_cancel")
                    return
                if not active_seen:
                    # Gate only the beginning of Start. Repeating this extra
                    # round trip before every sample delays jump detection.
                    active_seen = monitor.status() != 0
                    if not active_seen:
                        done.wait(0.005)
                        continue
                if cancel.is_set():
                    cls._stop_monitor(monitor, state, "operator_cancel")
                    return
                point = monitor.read_point()
                if done.is_set():
                    return
                observed = monotonic_ns()
                if cancel.is_set():
                    cls._stop_monitor(monitor, state, "operator_cancel")
                    return
                # Native Z averaging occurs at the initial workpoint before
                # the ramp to the start bias; don't draw it as sweep data.
                if not config.v_min - tolerance <= point.voltage_v <= config.v_max + tolerance:
                    continue
                if (last_voltage is None and workpoint_bias is not None and not starts_at_workpoint
                        and abs(point.voltage_v - workpoint_bias) <= tolerance):
                    continue
                index = round((point.voltage_v - config.v_min) / step)
                if not 0 <= index < len(voltages):
                    continue
                if abs(point.voltage_v - voltages[index]) > tolerance:
                    continue
                if last_voltage is not None and point.voltage_v < last_voltage - tolerance:
                    # An in-range workpoint may precede the native ramp to
                    # v_min. Reset that baseline when the real sweep starts.
                    if abs(point.voltage_v - config.v_min) > tolerance:
                        continue
                    detector = LiveJumpDetector(config, baseline_currents=monitor.baseline_currents,
                                                start_phase_ambiguous=ambiguous_start)
                    state["weak_jump"] = None
                # If TCP publication skipped v_min, still monitor subsequent
                # plateaus rather than silently disabling the entire sweep.
                last_voltage = point.voltage_v
                state["points"].append(point)
                candidate = detector.observe(point)
                if candidate is not None and state["candidate"] is None:
                    state["candidate"] = candidate
                    state["jump"] = {**detector.evidence, "observed_monotonic_ns": observed,
                                     "detected_monotonic_ns": monotonic_ns()}
                stop_now = candidate is not None and config.stop_on_jump
                if stop_now:
                    # Stop first: plotting, callbacks and outcome logging may
                    # block and must not allow the voltage to keep advancing.
                    cls._stop_monitor(monitor, state, "current_jump")
                if candidate is not None:
                    # Annotate the saved live trigger only after urgent Stop.
                    point = replace(point, candidate=True, jump_score=candidate[1])
                    state["points"][-1] = point
                if detector.weak_evidence is not None and state.get("weak_jump") is None:
                    state["weak_jump"] = detector.weak_evidence
                if callback is not None:
                    callback(point)
                if stop_now:
                    return
        except Exception as error:
            state["error"] = f"{type(error).__name__}: {error}"
            cls._stop_monitor(monitor, state, "monitor_failure")
        finally:
            state["start_reference"] = detector.start_reference

    def _record(self, config: NativeIVConfig | IVSweepConfig, **fields) -> None:
        self.nanonis.record_iv_outcome(
            requested_range_v=[config.v_min, config.v_max], requested_step_v=config.step,
            requested_point_count=len(config.voltages),
            jump_detection={"method": JUMP_DETECTION_METHOD, "direction": "signed_current_bidirectional",
                            "start_current_change_fraction": config.jump_min_start_relative,
                            "adjacent_platform_fraction": config.jump_min_start_relative / 2,
                            "confirmed_step_history_points": LOCAL_STEP_HISTORY,
                            "confirmed_step_fraction": LOCAL_STEP_FRACTION,
                            "sigma_threshold": JUMP_SIGMA_THRESHOLD,
                            "trend_strong_sigma": TREND_STRONG_SIGMA,
                            "trend_evidence_sigma": TREND_EVIDENCE_SIGMA,
                            "trend_history_points": TREND_HISTORY_POINTS,
                            "early_trend_history_points": EARLY_TREND_HISTORY_POINTS,
                            "early_step_sigma": EARLY_STEP_SIGMA, "early_level_sigma": EARLY_LEVEL_SIGMA,
                            "startup_min_platforms": STARTUP_MIN_PLATFORMS,
                            "startup_range_multiple": STARTUP_RANGE_MULTIPLE,
                            "weak_sigma_threshold": WEAK_DROP_SIGMA}, **fields)
