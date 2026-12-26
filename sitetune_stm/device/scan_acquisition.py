"""One native Nanonis scan, from idle verification through frame readback."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
import logging
from threading import Event
import time
from typing import TYPE_CHECKING

import numpy as np

from nanonis.ExperimentClient import NanonisExperimentClient
from sitetune_stm.device.scan_timing import NativeFrameTiming
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, ScanConfig, ScanDirection
from sitetune_stm.domain.values import finite_float, integer_at_least
from sitetune_stm.science.scan_grid import validate_grid_frame

if TYPE_CHECKING:
    from sitetune_stm.device.controller import NanonisService
    from sitetune_stm.device.scan_preview import NativeScanPreview

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AcquiredScan:
    config: ScanConfig
    channels: dict[str, np.ndarray]
    nanonis_channel_names: dict[str, str]
    frame: tuple[float, float, float, float, float]
    buffer: tuple[int, tuple[int, ...], int, int]
    scan_timing: dict | None = None


class NativeScanAcquisition:
    """Own one Start/Stop lifecycle while the service holds its operation lock."""

    def __init__(
        self, service: NanonisService, client: NanonisExperimentClient,
        preview_factory: type[NativeScanPreview], transfer_timeout: float,
    ):
        self.client = client
        self.service = service
        self.preview_factory = preview_factory
        self._call = service._scan_protocol_call
        self.transfer_timeout = transfer_timeout
        self.stage = "checking scan idle state"
        self.start_attempted = False
        self.stop_attempted = False
        self.preview: NativeScanPreview | None = None

    def run(
        self, config: ScanConfig, direction: str, timeout_ms: int, cancel: Event | None,
        on_preview: Callable[[ScanConfig, np.ndarray], None] | None, *, frame_duration_s: float | None = None,
        accept_nonfinite_pixels: bool = False,
    ) -> AcquiredScan:
        timing = None
        evidence = None
        try:
            channels = self._configure(config, cancel)
            actual = config
            if frame_duration_s is not None:
                self.stage = "checking scan geometry for frame timing"
                scan = self.client.scan
                frame = tuple(self._call(scan.FrameGet))
                buffer = scan_buffer_tuple(self._call(scan.BufferGet))
                actual = _config_from_scan_readback(config, frame, buffer, channels)
                validate_grid_frame(config, actual, label="Timed")
                if (actual.pixels_x, actual.pixels_y) != (config.pixels_x, config.pixels_y):
                    raise ValueError("Sampling differs from the timed scan plan. Scan not started.")
            if cancel is not None and cancel.is_set():
                raise CancelledError("Scan canceled. Speed unchanged.")
            self.stage = "configuring and verifying scan speed" if frame_duration_s is not None else "reading scan speed"
            timing = NativeFrameTiming(self.client.scan, self._call, actual.size_x, actual.pixels_y, frame_duration_s)
            evidence = timing.apply()
            self.stage = "starting scan"
            if cancel is not None and cancel.is_set():
                raise CancelledError("Scan canceled before Start")
            # The instrument may be scanning even if the Start reply is lost.
            self.start_attempted = True
            self._call(lambda: self.client.scan.Start(direction=direction))
            _logger.info("Scan started at %s:%s; direction=%s; buffer=%sx%s; timeout_ms=%s",
                         self.service.connection.host, self.service.connection.port, direction,
                         config.pixels_x, config.pixels_y, timeout_ms)
            self._wait_for_frame(config, channels, direction, timeout_ms, cancel, on_preview, timing=timing)
            _logger.info("Scan stopped; reading frame data")
            completed = self._read_completed_frame(config, channels,
                **({"accept_nonfinite_pixels": True} if accept_nonfinite_pixels else {}))
        except Exception as exc:
            _logger.warning("Scan request failed while %s: %s", self.stage, exc)
            if (self.start_attempted and not self.stop_attempted
                    and self.client.ntcp is not None and self.client.ntcp.s is not None):
                try:
                    with self.client.temporary_response_timeout(self.transfer_timeout):
                        self.client.scan.Stop()
                except Exception:
                    # Report the original acquisition failure.
                    pass
            if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
                self.service.disconnect()
                if timing is not None:
                    exc.add_note("Connection status unknown. Check the scan speed in Nanonis.")
            elif timing is not None and self.service.is_connected():
                try:
                    timing.restore()
                except Exception as restore_error:
                    self._report_restore_error(restore_error)
                    exc.add_note(str(restore_error))
            if isinstance(exc, TimeoutError):
                raise TimeoutError(f"Nanonis scan request timed out while {self.stage}: {exc}") from exc
            raise
        finally:
            if self.preview is not None:
                self.preview.close(wait=True)
        if timing is not None:
            try:
                evidence.update(timing.restore())
                if evidence.get("manual_speed_preserved"):
                    _logger.info("Native scan speed changed by operator; retained current settings after completed frame")
            except Exception as error:
                # Keep the completed image. Its caller archives it before
                # stopping the queue on the recorded restoration failure.
                self._report_restore_error(error)
                evidence.update(restored=False, restore_error=str(error))
        return replace(completed, scan_timing=evidence)

    def _report_restore_error(self, error):
        _logger.warning("Could not verify restoration of scan speed: %s", error)
        if isinstance(error, (TimeoutError, ConnectionError, OSError)):
            self.service.disconnect()

    def _configure(self, config, cancel):
        scan = self.client.scan
        if self._call(scan.StatusGet):
            raise ValueError("Nanonis is scanning. Finish or stop the active scan first. No settings changed.")
        self.stage = "resolving scan channels"
        try:
            indexes = self.client.scan_channel_indexes_for_signal_names(config.channels)
        except ValueError as error:
            if not _is_scan_channel_configuration_error(error):
                self.service.disconnect()
            raise
        self.stage = "reading scan save properties"
        properties = self._call(scan.PropsGet)
        if cancel is not None and cancel.is_set():
            raise CancelledError("Scan canceled. No settings changed or scan started.")
        self.stage = "configuring scan frame"
        self._call(lambda: scan.FrameSet(config.center_x, config.center_y, config.size_x, config.size_y, 0.0))
        self._call(lambda: scan.BufferSet(channel_indexes=list(indexes), pixels=config.pixels_x, lines=config.pixels_y))
        self.stage = "configuring scan save properties"
        self._call(lambda: scan.PropsSet(
            continuous_scan=2, bouncy_scan=2, autosave=1,
            series_name=properties[3], comment=properties[4], modules_names=properties[5],
        ))
        self.stage = "verifying scan save properties"
        actual = self._call(scan.PropsGet)
        if tuple(actual[:3]) != (0, 0, 0) or actual[3:6] != properties[3:6]:
            raise ValueError("Check autosave All, single-frame mode, basename and comments. Readback mismatch. Scan not started.")
        return indexes

    def _stop(self, stage):
        self.stage = stage
        self.stop_attempted = True
        self._call(self.client.scan.Stop)

    def _wait_for_frame(self, config, indexes, direction, timeout_ms, cancel, on_preview, *, timing=None):
        self.stage = "waiting for scan to start"
        started = time.monotonic()
        deadline = started + timeout_ms / 1000
        start_deadline = min(deadline, started + self.service.connection.move_timeout_s)
        next_speed_read = started + 1.
        longest_duration = timing.evidence["readback_frame_s"] if timing else 0.
        timeout_slack = max(0., timeout_ms / 1000 - longest_duration)
        observed_running = False
        while True:
            if cancel is not None and cancel.is_set():
                self._stop("stopping cancelled scan")
                _logger.info("Scan cancelled; Stop acknowledged; frame discarded")
                raise CancelledError("Scan canceled. Incomplete frame discarded.")
            running = self._call(self.client.scan.StatusGet)
            if running:
                if (not observed_running and on_preview is not None and ANALYSIS_CHANNEL in config.channels
                        and self.service.connection.version >= 10255
                        and self.service.connection.iv_live_port not in (self.service.connection.port, self.service.connection.iv_stop_port)):
                    self.preview = self.preview_factory(
                        self.service.connection, config, indexes[config.channels.index(ANALYSIS_CHANNEL)], direction)
                    self.preview.start()
                observed_running = True
                self.stage = "waiting for scan completion"
                now = time.monotonic()
                if timing is not None and (now >= next_speed_read or now >= deadline):
                    changed_duration = timing.observe(now - started)
                    next_speed_read = time.monotonic() + 1.
                    if changed_duration is not None and changed_duration > longest_duration:
                        # A faster setting or toggling between two speeds must not
                        # keep an unresponsive scan alive indefinitely.
                        longest_duration = changed_duration
                        deadline = max(deadline, time.monotonic() + longest_duration + timeout_slack)
                        timing.evidence.setdefault("timeout_extensions", []).append(
                            dict(elapsed_s=now-started, deadline_elapsed_s=deadline-started))
                        _logger.info("Native scan speed changed during frame; nominal frame %.3f s; wait deadline %.3f s",
                                     changed_duration, deadline-started)
                if self.preview is not None and on_preview is not None:
                    image = self.preview.take()
                    if image is not None:
                        try:
                            on_preview(config, image)
                        except Exception:
                            _logger.exception("Disabling partial scan display after callback failure")
                            self.preview.close()
                            on_preview = None
            elif observed_running:
                # Initial idle replies can still refer to the previous frame.
                if self.preview is not None:
                    self.preview.close()
                if timing is not None:
                    timing.evidence.update(wait_elapsed_s=time.monotonic()-started,
                                           wait_timeout_s=deadline-started, configured_timeout_ms=timeout_ms)
                return
            remaining = (deadline if observed_running else start_deadline) - time.monotonic()
            if remaining <= 0:
                waiting_stage = self.stage
                self._stop("stopping scan after its timeout")
                self.stage = waiting_stage
                if not observed_running:
                    raise TimeoutError("Scan never entered the running state. Stop requested. Buffer ignored.")
                raise TimeoutError(f"scan timed out after {round((deadline-started)*1000)} ms")
            time.sleep(min(0.2 if observed_running else 0.05, remaining))

    def _read_completed_frame(self, config, indexes, *, accept_nonfinite_pixels=False):
        data_direction = 1 if config.direction is ScanDirection.FORWARD else 0
        channels = {}
        names = {}
        scan = self.client.scan
        with self.client.temporary_response_timeout(self.transfer_timeout):
            # Release scan-driven XY movement before the next positioning step.
            self._stop("stopping completed scan")
            for name, index in zip(config.channels, indexes, strict=True):
                self.stage = f"reading {name} scan data"
                names[name], channels[name] = self._read_channel(index, data_direction,
                    **({"accept_nonfinite_pixels": True} if accept_nonfinite_pixels else {}))
            self.stage = "reading scan metadata"
            frame = tuple(self._call(scan.FrameGet))
            buffer = scan_buffer_tuple(self._call(scan.BufferGet))
        config = _config_from_scan_readback(config, frame, buffer, indexes)
        shape = (config.pixels_y, config.pixels_x)
        for name, array in channels.items():
            if array.shape != shape:
                raise ValueError(f"Nanonis channel {name!r} returned {array.shape}; scan buffer reports {shape}")
        return AcquiredScan(config, channels, names, frame, buffer)

    def _read_channel(self, index, direction, *, accept_nonfinite_pixels=False):
        for attempt in range(2):
            name, data, _ = self._call(lambda: self.client.scan.FrameDataGrab(index, direction))
            array = np.asarray(data, dtype=np.float32)
            if accept_nonfinite_pixels or np.isfinite(array).all():
                return str(name), array
            if attempt == 0:
                time.sleep(0.1)
        raise ValueError(
            f"Nanonis channel {name!r} returned an incomplete frame (non-finite pixels); "
            "the scan may have been stopped early. The frame was not accepted and the queue will not continue"
        )


def scan_buffer_tuple(value: list) -> tuple[int, tuple[int, ...], int, int]:
    return int(value[0]), tuple(int(item) for item in value[1]), int(value[2]), int(value[3])


def _config_from_scan_readback(
    requested: ScanConfig,
    frame: tuple[float, ...],
    buffer: tuple[int, tuple[int, ...], int, int],
    channel_indexes: tuple[int, ...],
) -> ScanConfig:
    """Use hardware readback as the authoritative geometry for acquired data."""
    if len(frame) != 5:
        raise ValueError("Nanonis FrameGet must return five frame values")
    center_x, center_y, size_x, size_y, angle = (
        finite_float(value, f"scan frame {index}")
        for index, value in enumerate(frame)
    )
    if size_x <= 0 or size_y <= 0:
        raise ValueError("Nanonis returned non-positive scan frame dimensions")
    if abs(angle) > 1e-4:
        raise ValueError(
            f"Rotated Nanonis scan frames are unsupported (angle={angle:g} degrees)"
        )

    channel_count, actual_indexes, pixels_x, pixels_y = buffer
    expected_indexes = tuple(channel_indexes)
    if (
        channel_count != len(expected_indexes)
        or len(set(actual_indexes)) != len(actual_indexes)
        or set(actual_indexes) != set(expected_indexes)
    ):
        raise ValueError(
            "Nanonis scan buffer channels do not match the channels requested "
            f"(requested {expected_indexes}, read back {actual_indexes}; "
            "channel order is not significant)"
        )
    pixels_x = integer_at_least(pixels_x, "scan buffer pixels", 1)
    pixels_y = integer_at_least(pixels_y, "scan buffer lines", 1)

    return ScanConfig(
        center_x=center_x,
        center_y=center_y,
        size_x=size_x,
        size_y=size_y,
        pixels_x=pixels_x,
        pixels_y=pixels_y,
        channels=requested.channels,
        direction=requested.direction,
    )


def _is_scan_channel_configuration_error(error: ValueError) -> bool:
    return str(error).startswith(
        (
            "Signal is not assigned to an input slot:",
            "Signal is not available:",
        )
    )


def align_scan_config(config: ScanConfig) -> ScanConfig:
    """Apply Nanonis' 16-pixel buffer granularity at the hardware boundary."""
    pixels_x = max(16, (config.pixels_x // 16) * 16)
    pixels_y = max(16, (config.pixels_y // 16) * 16)
    if pixels_x == config.pixels_x and pixels_y == config.pixels_y:
        return config
    return replace(config, pixels_x=pixels_x, pixels_y=pixels_y)
