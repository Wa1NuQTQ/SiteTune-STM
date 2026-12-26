"""Device operations allowed by one press of Start on the experiment map."""

import math
from dataclasses import dataclass, field

from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.scan import ScanConfig, ScanSettings
from sitetune_stm.domain.tip_recovery import CleanRecipe
from sitetune_stm.domain.workpoint import ManipulationWorkpoints
from sitetune_stm.science.scan_grid import GRID_SIDE_M
from sitetune_stm.science.corral_surface import SITE_CLEARANCE_M


def _same_frame(actual: ScanConfig, expected: ScanConfig) -> bool:
    dimensions = ("center_x", "center_y", "size_x", "size_y")
    sampling = ("pixels_x", "pixels_y", "channels", "direction")
    return (
        all(math.isclose(getattr(actual, key), getattr(expected, key), rel_tol=1e-6, abs_tol=1e-12)
            for key in dimensions)
        and all(getattr(actual, key) == getattr(expected, key) for key in sampling)
    )


def _inside(frame: ScanConfig, x_m: float, y_m: float) -> bool:
    return (abs(x_m - frame.center_x) <= frame.size_x / 2 + 1e-12
            and abs(y_m - frame.center_y) <= frame.size_y / 2 + 1e-12)


@dataclass
class MapRunAuthorization:
    frames: tuple[ScanConfig, ...]
    iv_config: NativeIVConfig
    workpoints: ManipulationWorkpoints | None
    recovery: CleanRecipe | None
    scan_settings: ScanSettings
    overview: ScanConfig | None = None
    gold_overview: tuple[str, ScanConfig] | None = None
    _cleaned: bool = field(init=False, default=False)
    _region_planned: bool = field(init=False, default=False)
    _active_cell: int = field(init=False, default=0)
    _frame_numbers: dict[tuple[int, str], int] = field(init=False, default_factory=dict)

    def install_frames(self, frames: tuple[ScanConfig, ...]) -> None:
        """Authorize the derived 7 nm cells inside this Start's frozen region."""
        if self.overview is None or self.frames or self._region_planned:
            raise ValueError("Cell plan already locked for this area")
        frames = tuple(frames)
        centers = set()
        for frame in frames:
            if (any(not math.isclose(size, GRID_SIDE_M, rel_tol=1e-6, abs_tol=1e-15)
                    for size in (frame.size_x, frame.size_y))
                    or (frame.pixels_x, frame.pixels_y, frame.channels, frame.direction) != (
                        self.overview.pixels_x, self.overview.pixels_y,
                        self.overview.channels, self.overview.direction)
                    or not _inside(self.overview, frame.center_x - frame.size_x / 2,
                                   frame.center_y - frame.size_y / 2)
                    or not _inside(self.overview, frame.center_x + frame.size_x / 2,
                                   frame.center_y + frame.size_y / 2)):
                raise ValueError("Cell extent or sampling outside the authorized region")
            center = (round(frame.center_x * 1e12), round(frame.center_y * 1e12))
            if center in centers:
                raise ValueError("Duplicate cells in region")
            centers.add(center)
        self.frames = frames
        self._region_planned = True

    def select_cell(self, index: int) -> None:
        if not 0 <= index < len(self.frames):
            raise ValueError("Cell ID outside the authorized plan")
        self._active_cell = index

    def check(self, action: str, payload: dict) -> None:
        if action == "overview_scan":
            if self.overview is None or self._region_planned:
                raise ValueError("Overview outside the authorized plan")
            self._check_scan(action, payload, self.overview)
            return
        frame = self.frames[self._active_cell] if self.frames else self.overview
        if frame is None or (not self.frames and action not in {
                "set_workpoint", "open_native_iv_module", "configure_native_iv"}):
            raise ValueError("No cell plan for this region")
        if action in {"wide_scan", "rescan", "tip_baseline_scan"}:
            self._check_scan(action, payload, frame)
        elif action == "clean_on_gold":
            self._check_recovery(action, payload, frame)
        elif action in {"open_native_iv_module", "configure_native_iv", "native_start"}:
            if payload["config"] != self.iv_config:
                raise ValueError("I–V settings outside the authorized plan. Queue stopped.")
        elif action == "move_tip":
            if not _inside(frame, payload["x_m"], payload["y_m"]):
                raise ValueError("Bias site outside the authorized scan. Queue stopped.")
        elif action == "set_workpoint":
            planned = getattr(self.workpoints, payload["phase"], None)
            if planned is None:
                raise ValueError("Setpoint outside the authorized plan. Queue stopped.")
            for key in ("bias_v", "setpoint_a"):
                value = getattr(planned, key)
                if value is not None and not math.isclose(value, getattr(payload["target"], key), rel_tol=1e-6):
                    raise ValueError("Setpoint outside the authorized plan. Queue stopped.")
        elif action in {"prepare_iv_tip_lift", "restore_iv_tip_lift"}:
            requested = payload["tip_lift_m"] if action == "prepare_iv_tip_lift" else payload["evidence"]["requested_m"]
            if (self.workpoints is None or self.workpoints.tip_lift_m is None
                    or not math.isclose(requested, self.workpoints.tip_lift_m, rel_tol=0, abs_tol=1e-15)):
                raise ValueError("Tip lift outside the authorized plan. Queue stopped.")
            if not _inside(frame, *payload["expected_xy"]):
                raise ValueError("Tip lift site outside the authorized scan. Queue stopped.")
        elif action == "grid_origin":
            raise ValueError("Relocation is not authorized in this map queue")
        else:
            raise ValueError(f"Unknown instrument action · {action}")

    def _check_scan(self, action: str, payload: dict, frame: ScanConfig) -> None:
        duration = self.scan_settings.overview_s if action == "overview_scan" else self.scan_settings.local_s
        if payload.get("frame_duration_s") != duration:
            raise ValueError("Frame duration outside the I–V plan")
        limit = self.scan_settings.max_frames
        number = payload.get("frame_number")
        if action == "tip_baseline_scan" and not self._cleaned:
            raise ValueError("Baseline after cleaning was not authorized")
        key = (self._active_cell, action)
        if (type(number) is not int or not 1 <= number <= limit or payload.get("frame_count") != limit
                or number != self._frame_numbers.get(key, 0) + 1
                or payload.get("stability_tolerance_px") != self.scan_settings.tolerance_px):
            raise ValueError("Frame number, limit or drift tolerance outside the authorized plan")
        if action == "rescan" and payload.get("post_attempt") != number:
            raise ValueError("Rescan frame number mismatch")
        if not _same_frame(payload["config"], frame):
            raise ValueError("Scan extent outside the authorized plan. Queue stopped.")
        self._frame_numbers[key] = number

    def _check_recovery(self, action: str, payload: dict, frame: ScanConfig) -> None:
        if self._cleaned or self.recovery is None or payload.get("recipe") != self.recovery:
            raise ValueError("Cleaning not authorized, recipe changed or already used")
        cfg = payload["overview"]
        if not ((self.overview and _same_frame(cfg, self.overview))
                or (self.gold_overview and self.gold_overview[0] == payload["overview_id"]
                    and _same_frame(cfg, self.gold_overview[1]))):
            raise ValueError("Cleaning overview outside the authorized area")
        x, y = payload["x_m"], payload["y_m"]
        if not _inside(cfg, x, y):
            raise ValueError("Bare gold site outside the verified overview")
        for area in self.frames or (frame,):
            dx = max(0., abs(x-area.center_x) - area.size_x/2)
            dy = max(0., abs(y-area.center_y) - area.size_y/2)
            if math.hypot(dx, dy) < SITE_CLEARANCE_M:
                raise ValueError("Bare gold site too close to a work cell. Stopped.")
        self._cleaned = True
