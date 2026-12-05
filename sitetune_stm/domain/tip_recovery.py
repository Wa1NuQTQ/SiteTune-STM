from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, ScanConfig
from sitetune_stm.domain.values import finite_float, integer_at_least


TIP_SHAPER_RECIPE_FIELDS = (
    "switch_off_delay_s", "change_bias", "bias_v", "tip_lift_m",
    "lift_time_1_s", "bias_lift_v", "bias_settling_time_s", "lift_height_m",
    "lift_time_2_s", "end_wait_time_s", "restore_feedback",
)
TIP_SHAPER_TIME_FIELDS = (
    "switch_off_delay_s", "lift_time_1_s", "bias_settling_time_s",
    "lift_time_2_s", "end_wait_time_s",
)
_FLOAT32_MAX = 3.4028234663852886e38


def tip_shaper_recipe(value: object) -> dict:
    """Validate the complete PropsGet schema, whose switches are plain 0/1."""
    if not isinstance(value, dict) or set(value) != set(TIP_SHAPER_RECIPE_FIELDS):
        raise ValueError("针尖处理配方需要完整且明确的 11 项原生设置")
    recipe = {}
    for name in TIP_SHAPER_RECIPE_FIELDS:
        if name in {"change_bias", "restore_feedback"}:
            flag = integer_at_least(value[name], name, 0)
            if flag > 1:
                raise ValueError(f"原生针尖处理 {name} 读回须为 0 或 1")
            recipe[name] = flag
        else:
            number = finite_float(value[name], name)
            if abs(number) > _FLOAT32_MAX:
                raise ValueError(f"原生针尖处理 {name} 超出 float32 范围")
            if name in TIP_SHAPER_TIME_FIELDS and number < 0:
                raise ValueError(f"原生针尖处理 {name} 不能为负")
            recipe[name] = number
    return recipe


def tip_shaper_nominal_duration(recipe: dict) -> float:
    # Bias settling also precedes the first ramp when Change Bias is enabled.
    return (sum(recipe[name] for name in TIP_SHAPER_TIME_FIELDS)
            + recipe["bias_settling_time_s"] * recipe["change_bias"])


def validate_tip_shaper_device(value: object) -> None:
    if not isinstance(value, dict):
        raise ValueError("针尖处理需要完整的设备工作点与位置读回")
    for name in ("bias_v", "setpoint_a", "current_a", "z_m"):
        finite_float(value.get(name), name)
    if not isinstance(value.get("z_feedback"), bool) or not isinstance(value.get("scan_running"), bool):
        raise ValueError("针尖处理需要明确的反馈与扫描状态")
    state = integer_at_least(value.get("z_status"), "Z controller state", 1)
    if state > 6:
        raise ValueError("Z 控制器状态不在原生 1–6 范围内")
    xy = value.get("xy_m")
    if not isinstance(xy, (tuple, list)) or len(xy) != 2:
        raise ValueError("针尖处理需要明确的 XY 位置")
    for coordinate in xy:
        finite_float(coordinate, "针尖处理 XY 位置")


@dataclass(frozen=True)
class TipRecoveryPlan:
    """One explicitly confirmed bare-substrate treatment for a single motor position."""

    x_nm: float
    y_nm: float
    radius_nm: float
    clearance_nm: float
    timeout_s: float
    recipe_snapshot: dict
    confirmed: bool = False
    _snapshot_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("x_nm", "y_nm", "radius_nm", "clearance_nm", "timeout_s"):
            object.__setattr__(self, name, finite_float(getattr(self, name), name))
        if self.radius_nm <= 0 or self.clearance_nm < 0:
            raise ValueError("处理区半宽必须大于零，安全间距不能小于零")
        if not 1 <= self.timeout_s <= 300:
            raise ValueError("针尖处理等待上限须为 1–300 s")
        if self.confirmed is not True:
            raise ValueError("请先验证裸基底处理区和原生针尖处理配方")
        snapshot = deepcopy(self.recipe_snapshot)
        if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("recipe"), dict)
                or not isinstance(snapshot.get("device"), dict)
                or not isinstance(snapshot.get("endpoint"), dict)
                or not snapshot.get("endpoint", {}).get("host")
                or not snapshot.get("endpoint", {}).get("port")
                or snapshot.get("version") is None):
            raise ValueError("请先读取当前连接的原生针尖处理配方")
        recipe = tip_shaper_recipe(snapshot["recipe"])
        if recipe["restore_feedback"] != 1:
            raise ValueError("原生针尖处理配方必须恢复反馈")
        duration = tip_shaper_nominal_duration(recipe)
        if duration <= 0 or duration >= self.timeout_s:
            raise ValueError("针尖处理等待上限必须大于完整原生配方时长")
        validate_tip_shaper_device(snapshot["device"])
        device = snapshot["device"]
        if device["scan_running"] or not device["z_feedback"] or device["z_status"] != 2:
            raise ValueError("确认针尖处理配方时须扫描空闲、反馈开启且处于工作状态")
        endpoint = snapshot["endpoint"]
        if not isinstance(endpoint["host"], str) or not endpoint["host"].strip():
            raise ValueError("针尖处理连接主机无效")
        port = integer_at_least(endpoint["port"], "针尖处理连接端口", 1)
        if port > 65535:
            raise ValueError("针尖处理连接端口须为 1–65535")
        if not isinstance(snapshot["version"], dict):
            raise ValueError("缺少针尖处理设备版本读回")
        integer_at_least(snapshot["version"].get("build"), "针尖处理设备版本", 1)
        encoded = json.dumps(snapshot, sort_keys=True, allow_nan=False)
        object.__setattr__(self, "recipe_snapshot", snapshot)
        object.__setattr__(self, "_snapshot_json", encoded)

    def validate_frames(self, frames) -> None:
        if json.dumps(self.recipe_snapshot, sort_keys=True, allow_nan=False) != self._snapshot_json:
            raise ValueError("针尖处理快照已改变，请重新读取和确认")
        frames = tuple(frames)
        if not frames or any(not isinstance(frame, ScanConfig) for frame in frames):
            raise ValueError("缺少本轮实验视野，不能核对处理区")
        # Protect the whole acquisition field, including undetected molecules.
        # The actual verification field is a square, so check its full extent.
        for frame in frames:
            gap_x = max(0.0, abs(self.x_nm - frame.center_x_nm)
                        - self.radius_nm - frame.size_x_nm / 2)
            gap_y = max(0.0, abs(self.y_nm - frame.center_y_nm)
                        - self.radius_nm - frame.size_y_nm / 2)
            if math.hypot(gap_x, gap_y) <= self.clearance_nm:
                raise ValueError("针尖处理区与实验视野或安全间距重叠")

    def region_config(self, base_config: ScanConfig) -> ScanConfig:
        self.validate_frames((base_config,))
        return ScanConfig.from_nanometres(
            self.x_nm, self.y_nm, self.radius_nm * 2, self.radius_nm * 2,
            base_config.pixels_x, base_config.pixels_y, (ANALYSIS_CHANNEL,),
            base_config.direction,
        )
