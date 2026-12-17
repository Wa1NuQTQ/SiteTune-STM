from __future__ import annotations

from dataclasses import dataclass

from sitetune_stm.domain.workpoint import Workpoint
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
class CleanRecipe:
    """Only the contact settings are shared. Enabling recovery is a separate choice."""

    hold_s: float
    bias_v: float = -.5
    setpoint_pa: float = 100.
    clean_pm: float = -900.

    def __post_init__(self):
        if not 0 < finite_float(self.hold_s, "关闭反馈后停留") <= 5:
            raise ValueError("请设置大于 0、至多 5 s 的反馈关闭时间")
        if not -900 <= finite_float(self.clean_pm, "清针深度") < 0:
            raise ValueError("清针深度须为负，下降幅度不超过 900 pm")
        Workpoint(self.bias_v, finite_float(self.setpoint_pa, "清针电流") * 1e-12)
