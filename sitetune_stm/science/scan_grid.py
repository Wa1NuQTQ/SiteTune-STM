"""Validate that the STM uses the planned scan frame."""
import math

from sitetune_stm.domain.scan import ScanConfig


GRID_SIDE_M = 7e-9


def validate_grid_frame(requested: ScanConfig, actual: ScanConfig, *, label: str = "九宫格") -> None:
    """Reject native clipping instead of manipulating an unintended frame."""
    for name in ("center_x", "center_y", "size_x", "size_y"):
        if not math.isclose(getattr(requested, name), getattr(actual, name),
                            rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(f"{label}扫描范围读回与计划不一致，已停止操纵和换位；请检查原生扫描范围")
