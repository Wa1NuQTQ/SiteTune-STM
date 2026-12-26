"""Validate that the STM uses the planned scan frame."""
import math

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, ScanConfig


GRID_SIDE_M = 7e-9


def is_molecule_annotation_config(config: ScanConfig) -> bool:
    """Use measured geometry, including a 7 nm frame recorded as an overview."""
    return (ANALYSIS_CHANNEL in config.channels
            and config.pixels_x == config.pixels_y
            and config.pixels_x in (256, MAP_PIXELS)
            and abs(config.size_x_nm - 7.0) < .1
            and abs(config.size_y_nm - 7.0) < .1)


def validate_grid_frame(requested: ScanConfig, actual: ScanConfig, *, label: str = "3 × 3 grid") -> None:
    """Reject native clipping instead of manipulating an unintended frame."""
    for name in ("center_x", "center_y", "size_x", "size_y"):
        if not math.isclose(getattr(requested, name), getattr(actual, name),
                            rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(f"{label} scan field differs from the plan. Manipulation and relocation stopped. Check Nanonis.")
