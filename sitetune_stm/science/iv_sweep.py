from __future__ import annotations

import math
from collections.abc import Iterable
from statistics import mean, median, stdev

from sitetune_stm.domain.iv_sweep import (
    CandidateReview,
    IVSweepRecord,
    IVSweepStatus,
)


def batch_statistics(
    records: Iterable[IVSweepRecord],
) -> dict[str, float | int | None]:
    values = [
        float(record.reviewed_voltage_v)
        for record in records
        if record.status is IVSweepStatus.COMPLETE
        and record.candidate_review is CandidateReview.INCLUDED
        and record.reviewed_voltage_v is not None
        and math.isfinite(float(record.reviewed_voltage_v))
    ]
    if not values:
        return {
            "count": 0,
            "mean_v": None,
            "median_v": None,
            "std_v": None,
            "min_v": None,
            "max_v": None,
        }
    return {
        "count": len(values),
        "mean_v": mean(values),
        "median_v": median(values),
        "std_v": stdev(values) if len(values) > 1 else 0.0,
        "min_v": min(values),
        "max_v": max(values),
    }
