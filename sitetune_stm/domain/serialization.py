"""Portable JSON evidence shared by device diagnostics and saved records."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
import math
from pathlib import Path


def diagnostic_value(value):
    """Encode non-finite metadata explicitly without changing live values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"non_finite": str(value)}
    if isinstance(value, BaseException):
        return {"type": type(value).__name__, "message": str(value)}
    if isinstance(value, Enum):
        return diagnostic_value(value.value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"hex": value.hex()}
    if is_dataclass(value) and not isinstance(value, type):
        return diagnostic_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [diagnostic_value(item) for item in value]
    if hasattr(value, "tolist"):
        return diagnostic_value(value.tolist())
    if hasattr(value, "item"):
        return diagnostic_value(value.item())
    return str(value)
