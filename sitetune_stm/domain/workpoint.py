"""Feedback workpoints for imaging, I-V initialization and post imaging."""
from dataclasses import dataclass, field
import math
import struct

from sitetune_stm.domain.values import finite_float


def tip_lift_value(value: float) -> float:
    value = finite_float(value, "Tip Lift")
    try:
        encoded = struct.unpack(">f", struct.pack(">f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError("Tip lift exceeds float32 range") from error
    if not math.isfinite(encoded) or (value != 0 and encoded == 0):
        raise ValueError("Tip lift cannot be encoded as a finite float32")
    return value


@dataclass(frozen=True)
class Workpoint:
    # None inherits the plan's initial readback, never the preceding phase.
    bias_v: float | None = None
    setpoint_a: float | None = None

    def __post_init__(self):
        for name in ("bias_v", "setpoint_a"):
            value = getattr(self, name)
            if value is None:
                continue
            value = finite_float(value, name)
            if value == 0:
                raise ValueError("Feedback bias and current must be nonzero. The I–V starting voltage may be zero.")
            if name == "bias_v" and abs(value) > 100:
                raise ValueError("Bias must be between −100 and 100 V")
            try:
                encoded = struct.unpack(">f", struct.pack(">f", value))[0]
            except (OverflowError, struct.error) as error:
                raise ValueError(f"{name} exceeds float32 range") from error
            if encoded == 0 or not math.isfinite(encoded):
                raise ValueError(f"{name} cannot be encoded as a nonzero float32")
            object.__setattr__(self, name, value)

    @property
    def configured(self):
        return self.bias_v is not None or self.setpoint_a is not None

    @property
    def resolved(self):
        return self.bias_v is not None and self.setpoint_a is not None

    def resolve(self, initial):
        return Workpoint(self.bias_v if self.bias_v is not None else initial["bias_v"],
                         self.setpoint_a if self.setpoint_a is not None else initial["setpoint_a"])

    def matches(self, state):
        return (self.resolved and math.isclose(self.bias_v, state["bias_v"], rel_tol=1e-6, abs_tol=0)
                and math.isclose(self.setpoint_a, state["setpoint_a"], rel_tol=1e-6, abs_tol=0))


@dataclass(frozen=True)
class ManipulationWorkpoints:
    scan: Workpoint = field(default_factory=Workpoint)
    manipulation: Workpoint = field(default_factory=Workpoint)
    rescan: Workpoint = field(default_factory=Workpoint)
    tip_lift_m: float | None = None

    def __post_init__(self):
        if any(not isinstance(getattr(self, name), Workpoint) for name in ("scan", "manipulation", "rescan")):
            raise TypeError("Each stage requires a Workpoint")
        if self.tip_lift_m is not None:
            object.__setattr__(self, "tip_lift_m", tip_lift_value(self.tip_lift_m))

    @property
    def configured(self):
        return self.tip_lift_m is not None or any(
            getattr(self, name).configured for name in ("scan", "manipulation", "rescan"))

    def resolve(self, initial):
        return ManipulationWorkpoints(*(getattr(self, name).resolve(initial)
                                        for name in ("scan", "manipulation", "rescan")),
                                      tip_lift_m=self.tip_lift_m)


def imaging_readback(metadata: dict | None) -> dict:
    """Return measured values from a raw scan readback or its stage envelope."""
    if not isinstance(metadata, dict):
        return {}
    state = metadata.get("scan_start_readback", metadata.get("after", metadata))
    if not isinstance(state, dict):
        return {}
    recorded = {}
    for key in ("bias_v", "setpoint_a"):
        if key in state:
            try:
                recorded[key] = finite_float(state[key], key)
            except ValueError:
                # Legacy or imported records may lack a usable measurement.
                continue
    if isinstance(state.get("z_feedback"), bool):
        recorded["z_feedback"] = state["z_feedback"]
    return recorded


def compare_imaging_workpoints(before: dict | None, after: dict | None) -> dict:
    """Check the recorded imaging settings without inferring missing values."""
    reference, rescan = imaging_readback(before), imaging_readback(after)
    differences = [
        key for key in ("bias_v", "setpoint_a")
        if key in reference and key in rescan
        and not math.isclose(reference[key], rescan[key], rel_tol=1e-6, abs_tol=0)
    ]
    feedback = reference.get("z_feedback"), rescan.get("z_feedback")
    if feedback == (True, False) or feedback == (False, True):
        differences.append("z_feedback")
    if differences:
        status = "mismatch"
    elif False in feedback:
        status = "feedback_inactive"
    elif len(reference) < 3 or len(rescan) < 3:
        status = "unrecorded"
    else:
        status = "matched"
    return {"status": status, "before": reference, "after": rescan, "differences": differences}
