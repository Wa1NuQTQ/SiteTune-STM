"""Parameters for one forward Nanonis Bias Spectroscopy measurement."""

from dataclasses import dataclass
import math

from sitetune_stm.domain.values import finite_float, integer_at_least


@dataclass(frozen=True)
class NativeIVConfig:
    # Native protocol units: volts, seconds and metres.
    v_min: float = 0.0
    v_max: float = 0.5
    num_points: int = 200
    z_averaging_time: float = 0.05
    initial_settling_time: float = 0.1
    settling_time: float = 0.05
    integration_time: float = 0.05
    end_settling_time: float = 0.1
    z_control_time: float = 0.2
    z_offset_m: float = 0.0
    stop_on_jump: bool = True
    jump_min_relative: float = 0.0  # Historical metadata only, unused by the current detector.
    jump_min_start_relative: float = 0.10

    def __post_init__(self):
        if not isinstance(self.stop_on_jump, bool):
            raise ValueError("stop_on_jump must be a boolean")
        relative = finite_float(self.jump_min_relative, "jump_min_relative")
        if not 0 <= relative <= 1:
            raise ValueError("Minimum jump must be between 0 and 100%")
        object.__setattr__(self, "jump_min_relative", relative)
        start_relative = finite_float(self.jump_min_start_relative, "jump_min_start_relative")
        if not 0 <= start_relative <= 1:
            raise ValueError("Stop threshold must be between 0 and 100%")
        object.__setattr__(self, "jump_min_start_relative", start_relative)
        for name in ("v_min", "v_max", "z_offset_m", *self.timing_fields):
            object.__setattr__(self, name, finite_float(getattr(self, name), name))
        if not -100 <= self.v_min < self.v_max <= 100:
            raise ValueError("Start voltage must be below end voltage, both within −100 to 100 V")
        object.__setattr__(self, "num_points", integer_at_least(self.num_points, "Samples", 2))
        if self.num_points > 10001:
            raise ValueError("At most 10,001 I–V samples")
        for name in self.timing_fields:
            if not 0 <= getattr(self, name) <= 60:
                raise ValueError(f"{name} must be between 0 and 60 s")
        if self.integration_time <= 0:
            raise ValueError("Integration time must be positive")

    @property
    def timing_fields(self):
        return ("z_averaging_time", "initial_settling_time", "settling_time",
                "integration_time", "end_settling_time", "z_control_time")

    @property
    def timing(self):
        return {**{name: getattr(self, name) for name in self.timing_fields},
                "z_offset": self.z_offset_m}

    @property
    def step(self):
        return (self.v_max - self.v_min) / (self.num_points - 1)

    @property
    def voltages(self):
        return tuple(self.v_min + self.step * index for index in range(self.num_points))

    @property
    def estimated_duration_s(self):
        return (self.z_averaging_time + self.initial_settling_time
                + self.num_points * (self.settling_time + self.integration_time)
                + self.end_settling_time + self.z_control_time)

    def validate_readback(self, native: dict) -> None:
        """Compare the applied settings using native float32 precision."""
        props = native["props"]
        if (props["num_points"] != self.num_points or props["num_sweeps"] != 1
                or props["back_sweep"] != 0 or props.get("save_dialog") != 0):
            raise ValueError("Native sample count, single forward sweep or save settings differ. Sweep not started.")
        for key, expected in (("start_value", self.v_min), ("end_value", self.v_max)):
            if not math.isclose(finite_float(native["limits"][key], key), expected,
                                rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Native voltage range differs. Sweep not started.")
        for key, expected in self.timing.items():
            tolerance = 1e-15 if key == "z_offset" else 1e-9
            if not math.isclose(finite_float(native["timing"][key], key), expected,
                                rel_tol=1e-6, abs_tol=tolerance):
                raise ValueError(f"{key} readback differs from the requested settings. Sweep not started.")
        advanced = native["advanced"]
        if advanced["reset_bias"] != 1 or advanced["z_controller_hold"] != 1:
            raise ValueError("Native Hold or Reset Bias readback differs. Sweep not started.")
