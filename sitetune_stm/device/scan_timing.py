"""Observe native scan speed and optionally apply a single frame's planned timing."""
from dataclasses import asdict, dataclass, replace
from math import isclose

from sitetune_stm.domain.values import finite_float


@dataclass(frozen=True)
class _Speed:
    forward_m_s: float
    backward_m_s: float
    forward_line_s: float
    backward_line_s: float
    keep_parameter: int
    ratio: float

    @classmethod
    def read(cls, scan, call):
        speed = cls(*call(scan.SpeedGet))
        for value in (speed.forward_m_s, speed.backward_m_s, speed.forward_line_s,
                      speed.backward_line_s, speed.ratio):
            if finite_float(value, "Scan speed readback") <= 0:
                raise ValueError("Scan speed, line time and forward/backward ratio must be positive")
        if speed.keep_parameter not in (0, 1):
            raise ValueError("Invalid Nanonis scan speed hold mode")
        return speed

    def set(self, scan, call):
        # SpeedSet accepts 0 to leave the current keep-parameter mode as-is.
        call(lambda: scan.SpeedSet(fwd_speed=self.forward_m_s, bwd_speed=self.backward_m_s,
                                   fwd_line_time=self.forward_line_s, bwd_line_time=self.backward_line_s,
                                   const_param=0, speed_ratio=self.ratio))

    def matches(self, other):
        return (self.keep_parameter == other.keep_parameter
                and all(isclose(a, b, rel_tol=1e-5) for a, b in (
                    (self.ratio, other.ratio),
                    (self.forward_m_s, other.forward_m_s), (self.backward_m_s, other.backward_m_s),
                    (self.forward_line_s, other.forward_line_s), (self.backward_line_s, other.backward_line_s))))


class NativeFrameTiming:
    def __init__(self, scan, call, width_m, lines, duration_s):
        self.scan = scan
        self.call = call
        self.original = _Speed.read(scan, call)
        self.lines = lines
        self.duration_s = duration_s
        self.applied = None
        self.observed = None
        self.operator_changed = False
        self.evidence = None
        self.requested = None
        if duration_s is None:
            return  # Observe an untimed frame without writing any native speed settings.
        # A slow-axis line includes both lateral passes, even when keeping
        # just the forward Z channel. Ratio is backward speed / forward speed.
        ratio = self.original.ratio
        backward = duration_s / lines / (1 + ratio)
        forward = backward * ratio
        self.requested = replace(self.original, forward_m_s=width_m / forward,
                                 backward_m_s=width_m / backward, forward_line_s=forward,
                                 backward_line_s=backward)

    def _matches_request(self, speed):
        if self.requested is None:
            return False
        # Nanonis quantizes line time. Compare in whole-frame seconds at the
        # precision of the requested duration, for both passes together.
        duration = (speed.forward_line_s + speed.backward_line_s) * self.lines
        return (speed.keep_parameter == self.original.keep_parameter
                and isclose(speed.ratio, self.original.ratio, rel_tol=1e-5)
                and abs(duration - self.duration_s) <= 0.5
                and abs(speed.forward_line_s - self.requested.forward_line_s) * self.lines <= 0.5
                and abs(speed.backward_line_s - self.requested.backward_line_s) * self.lines <= 0.5)

    def apply(self):
        measured = self.original
        if self.duration_s is not None and not self._matches_request(measured):
            self.requested.set(self.scan, self.call)
            measured = _Speed.read(self.scan, self.call)
        duration = (measured.forward_line_s + measured.backward_line_s) * self.lines
        if self.duration_s is not None and not self._matches_request(measured):
            raise ValueError(f"Duration or direction mismatch. Planned {self.duration_s:g} s, "
                             f"read back {duration:.3f} s. Scan not started.")
        self.applied = measured
        self.observed = measured
        self.evidence = dict(target_frame_s=self.duration_s, readback_frame_s=duration, lines=self.lines,
                             forward_line_s=measured.forward_line_s, backward_line_s=measured.backward_line_s,
                             speed_ratio=measured.ratio, keep_parameter=measured.keep_parameter,
                             original_speed=asdict(self.original), applied_speed=asdict(measured), speed_changes=[])
        return self.evidence

    def observe(self, elapsed_s):
        """Read only; return a new nominal frame time only when native settings change."""
        current = _Speed.read(self.scan, self.call)
        if self.observed is not None and current.matches(self.observed):
            return None
        self.observed = current
        self.operator_changed = True
        duration = (current.forward_line_s + current.backward_line_s) * self.lines
        self.evidence["speed_changes"].append(dict(elapsed_s=elapsed_s, readback_frame_s=duration,
                                                   speed=asdict(current)))
        return duration

    def _restoration(self, current, action, *, manual=False):
        return dict(restored=current.matches(self.original), restoration_action=action,
                    manual_speed_preserved=manual, final_speed=asdict(current),
                    end_readback_frame_s=(current.forward_line_s + current.backward_line_s) * self.lines)

    def restore(self):
        if self.call(self.scan.StatusGet):
            raise ValueError("Cannot restore speed while native scanning is active.")
        current = _Speed.read(self.scan, self.call)
        own_setting = current.matches(self.applied) if self.applied is not None else self._matches_request(current)
        if self.operator_changed or (not own_setting and not current.matches(self.original)):
            # The operator owns native changes, including a change back to the
            # initially applied values. Never replace them with the old preset.
            return self._restoration(current, "preserved_manual_override", manual=True)
        if current.matches(self.original):
            return self._restoration(current, "already_original")
        self.original.set(self.scan, self.call)
        current = _Speed.read(self.scan, self.call)
        if not self.original.matches(current):
            raise ValueError("Restored speed readback mismatch. Check native scan speed.")
        return self._restoration(current, "restored_original")
