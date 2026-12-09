"""Temporary native scan speed for a single timed frame."""
from dataclasses import dataclass, replace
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
            if finite_float(value, "扫描速度读回") <= 0:
                raise ValueError("扫描速度、行时间和正反扫速比读回必须为正")
        if speed.keep_parameter not in (0, 1):
            raise ValueError("Nanonis 扫速保持模式读回无效")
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
        # A slow-axis line includes both lateral passes, even when keeping
        # just the forward Z channel. Ratio is backward speed / forward speed.
        ratio = self.original.ratio
        backward = duration_s / lines / (1 + ratio)
        forward = backward * ratio
        self.requested = replace(self.original, forward_m_s=width_m / forward,
                                 backward_m_s=width_m / backward, forward_line_s=forward,
                                 backward_line_s=backward)

    def _matches_request(self, speed):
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
        if not self._matches_request(measured):
            self.requested.set(self.scan, self.call)
            measured = _Speed.read(self.scan, self.call)
        duration = (measured.forward_line_s + measured.backward_line_s) * self.lines
        if not self._matches_request(measured):
            raise ValueError(f"扫描用时或正反扫设置读回不符，目标 {self.duration_s:g} s，"
                             f"读回 {duration:.3f} s，未启动扫描")
        self.applied = measured
        return dict(target_frame_s=self.duration_s, readback_frame_s=duration, lines=self.lines,
                    forward_line_s=measured.forward_line_s, backward_line_s=measured.backward_line_s,
                    speed_ratio=measured.ratio, keep_parameter=measured.keep_parameter)

    def restore(self):
        if self.call(self.scan.StatusGet):
            raise ValueError("原生扫描仍在运行，无法恢复此前扫速")
        current = _Speed.read(self.scan, self.call)
        if current.matches(self.original):
            return
        own_setting = current.matches(self.applied) if self.applied is not None else self._matches_request(current)
        if not own_setting:
            raise ValueError("原生扫速已偏离本帧设置，已保留现场设置，请核对扫速")
        self.original.set(self.scan, self.call)
        if not self.original.matches(_Speed.read(self.scan, self.call)):
            raise ValueError("恢复扫描前的扫速时读回不一致，请核对原生扫速")
