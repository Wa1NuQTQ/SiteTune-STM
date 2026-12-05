"""Detect signed current steps in either direction from a robust local I–V trend."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from itertools import combinations
from statistics import median, stdev

from sitetune_stm.domain.iv_sweep import IVPoint


JUMP_SIGMA_THRESHOLD = 6.0
WEAK_DROP_SIGMA = 3.0
TREND_HISTORY_POINTS = 45
TREND_EVIDENCE_SIGMA = 1.0
TREND_STRONG_SIGMA = 6.0
SHORT_HISTORY_POINTS = 6
EARLY_TREND_HISTORY_POINTS = 20
EARLY_STEP_SIGMA = 3.0
EARLY_LEVEL_SIGMA = 2.0
STARTUP_MIN_PLATFORMS = 4
STARTUP_RANGE_MULTIPLE = 3.0
START_CURRENT_SAMPLES = 3
LOCAL_STEP_HISTORY = 12
LOCAL_STEP_FRACTION = 0.25
JUMP_DETECTION_METHOD = "start-referenced-trend-bidirectional-v10"


class _DirectionalJumpDetector:
    """Signal the first reading below both the local forecast and prior level.

    Treat current as signed. A median-of-slopes trend and MAD noise estimate
    reject the normal I–V slope before testing a downward step. Strong drops
    require the trend residual, adjacent drop and recent platform drop to
    agree. On curved ramps two consecutive low platforms can confirm a drop
    that the long trend underestimates. Weak readings continue the sweep.
    """

    def __init__(self, config, *, baseline_currents=(), start_phase_ambiguous=False):
        self.config = config
        self._voltages = config.voltages
        self._index = None
        self._samples = deque(maxlen=8)
        self._history = deque(maxlen=TREND_HISTORY_POINTS)
        self._previous_current = None
        self._forecast_errors = deque(maxlen=SHORT_HISTORY_POINTS)
        self._platform_forecast = None
        self._trend_mode = None
        self._startup_drop = None
        self._baseline_noise = self._noise(baseline_currents)
        # Pre-Start readings are at the workpoint. Only sweep readbacks at
        # the configured start bias can establish the amplitude reference.
        self._start_currents = []
        self._start_phase_ambiguous = start_phase_ambiguous
        self.evidence = None
        self.weak_evidence = None

    @property
    def start_reference(self):
        source = "start_bias_readback" if self._start_currents else "start_bias_not_observed"
        if self._start_phase_ambiguous:
            source = "indistinguishable_z_preparation"
        return {
            "start_voltage_v": self.config.v_min,
            "start_current_a": median(self._start_currents) if self._start_currents else None,
            "start_sample_count": len(self._start_currents),
            "start_current_source": source,
        }

    def _adjacent_step(self, current):
        if self._history and self._history[-1][0] == self._index - 1:
            return self._history[-1][1], current
        return None

    def _record_drop(self, evidence, drop, *, adjacent_step=None):
        reference = self.start_reference
        start_current = reference["start_current_a"]
        fraction = self.config.jump_min_start_relative
        amplitude_limit = None if start_current is None else fraction * abs(start_current)
        noise_limit = evidence["noise_threshold_a"]
        threshold = max(noise_limit, amplitude_limit or 0.0,
                        evidence.get("local_step_threshold_a", 0.0))
        evidence.update(reference, start_current_change_fraction=fraction,
                        start_amplitude_threshold_a=amplitude_limit,
                        change_amplitude_a=drop, effective_threshold_a=threshold)
        if adjacent_step is not None and start_current is not None:
            before, after = adjacent_step
            # A smooth shoulder may accumulate a large forecast error despite
            # moving only a little between consecutive voltage platforms.
            onset_fraction = fraction / 2
            onset_limit = onset_fraction * max(abs(start_current), abs(before))
            evidence.update(adjacent_platform_drop_a=before - after,
                            adjacent_platform_fraction=onset_fraction,
                            adjacent_platform_threshold_a=onset_limit)
            if before - after < onset_limit:
                self.weak_evidence = evidence
                return
        if drop >= threshold:
            self.evidence = evidence
        else:
            self.weak_evidence = evidence

    @staticmethod
    def _noise(samples):
        if len(samples) >= 5:
            center = median(samples)
            mad = median(abs(value - center) for value in samples)
            if mad > 0:
                return 1.4826 * mad  # Convert MAD to a normal-equivalent scale.
        return stdev(samples) if len(samples) >= 2 else 0.0

    @staticmethod
    def _rounding_bound(value):
        # Signals.ValsGet returns float32. This is numerical precision, not
        # a physical noise floor or a new instrument safety threshold.
        if value == 0:
            return 2.0 ** -149
        return max(2.0 ** -149, math.ldexp(1.0, math.frexp(abs(value))[1] - 24))

    def _prediction_uncertainty(self, current, predicted, level, noise):
        reference_bound = max(self._rounding_bound(predicted), self._rounding_bound(level))
        return max(noise, 8 * (self._rounding_bound(current) + reference_bound))

    def _compare(self, point, predicted, noise, previous, comparison) -> None:
        current = point.mean_current_a
        uncertainty = self._prediction_uncertainty(current, predicted, previous, noise)
        forecast_drop = predicted - current
        level_drop = previous - current
        drop = min(forecast_drop, level_drop)
        # A slowly receding plateau can get far below its old median. Require
        # a short downward step as well, and let ordinary drift update the baseline.
        recent_drop = self._previous_current - current
        onset_limit = WEAK_DROP_SIGMA * uncertainty
        if min(drop, recent_drop) < onset_limit:
            return
        stop_limit = JUMP_SIGMA_THRESHOLD * uncertainty
        evidence = {
            "method": JUMP_DETECTION_METHOD,
            "comparison": comparison, "direction": "signed_current_down",
            "voltage_v": point.voltage_v, "current_a": current,
            "predicted_current_a": predicted, "uncertainty_a": uncertainty,
            "previous_level_a": previous, "predicted_drop_a": forecast_drop,
            "level_drop_a": level_drop, "last_reading_drop_a": recent_drop,
            "onset_threshold_a": onset_limit, "noise_threshold_a": stop_limit,
            "score": drop / uncertainty, "sigma_threshold": JUMP_SIGMA_THRESHOLD,
            "sample_timestamp_utc": point.created_at.isoformat(),
        }
        step = self._adjacent_step(current) if comparison == "voltage_trend" else None
        self._record_drop(evidence, drop, adjacent_step=step)

    def _trend_compare(self, point) -> None:
        predicted, noise, level = self._platform_forecast
        early = self._trend_mode == "early_voltage_trend"
        current = point.mean_current_a
        uncertainty = self._prediction_uncertainty(current, predicted, level, noise)
        trend_drop = predicted - current
        adjacent_drop = self._previous_current - current
        platform_drop = level - current
        step_limit = (EARLY_STEP_SIGMA if early else TREND_EVIDENCE_SIGMA) * uncertainty
        level_limit = (EARLY_LEVEL_SIGMA if early else TREND_EVIDENCE_SIGMA) * uncertainty
        if (trend_drop < WEAK_DROP_SIGMA * uncertainty
                or adjacent_drop < step_limit or platform_drop < level_limit):
            return
        evidence = {
            "method": JUMP_DETECTION_METHOD,
            "comparison": self._trend_mode,
            "direction": "signed_current_down",
            "voltage_v": point.voltage_v,
            "current_a": current,
            "predicted_current_a": predicted,
            "uncertainty_a": uncertainty,
            "predicted_drop_a": trend_drop,
            "last_reading_drop_a": adjacent_drop,
            "platform_drop_a": platform_drop,
            "onset_threshold_a": step_limit,
            "platform_threshold_a": level_limit,
            "noise_threshold_a": TREND_STRONG_SIGMA * uncertainty,
            "score": trend_drop / uncertainty,
            "sigma_threshold": TREND_STRONG_SIGMA,
            "trend_history_points": EARLY_TREND_HISTORY_POINTS if early else TREND_HISTORY_POINTS,
            "sample_timestamp_utc": point.created_at.isoformat(),
        }
        self._record_drop(evidence, trend_drop, adjacent_step=self._adjacent_step(current))

    def _check_confirmed_step(self, point):
        # A curved ramp can obscure a step in the long-window residuals.
        # Look for two consecutive low levels against the preceding short ramp.
        if self._samples or not self._start_currents or len(self._history) < LOCAL_STEP_HISTORY + 1:
            return
        history = list(self._history)[-(LOCAL_STEP_HISTORY + 1):]
        if self._index - history[0][0] != len(history):
            return
        levels = [row[1] for row in history[:-1]]
        onset = history[-1][1]
        if onset >= levels[-1]:
            return
        current = point.mean_current_a
        previous_level = median(levels[-3:])
        differences = [b - a for a, b in zip(levels, levels[1:])]
        slope = median(differences)
        noise = 1.4826 * median(abs(d - slope) for d in differences) / math.sqrt(2)
        # The three-point reference is centered two steps before onset.
        predicted = previous_level + 2.5 * slope
        low_level = (onset + current) / 2
        uncertainty = self._prediction_uncertainty(
            low_level, predicted, previous_level,
            max(noise, self._baseline_noise, self._recent_platform_noise()),
        )
        noise_limit = JUMP_SIGMA_THRESHOLD * uncertainty
        local_limit = max(noise_limit, LOCAL_STEP_FRACTION * abs(previous_level))
        level_drop = previous_level - low_level
        trend_drop = predicted - low_level
        drop = min(level_drop, trend_drop)
        if drop < local_limit or previous_level - max(onset, current) < 0.5 * local_limit:
            return
        self._record_drop({
            "method": JUMP_DETECTION_METHOD, "comparison": "confirmed_local_step",
            "direction": "signed_current_down", "voltage_v": point.voltage_v,
            "current_a": current, "onset_current_a": onset,
            "onset_voltage_v": self._voltages[history[-1][0]],
            "previous_level_a": previous_level, "predicted_current_a": predicted,
            "confirmed_level_a": low_level, "predicted_drop_a": trend_drop,
            "level_drop_a": level_drop, "noise_threshold_a": noise_limit,
            "uncertainty_a": uncertainty, "local_step_threshold_a": local_limit,
            "score": drop / uncertainty, "sigma_threshold": JUMP_SIGMA_THRESHOLD,
            "sample_timestamp_utc": point.created_at.isoformat(),
        }, drop, adjacent_step=(levels[-1], onset))

    def _check_startup_drop(self, point):
        current = point.mean_current_a
        pending = self._startup_drop
        self._startup_drop = None
        # A second low reading checks short histories against transient dips.
        # Confirmation may be on the same or the next observed voltage step.
        if pending is not None:
            index, low, spread, onset = pending
            if self._index - index <= 1 and low - current >= STARTUP_RANGE_MULTIPLE * spread:
                self._record_drop({
                    "method": JUMP_DETECTION_METHOD, "direction": "signed_current_down",
                    "comparison": "confirmed_startup_drop", "score": (low - current) / spread,
                    "voltage_v": point.voltage_v, "current_a": current, "previous_level_a": low,
                    "startup_range_a": spread, "noise_threshold_a": STARTUP_RANGE_MULTIPLE * spread,
                    "onset_voltage_v": onset.voltage_v, "onset_current_a": onset.mean_current_a,
                    "onset_timestamp_utc": onset.created_at.isoformat(),
                    "sample_timestamp_utc": point.created_at.isoformat(),
                }, low - current)
                return self.evidence is not None
        if (self._samples or self._platform_forecast is not None
                or not STARTUP_MIN_PLATFORMS <= len(self._history) < EARLY_TREND_HISTORY_POINTS
                or self._index - self._history[0][0] != len(self._history)):
            return False
        levels = [row[1] for row in list(self._history)[-10:]]
        low, high = min(levels), max(levels)
        spread = max(high - low, self._baseline_noise, self._recent_platform_noise(),
                     8 * (self._rounding_bound(high) + self._rounding_bound(current)))
        if (low - current >= STARTUP_RANGE_MULTIPLE * spread
                and self._previous_current - current >= spread):
            self._startup_drop = self._index, low, spread, point
        return False

    def _begin_plateau(self, index):
        if self._samples:
            level = median(self._samples)
            if self._platform_forecast is not None and self._trend_mode is None:
                predicted, _, _ = self._platform_forecast
                self._forecast_errors.append(abs(level - predicted))
            self._history.append((self._index, level, self._noise(self._samples), len(self._samples)))
        self._index = index
        self._samples.clear()
        self._platform_forecast = None
        self._trend_mode = None
        if len(self._history) < 3:
            return
        history = list(self._history)
        recent = history[-SHORT_HISTORY_POINTS:]
        previous_index, previous, _, _ = recent[-1]
        gap = index - previous_index
        if gap > previous_index - recent[0][0]:
            # A distant readback cannot be interpreted as a local step.
            self._history.clear()
            self._forecast_errors.clear()
            self._startup_drop = None
            return
        if len(history) == TREND_HISTORY_POINTS:
            self._trend_mode = "robust_voltage_trend"
            window = history
        elif sum(row[3] >= 2 for row in recent) >= 3:
            window = recent
        elif (len(history) >= EARLY_TREND_HISTORY_POINTS
              and index - history[-EARLY_TREND_HISTORY_POINTS][0] == EARLY_TREND_HISTORY_POINTS):
            self._trend_mode = "early_voltage_trend"
            window = history[-EARLY_TREND_HISTORY_POINTS:]
        else:
            return
        if self._trend_mode is None:
            pairs = combinations(window, 2)
        else:
            # Pair the halves to use widely separated points without
            # enumerating all slopes. Each platform votes at most once.
            half = len(window) // 2
            pairs = zip(window[:half], window[-half:], strict=True)
        slopes = [(right[1] - left[1]) / (right[0] - left[0]) for left, right in pairs]
        slope = median(slopes)
        # A single high measurement at the preceding bias must not move the
        # entire forecast up and turn a return to trend into a drop.
        predicted = median(row[1] + slope * (index - row[0]) for row in window)
        if self._trend_mode is not None:
            residuals = [row[1] - (predicted + slope * (row[0] - index)) for row in window]
            noise = max(self._baseline_noise, self._noise(residuals), self._recent_platform_noise())
            levels = [row[1] for row in recent[-5:]]
            if self._trend_mode == "early_voltage_trend":
                differences = [right[1] - left[1] for left, right in zip(window, window[1:])]
                noise = max(noise, self._noise(differences))
                reference = min(levels)
            else:
                reference = median(levels)
            self._platform_forecast = predicted, noise, reference
            return
        noise = max(self._baseline_noise, *(row[2] for row in recent))
        ratio = gap / (previous_index - recent[-2][0])
        uncertainty = max(
            math.hypot(noise * math.sqrt(1 + (1 + ratio) ** 2 + ratio ** 2),
                       self._noise(slopes) * gap),
            median(self._forecast_errors) if self._forecast_errors else 0.0,
        )
        self._platform_forecast = predicted, uncertainty, previous

    def _recent_platform_noise(self):
        scales = [row[2] for row in list(self._history)[-SHORT_HISTORY_POINTS:] if row[3] >= 2]
        return median(scales) if scales else 0.0

    def observe(self, point: IVPoint):
        if self.evidence is not None:
            return None
        index = round((point.voltage_v - self.config.v_min) / self.config.step)
        if not 0 <= index < len(self._voltages):
            return None
        if not math.isclose(point.voltage_v, self._voltages[index], rel_tol=1e-6, abs_tol=1e-6):
            return None
        if self._index is not None and index < self._index:
            return None
        if index != self._index:
            self._begin_plateau(index)
        if index == 0 and not self._start_phase_ambiguous and len(self._start_currents) < START_CURRENT_SAMPLES:
            self._start_currents.append(point.mean_current_a)

        if self._check_startup_drop(point):
            return point.voltage_v, self.evidence["score"]
        if len(self._samples) >= 3:
            # A few unusually close readings at one bias can underestimate
            # the in-sweep noise by orders of magnitude. Include earlier
            # platforms and the recent point-to-point motion at this bias.
            samples = list(self._samples)
            differences = [right - left for left, right in zip(samples, samples[1:])]
            noise = max(self._baseline_noise, self._recent_platform_noise(),
                        self._noise(self._samples), self._noise(differences))
            level = median(self._samples)
            uncertainty = noise * math.sqrt(1 + 1 / len(self._samples))
            predicted = level
            if (len(self._samples) < self._samples.maxlen and self._platform_forecast is not None
                    and self._platform_forecast[0] < level):
                # A new platform may overshoot before settling to its expected
                # level. Use the trend to check early readings until the
                # same-bias window has enough history to stand on its own.
                predicted, forecast_uncertainty, _ = self._platform_forecast
                uncertainty = max(uncertainty, forecast_uncertainty)
            self._compare(point, predicted, uncertainty, level, "same_bias")
        elif self._trend_mode is not None:
            self._trend_compare(point)
        elif self._platform_forecast is not None:
            self._compare(point, *self._platform_forecast, "voltage_trend")
        if self.evidence is None:
            self._check_confirmed_step(point)
        self._previous_current = point.mean_current_a
        if self.evidence is not None:
            return point.voltage_v, self.evidence["score"]
        self._samples.append(point.mean_current_a)
        return None


class LiveJumpDetector:
    """Stop on the first supported upward or downward current step.

    Both directions use the same noise, trend and configurable |I₀| amplitude
    checks. Mirroring the signed current lets the two directions share those
    checks without treating a smooth I–V slope as a step. Public evidence always
    contains the actual measured signs, including for negative-current sweeps.
    """

    def __init__(self, config, *, baseline_currents=(), start_phase_ambiguous=False):
        self.config = config
        baseline = tuple(baseline_currents)
        self._down = _DirectionalJumpDetector(
            config, baseline_currents=baseline, start_phase_ambiguous=start_phase_ambiguous)
        self._up = _DirectionalJumpDetector(
            config, baseline_currents=tuple(-value for value in baseline),
            start_phase_ambiguous=start_phase_ambiguous)
        self.evidence = None
        self.weak_evidence = None

    @property
    def start_reference(self):
        return self._down.start_reference

    @staticmethod
    def _upward_evidence(evidence):
        if evidence is None:
            return None
        # The upward detector sees mirrored currents. Persist measured signs,
        # while retaining positive magnitudes for its rise and noise evidence.
        result = dict(evidence)
        for key in ("start_current_a", "current_a", "predicted_current_a",
                    "previous_level_a", "onset_current_a", "confirmed_level_a"):
            if result.get(key) is not None:
                result[key] = -result[key]
        for key in tuple(result):
            if key.endswith("_drop_a"):
                result[key.replace("_drop_a", "_rise_a")] = result.pop(key)
        result["direction"] = "signed_current_up"
        result["comparison"] = result["comparison"].replace("drop", "rise")
        return result

    def observe(self, point: IVPoint):
        if self.evidence is not None:
            return None
        candidate = self._down.observe(point)
        if candidate is not None:
            self.evidence = self._down.evidence
            return candidate
        mirrored = replace(
            point, samples_a=tuple(-value for value in point.samples_a),
            confirmation_samples_a=tuple(-value for value in point.confirmation_samples_a))
        candidate = self._up.observe(mirrored)
        if candidate is not None:
            self.evidence = self._upward_evidence(self._up.evidence)
            return candidate
        weak = (self._down.weak_evidence, self._upward_evidence(self._up.weak_evidence))
        self.weak_evidence = max(
            (item for item in weak if item is not None),
            key=lambda item: item["score"], default=None)
        return None
