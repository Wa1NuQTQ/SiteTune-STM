"""Independent read/control streams for a blocking native spectroscopy Start."""

from __future__ import annotations

from threading import Lock
from time import monotonic_ns

from sitetune_stm.domain.iv_sweep import IVPoint
from sitetune_stm.domain.values import finite_float


BIAS_CHANNEL_NAMES = ("biasv", "biascalcv", "bias")
CURRENT_CHANNEL_NAMES = frozenset(("currenta", "current", "tunnelcurrenta", "tunnelingcurrenta"))


def normalize_channel_name(name: str) -> str:
    return "".join(character.lower() for character in name if character.isalnum())


class NativeIVMonitor:
    def __init__(self, reader, control, diagnostic=None):
        self.reader = reader
        self.control = control
        self.diagnostic = diagnostic
        self.indexes = None
        self._control_lock = Lock()
        self.stop_sent = False
        self.baseline_currents = ()

    def validate(self):
        names = [normalize_channel_name(name) for name in self.reader.signal_names()]
        bias_alias = next((alias for alias in BIAS_CHANNEL_NAMES if alias in names), None)
        currents = [index for index, name in enumerate(names) if name in CURRENT_CHANNEL_NAMES]
        if bias_alias is None or names.count(bias_alias) != 1 or len(currents) != 1:
            raise ValueError("Live monitoring requires unique Bias (V) and Current (A) signals")
        self.indexes = names.index(bias_alias), currents[0]
        # Independent publications at the current workpoint estimate noise
        # before Start, without changing bias, feedback or acquisition timing.
        self.baseline_currents = tuple(self.read_point().mean_current_a for _ in range(8))
        if self.diagnostic is not None:
            self.diagnostic.record("native_live_read", "current_noise_baseline",
                                   currents_a=self.baseline_currents)

    def status(self):
        return self.reader.get_module("BiasSpectr").StatusGet()

    def read_point(self):
        # False returns the next TCP publication. True deliberately discards
        # it and waits for the following publication, adding one full period.
        voltage, current = self.reader.signals.ValsGet(self.indexes, False)
        return IVPoint(finite_float(voltage, "Live bias"),
                       (finite_float(current, "Live current"),))

    def stop(self, reason):
        """Send at most one native Stop on its reserved independent stream."""
        with self._control_lock:
            if self.stop_sent:
                return True
            module = self.control.get_module("BiasSpectr")
            # A failed reply is ambiguous; never send the command again.
            self.stop_sent = True
            requested = monotonic_ns()
            error = None
            try:
                # No status query or file write may delay this urgent command.
                module.Stop()
            except Exception as failure:
                error = str(failure)
                raise
            finally:
                if self.diagnostic is not None:
                    self.diagnostic.record(
                        "native_stop_control", "BiasSpectr.Stop", reason=reason,
                        requested_monotonic_ns=requested, reply_monotonic_ns=monotonic_ns(),
                        error=error,
                    )
            return True

    def close(self):
        self.reader.close()
        self.control.close()
