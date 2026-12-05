"""Protocol client and lazy Nanonis module access.

Experiment orchestration and persistence belong to sitetune_stm.services and sitetune_stm.data.
"""

import importlib
from contextlib import contextmanager

from nanonis import nanonisTCP
from nanonis.Bias import Bias
from nanonis.Current import Current
from nanonis.Scan import Scan
from nanonis.Signals import Signals
from nanonis.ZController import ZController


MODULE_CLASS_NAMES = {
    "Bias": ("nanonis.Bias", "Bias"),
    "BiasSpectr": ("nanonis.BiasSpectr", "BiasSpectr"),
    "Current": ("nanonis.Current", "Current"),
    "FolMe": ("nanonis.FolMe", "FolMe"),
    "Scan": ("nanonis.Scan", "Scan"),
    "Signals": ("nanonis.Signals", "Signals"),
    "TipShaper": ("nanonis.TipShaper", "TipShaper"),
    "ZController": ("nanonis.ZController", "ZController"),
}


class NanonisExperimentClient:
    def __init__(
        self,
        ip="127.0.0.1",
        port=6501,
        version=13520,
        max_buf_size=1024 * 1024,
        connect_timeout=5.0,
        response_timeout=10.0,
    ):
        self.ip = ip
        self.port = port
        self.version = version
        self.max_buf_size = max_buf_size
        self.connect_timeout = connect_timeout
        self.response_timeout = response_timeout

        self.ntcp = None
        self.bias = None
        self.current = None
        self.scan = None
        self.signals = None
        self.zctrl = None
        self._module_instances = {}

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def connect(self):
        if self.ntcp is not None and self.ntcp.s is not None:
            return self
        self.close()
        self.ntcp = nanonisTCP(
            self.ip,
            self.port,
            version=self.version,
            max_buf_size=self.max_buf_size,
            connect_timeout=self.connect_timeout,
            response_timeout=self.response_timeout,
        )
        self.bias = Bias(self.ntcp)
        self.current = Current(self.ntcp)
        self.scan = Scan(self.ntcp)
        self.signals = Signals(self.ntcp)
        self.zctrl = ZController(self.ntcp)
        self._module_instances = {
            "Bias": self.bias,
            "Current": self.current,
            "Scan": self.scan,
            "Signals": self.signals,
            "ZController": self.zctrl,
        }
        return self

    def connection_summary(self):
        return {
            "ip": self.ip,
            "port": self.port,
            "version": self.version,
            "version_source": "configured_protocol_selection",
            "max_buf_size": self.max_buf_size,
            "connect_timeout": self.connect_timeout,
            "response_timeout": self.response_timeout,
            "signal_lookup_mode": "signal_names" if self.version >= 11798 else "input_slots",
            "available_modules": list(self.available_modules()),
        }

    def close(self):
        if self.ntcp is not None:
            self.ntcp.close_connection()
        self.ntcp = None
        self.bias = None
        self.current = None
        self.scan = None
        self.signals = None
        self.zctrl = None
        self._module_instances = {}

    def read_status(self):
        return {
            "bias_v": self.bias.Get(),
            "current_a": self.current.Get(),
            "z_status": self.zctrl.StatusGet(),
            "z_feedback": self.zctrl.OnOffGet(),
            "z_setpoint_a": self.zctrl.SetpntGet(),
            "scan_frame": self.scan.FrameGet(),
            "scan_buffer": self.scan.BufferGet(),
        }

    def signal_names(self):
        return self.signals.NamesGet()

    def input_slots(self):
        names, signal_indexes = self.signals.InSlotsGet()
        if len(names) != len(signal_indexes):
            raise ConnectionError("Signals slot names and index counts do not match")
        return [
            {"slot": slot, "signal_index": signal_index, "name": name}
            for slot, (name, signal_index) in enumerate(zip(names, signal_indexes, strict=True))
        ]

    def _normalize_signal_name(self, signal_name):
        return "".join(ch.lower() for ch in str(signal_name) if ch.isalnum())

    def _signal_aliases(self, signal_name):
        normalized = self._normalize_signal_name(signal_name)
        aliases = {normalized}
        alias_map = {
            "z": {"z", "zm", "zmeter", "zposition", "zpos"},
            "current": {"current", "curr", "currenta", "tunnelcurrent", "tunnelcurrenta",
                        "tunnelingcurrent", "tunnelingcurrenta"},
        }
        for group in alias_map.values():
            if normalized in group:
                aliases.update(group)
        return aliases

    def _match_signal_index_from_slots(self, signal_name, slots):
        aliases = self._signal_aliases(signal_name)
        matches = [slot["slot"] for slot in slots
                   if self._normalize_signal_name(slot.get("name", "")) in aliases]
        if len(matches) > 1:
            raise ValueError(f"Signal is ambiguous in input slots: {signal_name}")
        return matches[0] if matches else None

    def _match_signal_index_from_names(self, signal_name, signal_names):
        aliases = self._signal_aliases(signal_name)
        matches = [index for index, name in enumerate(signal_names)
                   if self._normalize_signal_name(name) in aliases]
        if len(matches) > 1:
            raise ValueError(f"Signal is ambiguous in RT names: {signal_name}")
        return matches[0] if matches else None

    def scan_channel_indexes_for_signal_names(self, signal_names):
        if self.version < 11798:
            slots = self.input_slots()
            channel_indexes = []
            for signal_name in signal_names:
                match = self._match_signal_index_from_slots(signal_name, slots)
                if match is None:
                    raise ValueError(f"Signal is not assigned to an input slot: {signal_name}")
                channel_indexes.append(match)
            return tuple(channel_indexes)

        available_names = self.signal_names()
        channel_indexes = []
        for signal_name in signal_names:
            match = self._match_signal_index_from_names(signal_name, available_names)
            if match is None:
                raise ValueError(f"Signal is not available: {signal_name}")
            channel_indexes.append(match)
        return tuple(channel_indexes)

    def available_modules(self):
        return tuple(MODULE_CLASS_NAMES.keys())

    def get_module(self, module_name):
        if module_name not in MODULE_CLASS_NAMES:
            raise KeyError(f"Unknown module: {module_name}")

        if module_name not in self._module_instances:
            module_path, class_name = MODULE_CLASS_NAMES[module_name]
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            self._module_instances[module_name] = cls(self.ntcp)

        return self._module_instances[module_name]

    @contextmanager
    def temporary_response_timeout(self, timeout_s):
        transport = self.ntcp
        if transport is None:
            yield
            return
        previous_timeout = transport.get_response_timeout()
        transport.set_response_timeout(timeout_s)
        try:
            yield
        finally:
            transport.set_response_timeout(previous_timeout)
