"""Nanonis native Bias Spectroscopy TCP commands.

The manufacturer TCP manual (April 2025, R14718, pp. 43–57) documents the
current schemas. R14429 added a channel-name count to ChsGet; earlier layouts
are retained for explicitly configured older RT releases. The configured
release selects a schema; it does not verify the device version.
"""

import struct

import numpy as np

from .codec import ResponseReader, encode_string, is_complete_error_trailer


class _Reader(ResponseReader):
    def u16(self):
        return struct.unpack(">H", self.take(2))[0]

    def f32(self):
        return struct.unpack(">f", self.take(4))[0]

    def array(self, count, dtype):
        self.validate_count(count)
        return np.frombuffer(self.take(count * 4), dtype=dtype).copy()


class BiasSpectr:
    """Native Bias Spectroscopy; Start performs a real device measurement."""

    def __init__(self, NanonisTCP):
        self.NanonisTCP = NanonisTCP
        self.version = NanonisTCP.version

    def _send(self, command, body=b""):
        header = self.NanonisTCP.make_header(command, body_size=len(body))
        self.NanonisTCP.send_command(header + body.hex())

    def _read(self, command, body=b"", on_sent=None):
        self._send(command, body)
        if on_sent is not None:
            on_sent()
        response = self.NanonisTCP.receive_response()
        # Unsupported commands may return just a nonzero error trailer.
        if is_complete_error_trailer(response) and struct.unpack(">I", response[:4])[0]:
            self.NanonisTCP.check_error(response, 0)
        return _Reader(response)

    def _finish(self, reader):
        if not is_complete_error_trailer(reader.payload[reader.position:]):
            raise ConnectionError("Invalid BiasSpectr error trailer or unexpected response fields")
        self.NanonisTCP.check_error(reader.payload, reader.position)

    def _write(self, command, body=b""):
        self._send(command, body)
        self.NanonisTCP.receive_response(0)

    def _fields(self, command, fields):
        reader = self._read(command)
        values = {name: getattr(reader, kind)() for name, kind in fields}
        self._finish(reader)
        return values

    def _scalar(self, command, kind):
        return self._fields(command, (("value", kind),))["value"]

    def Open(self):
        """Open the module window (a device write)."""
        self._write("BiasSpectr.Open")

    def Start(self, get_data, save_base_name="", *, on_sent=None):
        """Start native spectroscopy and optionally return acquired channels.

        Select recording channels in Nanonis before starting. Rows match the
        names returned by the device; this wrapper does not synthesize a bias
        axis. Parameters follow the fixed-then-variable name lists in PropsGet.
        An empty base name leaves the native file-name setting unchanged.
        """
        if get_data not in (False, True):
            raise ValueError("get_data must be 0 or 1")
        body = struct.pack(">I", int(get_data)) + encode_string(save_base_name)
        if not get_data:
            self._write("BiasSpectr.Start", body)
            return None
        reader = self._read("BiasSpectr.Start", body, on_sent=on_sent)
        names = reader.string_array()
        rows, columns = reader.i32(), reader.i32()
        if rows < 0 or columns < 0 or rows != len(names):
            raise ConnectionError("BiasSpectr data dimensions do not match channel names")
        if len(set(names)) != len(names):
            raise ConnectionError("BiasSpectr returned duplicate channel names")
        # Check counts before allocation, reserving the parameter count and
        # error trailer so they cannot be mistaken for measurement samples.
        count = rows * columns
        if count > max(0, reader.remaining - 12) // 4:
            raise ConnectionError("Truncated BiasSpectr data array")
        data = reader.array(count, ">f4").reshape(rows, columns)
        parameter_count = reader.i32()
        if parameter_count < 0 or parameter_count > max(0, reader.remaining - 8) // 4:
            raise ConnectionError("Invalid BiasSpectr parameter count")
        parameters = reader.array(parameter_count, ">f4").tolist()
        self._finish(reader)
        return {
            "data_dict": {name: data[index].copy() for index, name in enumerate(names)},
            "parameters": parameters,
        }

    def Stop(self):
        """Stop the native measurement (a device write)."""
        self._write("BiasSpectr.Stop")

    def StatusGet(self):
        """Return 0 when idle, 1 when running."""
        return self._scalar("BiasSpectr.StatusGet", "u32")

    def ChsSet(self, channel_indexes, mode="set"):
        """Set/add/remove recording channels; RT indices from R11798 onward."""
        if mode not in ("set", "add", "remove"):
            raise ValueError("mode must be 'set', 'add', or 'remove'")
        indexes = list(channel_indexes)
        if mode != "set":
            existing = self.ChsGet()
            if isinstance(existing, tuple):
                existing = existing[0]
            if mode == "add":
                indexes += [index for index in existing if index not in indexes]
            else:
                indexes = [index for index in existing if index not in indexes]
        body = struct.pack(">i", len(indexes))
        body += b"".join(struct.pack(">i", index) for index in indexes)
        self._write("BiasSpectr.ChsSet", body)

    def ChsGet(self):
        return self.ChsGet_v0() if self.version < 11798 else self.ChsGet_v1()

    def _channel_indexes(self, reader):
        return reader.array(reader.i32(), ">i4").tolist()

    def ChsGet_v0(self):
        """Legacy slot indices (0–23)."""
        reader = self._read("BiasSpectr.ChsGet")
        indexes = self._channel_indexes(reader)
        self._finish(reader)
        return indexes

    def ChsGet_v1(self):
        """RT indices (0–127) and native acquired-channel names.

        R14429 introduced a separate name count. Acquired names can include
        individual/average sweeps and need not equal the index count.
        """
        reader = self._read("BiasSpectr.ChsGet")
        indexes = self._channel_indexes(reader)
        if self.version >= 14429:
            names = reader.string_array()
        else:
            size = reader.i32()
            start = reader.position
            names = reader.texts(len(indexes))
            if reader.position - start != size:
                raise ConnectionError("BiasSpectr channel-name array size mismatch")
        self._finish(reader)
        return indexes, names

    def PropsSet(self, save_all=0, num_sweeps=0, back_sweep=0, num_points=0,
                 z_offset=0, autosave=0, save_dialog=0):
        """Configure native properties (a device write).

        Boolean setter flags use 0=no change, 1=on, 2=off, including
        back_sweep. z_offset is a displacement in m; 0 sets it to 0.
        """
        self._write("BiasSpectr.PropsSet", struct.pack(
            ">HiHifHH", save_all, num_sweeps, back_sweep, num_points,
            z_offset, autosave, save_dialog,
        ))

    def PropsGet(self):
        return self.PropsGet_v0() if self.version < 11798 else self.PropsGet_v1()

    def _properties(self, legacy):
        reader = self._read("BiasSpectr.PropsGet")
        values = {
            "save_all": reader.u16(),
            "num_sweeps": reader.i32(),
            "back_sweep": reader.u16(),
            "num_points": reader.i32(),
        }
        if legacy:
            values["channels"] = reader.string_array()
        values["parameters"] = reader.string_array()
        values["fixed_parameters"] = reader.string_array()
        if not legacy:
            values["autosave"] = reader.u16()
            values["save_dialog"] = reader.u16()
        self._finish(reader)
        return values

    def PropsGet_v0(self):
        return self._properties(legacy=True)

    def PropsGet_v1(self):
        return self._properties(legacy=False)

    def AdvPropsSet(self, reset_bias=0, z_controller_hold=0, record_final_z=0, lockin_run=0):
        """Set advanced flags: 0=no change, 1=on, 2=off (a device write)."""
        self._write("BiasSpectr.AdvPropsSet", struct.pack(
            ">4H", reset_bias, z_controller_hold, record_final_z, lockin_run,
        ))

    def AdvPropsGet(self):
        return self._fields("BiasSpectr.AdvPropsGet", tuple((name, "u16") for name in (
            "reset_bias", "z_controller_hold", "record_final_z", "lockin_run",
        )))

    def LimitsSet(self, start_value, end_value):
        """Set sweep limits in V (a device write)."""
        self._write("BiasSpectr.LimitsSet", struct.pack(">ff", start_value, end_value))

    def LimitsGet(self):
        return self._fields("BiasSpectr.LimitsGet", (
            ("start_value", "f32"), ("end_value", "f32"),
        ))

    _TIMING_NAMES = (
        "z_averaging_time", "z_offset", "initial_settling_time", "maximum_slew_rate",
        "settling_time", "integration_time", "end_settling_time", "z_control_time",
    )

    def TimingSet(self, z_averaging_time, z_offset, initial_settling_time,
                  maximum_slew_rate, settling_time, integration_time,
                  end_settling_time, z_control_time):
        """Set timing in s, offset in m, slew rate in V/s (a device write)."""
        self._write("BiasSpectr.TimingSet", struct.pack(
            ">8f", z_averaging_time, z_offset, initial_settling_time,
            maximum_slew_rate, settling_time, integration_time,
            end_settling_time, z_control_time,
        ))

    def TimingGet(self):
        return self._fields("BiasSpectr.TimingGet", tuple((name, "f32") for name in self._TIMING_NAMES))

    def AltZCtrlSet(self, alternate_setpoint_onoff, setpoint, settling_time):
        """Set alternate feedback setpoint in A and wait in s (a device write)."""
        self._write("BiasSpectr.AltZCtrlSet", struct.pack(
            ">Hff", alternate_setpoint_onoff, setpoint, settling_time,
        ))

    def AltZCtrlGet(self):
        return self._fields("BiasSpectr.AltZCtrlGet", (
            ("alternate_setpoint_onoff", "u16"), ("setpoint", "f32"), ("settling_time", "f32"),
        ))

    def MLSLockinPerSegSet(self, lockin_per_segment):
        self._write("BiasSpectr.MLSLockinPerSegSet", struct.pack(">I", lockin_per_segment))

    def MLSLockinPerSegGet(self):
        return self._scalar("BiasSpectr.MLSLockinPerSegGet", "u32")

    def MLSModeSet(self, sweep_mode):
        """Select Linear or MLS (a device write)."""
        modes = {"linear": "Linear", "mls": "MLS"}
        try:
            mode = modes[sweep_mode.lower()]
        except (AttributeError, KeyError) as error:
            raise ValueError("sweep_mode must be Linear or MLS") from error
        self._write("BiasSpectr.MLSModeSet", encode_string(mode))

    def MLSModeGet(self):
        return self._scalar("BiasSpectr.MLSModeGet", "text")

    _SEGMENT_NAMES = (
        "bias_start", "bias_end", "initial_settling_time", "settling_time",
        "integration_time", "steps", "lockin_run",
    )

    def MLSValsSet(self, bias_start, bias_end, initial_settling_time,
                   settling_time, integration_time, steps, lockin_run):
        """Configure up to 16 native segments (a device write)."""
        arrays = [list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
                  for value in (bias_start, bias_end, initial_settling_time,
                                settling_time, integration_time, steps, lockin_run)]
        count = len(arrays[0])
        if not 1 <= count <= 16 or any(len(values) != count for values in arrays):
            raise ValueError("MLS arrays must have the same length between 1 and 16")
        body = struct.pack(">i", count)
        for values, kind in zip(arrays, ("f", "f", "f", "f", "f", "i", "I")):
            body += struct.pack(">" + kind * count, *values)
        self._write("BiasSpectr.MLSValsSet", body)

    def MLSValsGet(self):
        reader = self._read("BiasSpectr.MLSValsGet")
        count = reader.i32()
        if count < 0 or count > 16 or count * 28 > max(0, reader.remaining - 8):
            raise ConnectionError("Invalid or truncated BiasSpectr MLS segments")
        values = {name: reader.array(count, kind).tolist()
                  for name, kind in zip(self._SEGMENT_NAMES, (
                      ">f4", ">f4", ">f4", ">f4", ">f4", ">i4", ">u4",
                  ))}
        self._finish(reader)
        return values

    # Read-only access to the remaining Advanced settings. Older releases
    # may reject these getters; preserve the original device command error.
    def DigSyncGet(self):
        """Return 0=off, 1=TTL sync, 2=pulse sequence."""
        return self._scalar("BiasSpectr.DigSyncGet", "u16")

    def TTLSyncGet(self):
        return self._fields("BiasSpectr.TTLSyncGet", (
            ("ttl_line", "u16"), ("ttl_polarity", "u16"),
            ("time_to_on", "f32"), ("on_duration", "f32"),
        ))

    def PulseSeqSyncGet(self):
        return self._fields("BiasSpectr.PulseSeqSyncGet", (
            ("pulse_sequence", "u16"), ("periods", "u32"),
        ))

    def ZOffRevertGet(self):
        return self._scalar("BiasSpectr.ZOffRevertGet", "u16")

    def SafeCond1Get(self):
        return self._fields("BiasSpectr.SafeCond1Get", (
            ("condition", "u16"), ("threshold", "f32"),
            ("signal_index", "i32"), ("comparison", "u16"),
        ))

    def SafeCond2Get(self):
        return self._fields("BiasSpectr.SafeCond2Get", (
            ("condition", "i32"), ("threshold", "f32"),
            ("signal_index", "i32"), ("comparison", "u16"),
        ))
