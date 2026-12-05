# -*- coding: utf-8 -*-
"""
Created on Sun May 29 09:02:02 2022

@author: Julian Ceddia

GainsGet distinguishes its legacy and modern layouts using the complete
bounded response and error trailer. Gain/calibration request layouts are
enabled only for releases whose manufacturer TCP manual was verified:
July 2021 R10862 pp. 55–56 and April 2025 R14718 pp. 65–67.
"""

import struct

from nanonis.codec import ResponseReader, is_complete_error_trailer


class UnverifiedCurrentRequestSchema(NotImplementedError):
    """An unsafe schema assumption was rejected before any request was sent."""

    def __init__(self, command, rt_build):
        self.command = command
        self.rt_build = rt_build
        self.verified_profiles = {10862: "legacy", 14718: "indexed"}
        super().__init__(
            f"{command} request schema is not verified for RT R{rt_build}; "
            "no device command was sent. Verified manufacturer TCP manuals: "
            "July 2021 R10862 (legacy), April 2025 R14718 (indexed). "
            "A GainsGet readback does not verify this command's request schema."
        )


class Current:
    """
    Nanonis Current Module
    """
    def __init__(self, NanonisTCP):
        self.NanonisTCP = NanonisTCP

        # The caller supplies a release selected from verified version evidence.
        # Util.VersionGet is not assumed to exist on the installed Nanonis API.
        self.version = getattr(NanonisTCP, "version", 0)

        # Holds parsed filter information (only available for new protocol)
        self.last_filters = None
        self.last_filter_index = None
        self.last_gain_schema = None

    # ---------------------------------------------------------------
    # Simple getters
    # ---------------------------------------------------------------
    def Get(self):
        """Returns the tunnelling current value (float32)."""
        header = self.NanonisTCP.make_header('Current.Get', body_size=0)
        self.NanonisTCP.send_command(header)
        response = self.NanonisTCP.receive_response(4)
        return self.NanonisTCP.hex_to_float32(response[0:4])

    def Get100(self):
        """Returns the current 100 module value (float32)."""
        header = self.NanonisTCP.make_header('Current.100Get', body_size=0)
        self.NanonisTCP.send_command(header)
        response = self.NanonisTCP.receive_response(4)
        return self.NanonisTCP.hex_to_float32(response[0:4])

    def BEEMGet(self):
        """Returns BEEM current (float32)."""
        header = self.NanonisTCP.make_header('Current.BEEMGet', body_size=0)
        self.NanonisTCP.send_command(header)
        response = self.NanonisTCP.receive_response(4)
        return self.NanonisTCP.hex_to_float32(response[0:4])

    # ---------------------------------------------------------------
    # Gain control
    # ---------------------------------------------------------------
    def _gain_calibration_request_schema(self, command):
        """Exact releases checked against the manufacturer's TCP documents.

        Legacy manual: https://raw.githubusercontent.com/New-Horizons-SPM/nanonisTCP/main/TCPProtocol_SPM.pdf
        Modern manual: https://docs.rs/crate/nanonis-rs/0.2.0/source/TCPProtocol_SPM.pdf
        These do not establish an intermediate transition release.
        """
        # A modern GainsGet reply does not establish the request layout of
        # another command. In particular, R13520 must not use the historical
        # undocumented >14000 cutoff to send a gain/calibration request.
        profiles = {10862: "legacy", 14718: "indexed"}
        if self.version not in profiles:
            raise UnverifiedCurrentRequestSchema(command, self.version)
        return profiles[self.version]

    def GainSet(self, gain_index, filter_index=-1):
        """
        Sets the gain (and filter) of the current amplifier.

        Parameters
        ----------
        gain_index : int
            Index out of the list of gains which can be retrieved
            by the function Current.GainsGet
        filter_index : int, optional
            Index out of the list of filters which can be retrieved
            by the function Current.GainsGet. Use -1 for "no change".
        """
        if self._gain_calibration_request_schema("Current.GainSet") == "indexed":
            return self._GainSet_new(gain_index, filter_index)
        else:
            return self._GainSet_old(gain_index)

    def _GainSet_old(self, gain_index):
        """Legacy protocol: only gain index (uint16)."""
        header = self.NanonisTCP.make_header('Current.GainSet', body_size=2)
        header += struct.pack(">H", gain_index).hex()
        self.NanonisTCP.send_command(header)
        self.NanonisTCP.receive_response(0)

    def _GainSet_new(self, gain_index, filter_index=-1):
        """Documented indexed protocol: gain/filter indexes are signed int32."""
        header = self.NanonisTCP.make_header('Current.GainSet', body_size=8)
        header += struct.pack(">ii", gain_index, filter_index).hex()
        self.NanonisTCP.send_command(header)
        self.NanonisTCP.receive_response(0)

    # ---------------------------------------------------------------
    # GainsGet
    # ---------------------------------------------------------------
    def GainsGet(self):
        """
        Returns:
            [list of gain strings, int gain index]
        Also stores filter info when present and the observed response schema:
            self.last_filters
            self.last_filter_index
            self.last_gain_schema
        """
        header = self.NanonisTCP.make_header('Current.GainsGet', body_size=0)
        self.NanonisTCP.send_command(header)
        response = self.NanonisTCP.receive_response()
        if (is_complete_error_trailer(response)
                and struct.unpack(">I", response[:4])[0]):
            self.NanonisTCP.check_error(response, 0)
        reader = ResponseReader(response)
        gains = reader.string_array()
        filters = []
        filter_index = None
        # Validate the complete legacy suffix before selecting its uint16.
        # The repository's historical >14000 gate is not a documented gain
        # layout transition, so a configured build must not decide this read.
        if (reader.remaining >= 10
                and is_complete_error_trailer(response[reader.position + 2:])):
            gain_index = struct.unpack(">H", reader.take(2))[0]
            schema = "legacy_uint16"
        else:
            gain_index = reader.i32()
            filters = reader.string_array()
            filter_index = reader.i32()
            schema = "gain_and_filter_int32"
        # Every reply includes a status/description trailer after these fields.
        # Its bytes must not be mistaken for gain or filter data.
        if not is_complete_error_trailer(response[reader.position:]):
            raise ConnectionError("Invalid Current.GainsGet error trailer or unexpected fields")
        self.NanonisTCP.check_error(response, reader.position)
        self.last_filters = filters
        self.last_filter_index = filter_index
        self.last_gain_schema = schema
        return [gains, gain_index]

    # ---------------------------------------------------------------
    # Calibration
    # ---------------------------------------------------------------
    def CalibrSet(self, calibration, offset, gain_index=-1):
        """
        Calibration setter:
        Old protocol: only calibration + offset
        Indexed protocol: gain index + calibration + offset
        Unsupported release profiles fail before sending any command.
        """
        if self._gain_calibration_request_schema("Current.CalibrSet") == "indexed":
            body_size = 4 + 8 + 8
            header = self.NanonisTCP.make_header('Current.CalibrSet', body_size)
            header += struct.pack(">i", gain_index).hex()
        else:
            body_size = 8 + 8
            header = self.NanonisTCP.make_header('Current.CalibrSet', body_size)

        header += self.NanonisTCP.float64_to_hex(calibration)
        header += self.NanonisTCP.float64_to_hex(offset)

        self.NanonisTCP.send_command(header)
        self.NanonisTCP.receive_response(0)

    def CalibrGet(self, gain_index=-1):
        """
        Calibration getter:
        Old protocol: returns calibration + offset
        Indexed protocol: requires gain index argument first.
        Unsupported release profiles fail before sending any command.
        """
        if self._gain_calibration_request_schema("Current.CalibrGet") == "indexed":
            header = self.NanonisTCP.make_header('Current.CalibrGet', 4)
            header += struct.pack(">i", gain_index).hex()
            self.NanonisTCP.send_command(header)
        else:
            header = self.NanonisTCP.make_header('Current.CalibrGet', 0)
            self.NanonisTCP.send_command(header)

        # Both return 16 bytes: calibration + offset
        response = self.NanonisTCP.receive_response(16)

        calibration = self.NanonisTCP.hex_to_float64(response[0:8])
        offset = self.NanonisTCP.hex_to_float64(response[8:16])

        return [calibration, offset]
