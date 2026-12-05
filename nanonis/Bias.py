# -*- coding: utf-8 -*-
"""
Created on Sat Apr 16 15:39:58 2022

@author: jced0001
"""

import math
import struct

from .codec import ResponseReader, is_complete_error_trailer

class Bias:
    """
    Nanonis Bias Module
    """
    def __init__(self, nanonisTCP):
        self.nanonisTCP = nanonisTCP

    def Set(self, bias):
        """
        Set the tip voltage bias

        Parameters
        bias (float32): bias (V)
        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Bias.Set', body_size=4)

        ## Arguments
        hex_rep += self.nanonisTCP.float32_to_hex(bias)                         # bias (float 32)

        self.nanonisTCP.send_command(hex_rep)

        self.nanonisTCP.receive_response(0)

    def Get(self):
        """
        Returns the tip bias

        Returns
        bias (float32): bias (V)

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Bias.Get', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        response = self.nanonisTCP.receive_response(4)

        bias = self.nanonisTCP.hex_to_float32(response[0:4])
        return bias

    def RangeSet(self,bias_range_index):
        """
        Sets the range of the Bias voltage, if different ranges are available

        Parameters
        bias_range_index : is the index out of the list of ranges which can be
                           retrieved by the function Bias.RangeGet

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Bias.RangeSet', body_size=2)

        ## Arguments
        hex_rep += self.nanonisTCP.to_hex(bias_range_index,2)                   # uint16

        self.nanonisTCP.send_command(hex_rep)

        # Receive response (check errors)
        self.nanonisTCP.receive_response(0)

    def RangeGet(self):
        """
        Returns the selectable ranges of bias voltage and the index of the
        selected one

        Returns
        bias_ranges      : returns an array of selectable bias ranges (if your
                           system supports it switching. see bias module doco)
        bias_range_index : is the index out of the list of bias ranges

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Bias.RangeGet', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        response = self.nanonisTCP.receive_response()
        if is_complete_error_trailer(response):
            self.nanonisTCP.check_error(response, 0)
        reader = ResponseReader(response)
        bias_ranges = reader.string_array()
        bias_range_index = struct.unpack(">H", reader.take(2))[0]
        if not is_complete_error_trailer(response[reader.position:]):
            raise ConnectionError("Invalid Bias.RangeGet error trailer")
        self.nanonisTCP.check_error(response, reader.position)
        return [bias_ranges, bias_range_index]

    def CalibrSet(self,calibration,offset):
        """
        Set the calibration and offset of bias voltage

        Parameters
        ----------
        calibration : calibration
        offset      : offset

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Bias.CalibrSet', body_size=8)

        ## Arguments
        hex_rep += self.nanonisTCP.float32_to_hex(calibration)
        hex_rep += self.nanonisTCP.float32_to_hex(offset)

        self.nanonisTCP.send_command(hex_rep)

        # Receive response (check errors)
        self.nanonisTCP.receive_response(0)

    def CalibrGet(self):
        """
        Gets the calibration and offset of bias voltage

        Returns
        -------
        calibration : calibration
        offset      : offset

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Bias.CalibrGet', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        # Receive response
        response = self.nanonisTCP.receive_response(8)

        calibration = self.nanonisTCP.hex_to_float32(response[0:4])
        offset      = self.nanonisTCP.hex_to_float32(response[4:8])

        return [calibration,offset]

    def Pulse(self,bias_pulse_width,bias_value,z_hold=0,rel_abs=0,wait_until_done=False):
        """
        Generates one bias pulse

        Parameters
        ----------
        bias_pulse_width : is the pulse duration in seconds
        bias_value       : is the bias value applied during the pulse
        z_hold           : sets whether the controller is set to hold
                           (deactivated) during the pulse.
                           0: no change (leave setting as is in nanonis)
                           1: hold
                           2: don't hold
        rel_abs          : sets whether the bias value argument is an absolute
                           value or relative to the current bias
                           0: no change (leave setting as is in nanonis)
                           1: relative
                           2: absolute
        wait_until_done  : 0: don't wait
                           1: wait until function is done

        """
        if not math.isfinite(bias_pulse_width) or bias_pulse_width <= 0:
            raise ValueError("Bias pulse width must be positive seconds")
        if not math.isfinite(bias_value):
            raise ValueError("Bias pulse voltage must be finite volts")
        if z_hold not in (0, 1, 2) or rel_abs not in (0, 1, 2) or wait_until_done not in (0, 1):
            raise ValueError("Invalid Bias.Pulse option")
        # R10862 and R14718 manufacturer manuals agree on the R13520 body.
        body = struct.pack(">IffHH", int(wait_until_done), bias_pulse_width,
                           bias_value, z_hold, rel_abs)
        hex_rep = self.nanonisTCP.make_header('Bias.Pulse', body_size=len(body))
        hex_rep += body.hex()

        self.nanonisTCP.send_command(hex_rep)

        # Receive response (check errors)
        self.nanonisTCP.receive_response(0)
