# -*- coding: utf-8 -*-
"""
Created on Tue Apr 26 09:33:32 2022

@author: jced0001
"""
import struct

import numpy as np

from nanonis.codec import ResponseReader, encode_string, encode_string_array, is_complete_error_trailer
class Scan:
    """
    Nanonis Scan Module
    """
    def __init__(self, nanonisTCP):
        self.nanonisTCP = nanonisTCP
        self.version = nanonisTCP.version
        self._props_has_modules = None

    def Action(self, scan_action, scan_direction="up"):
        """
        Sarts, stops, pauses, or resumes a scan

        Parameters
        scan_action     : one of "start", "stop", "pause", "resume"
        scan_direction  : "up" or "down"

        """
        action_dict = {"start": 0, "stop": 1, "pause": 2, "resume": 3}
        directions = {"down": 0, "up": 1}
        if scan_action not in action_dict or scan_direction not in directions:
            raise ValueError("Unsupported scan action or direction")
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.Action', body_size=6)

        ## arguments
        hex_rep += struct.pack(">HI", action_dict[scan_action], directions[scan_direction]).hex()

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response (check errors)
        self.nanonisTCP.receive_response(0)

    def Start(self, direction="up"):
        return self.Action("start", direction)

    def Stop(self):
        return self.Action("stop")

    def Pause(self):
        return self.Action("pause")

    def Resume(self):
        return self.Action("resume")

    def StatusGet(self):
        """
        Returns if the scan is running or not.

        True if running
        False if not
        """
        # This command is already documented in July 2021 R10862 (p.80),
        # and is supported by the confirmed R13520 target.

        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.StatusGet', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response
        response = self.nanonisTCP.receive_response(4)

        status = self.nanonisTCP.hex_to_uint32(response[0:4])
        if status not in (0, 1):
            raise ConnectionError("Invalid Nanonis scan status")
        return bool(status)

    def WaitEndOfScan(self, timeout=-1):
        """
        Waits for the end-of-scan (EOS)
        """
        hex_rep = self.nanonisTCP.make_header('Scan.WaitEndOfScan', body_size=4)

        if timeout < -1:
            raise ValueError("Scan timeout must be -1 or a nonnegative millisecond count")
        hex_rep += struct.pack(">i", timeout).hex()
        self.nanonisTCP.send_command(hex_rep)

        response = self.nanonisTCP.receive_response()
        if is_complete_error_trailer(response):
            self.nanonisTCP.check_error(response, 0)
        reader = ResponseReader(response)
        timeout_status = reader.u32()
        if timeout_status not in (0, 1):
            raise ConnectionError("Invalid Nanonis scan timeout status")
        file_path = reader.text()
        if not is_complete_error_trailer(response[reader.position:]):
            raise ConnectionError("Invalid Scan.WaitEndOfScan error trailer")
        self.nanonisTCP.check_error(response, reader.position)
        return [bool(timeout_status), len(file_path.encode("utf-8")), file_path]

    def WaitEndOfLine(self,timeout=-1):
        """
        Waits for the end-of-scan
        This function returns only when an end-of-scan or timeout occurs (which
        ever occurs first)

        Parameters
        timeout : timeout in ms. if -1, it waits indefinitely

        Returns
        timeout_status : 1: function timed out. 0: didn't time out


        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.WaitEndOfLine', body_size=4)

        ## arguments
        hex_rep += self.nanonisTCP.to_hex(timeout,4)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response
        response = self.nanonisTCP.receive_response()

        timeout_status = self.nanonisTCP.hex_to_uint32(response[0:4]) > 0
        line_number    = self.nanonisTCP.hex_to_uint32(response[4:8])
        type_of_movement = self.nanonisTCP.hex_to_uint16(response[8:10])
        pass_number = self.nanonisTCP.hex_to_uint32(response[10:14])

        self.nanonisTCP.check_error(response, 14)

        types_of_movement = {
            0: "forward",
            1: "backward",
            2: "center",
            3: "start"
        }
        return [timeout_status, line_number, types_of_movement[type_of_movement], pass_number]

    def FrameSet(self,x,y,w,h,angle=0):
        """
        Configures the scan frame position and dimensions

        Parameters
        x     : centre x coordinate
        y     : centre y coordinate
        w     : scan frame width
        h     : scan frame height
        angle : scan frame angle (degrees). angle > 0: clockwise

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.FrameSet', body_size=20)

        ## arguments
        hex_rep += self.nanonisTCP.float32_to_hex(x)
        hex_rep += self.nanonisTCP.float32_to_hex(y)
        hex_rep += self.nanonisTCP.float32_to_hex(w)
        hex_rep += self.nanonisTCP.float32_to_hex(h)
        hex_rep += self.nanonisTCP.float32_to_hex(angle)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response (check errors)
        self.nanonisTCP.receive_response(0)

    def FrameGet(self):
        """
        Returns the scan frame position and dimensions

        Returns
        x     : centre x coordinate
        y     : centre y coordinate
        w     : scan frame width
        h     : scan frame height
        angle : scan frame angle (degrees). angle > 0: clockwise

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.FrameGet', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response
        response = self.nanonisTCP.receive_response(20)

        x     = self.nanonisTCP.hex_to_float32(response[0:4])
        y     = self.nanonisTCP.hex_to_float32(response[4:8])
        w     = self.nanonisTCP.hex_to_float32(response[8:12])
        h     = self.nanonisTCP.hex_to_float32(response[12:16])
        angle = self.nanonisTCP.hex_to_float32(response[16:20])

        return [x,y,w,h,angle]

    def BufferSet(self,channel_indexes=None,pixels=None,lines=None):
        """
        Configures the scan buffer parameters

        Parameters
        num_channels    : number of recorded channels.
        channel_indexes : Nanonis v < R11798, use slot number:
                          Indexes of recorded channels (see signals manager or
                          use Signals.InSlotsGet function)

                          Nanonis v >= R11798, use RT Index:
                          Indexes of recorded channels. The index is comprised between 0
                          and 127, and it corresponds to the full list of signals available in the system.
                          To get the signal name and its corresponding index in the list of the 128 available signals in the Nanonis
                          Controller, use the Signal.NamesGet function, or check the RT Idx value in the Signals Manager module.
        pixels          : number of pixels per line. forced to a multiple of 16
        lines           : number of scan lines

        """
        if channel_indexes is None or pixels is None or lines is None:
            _, buf_channel_indexes, buf_pixels, buf_lines = self.BufferGet()
            if channel_indexes is None: channel_indexes = buf_channel_indexes
            if pixels is None: pixels = buf_pixels
            if lines is None: lines = buf_lines
        if len(channel_indexes) == 0 or pixels <= 0 or lines <= 0:
            raise ValueError("Scan buffer needs recorded channels and positive dimensions")

        num_channels = len(channel_indexes)                                     # num_channels is needed as an argument
        body_size    = 12 + 4*num_channels                                      # Variable body size depending on number of channels. each channel index is a float32 thus 4 bytes

        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.BufferSet', body_size=body_size)

        ## arguments
        body = struct.pack(">i", num_channels)
        body += b"".join(struct.pack(">i", c) for c in channel_indexes)
        body += struct.pack(">ii", pixels, lines)
        hex_rep += body.hex()

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response (check errors)
        self.nanonisTCP.receive_response(0)

    def BufferGet(self):
        """
        Returns the scan buffer parameters

        Returns
        num_channels    : number of recorded channels.
        channel_indexes : Nanonis v < R11798, slot number:
                          Indexes of recorded channels (see signals manager or
                          use Signals.InSlotsGet function)

                          Nanonis v >= R11798, RT Index:
                          Indexes of recorded channels. The index is comprised between 0
                          and 127, and it corresponds to the full list of signals available in the system.
                          To get the signal name and its corresponding index in the list of the 128 available signals in the Nanonis
                          Controller, use the Signal.NamesGet function, or check the RT Idx value in the Signals Manager module.
        pixels          : number of pixels per line. forced to a multiple of 16
        lines           : number of scan lines

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.BufferGet', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response
        response = self.nanonisTCP.receive_response()

        if is_complete_error_trailer(response):
            self.nanonisTCP.check_error(response, 0)
        reader = ResponseReader(response)
        num_channels = reader.i32()
        if num_channels < 0 or num_channels > max(0, reader.remaining - 16) // 4:
            raise ConnectionError("Invalid Nanonis scan buffer channel count")
        channel_indexes = [reader.i32() for _ in range(num_channels)]
        pixels, lines = reader.i32(), reader.i32()
        if pixels <= 0 or lines <= 0:
            raise ConnectionError("Invalid Nanonis scan buffer dimensions")
        if not is_complete_error_trailer(response[reader.position:]):
            raise ConnectionError("Invalid Scan.BufferGet error trailer")
        self.nanonisTCP.check_error(response, reader.position)
        return [num_channels, channel_indexes, pixels, lines]

    def PropsSet(
        self, continuous_scan=0, bouncy_scan=0, autosave=0,
        series_name=None, comment=None, modules_names=None,
        autopaste="no_change",
    ):
        """Set scan properties; module-array byte size excludes its two headers.

        Continuous/bouncy: 0 unchanged, 1 on, 2 off.
        Autosave/autopaste: 0 unchanged, 1 all, 2 next, 3 off.
        The validated PropsGet layout selects whether the module-name array
        is required, including an empty array. Saved R13520 exchanges show
        that omitting this field causes UnflattenToArrayString to fail.
        Parameter metadata returned by PropsGet is never sent by PropsSet.
        Omitted names/comments/module selections retain their current values.
        """
        options = {"no_change": 0, "all": 1, "next": 2, "off": 3, 0: 0, 1: 1, 2: 2, 3: 3}
        if autopaste not in options:
            raise ValueError("Unsupported scan autopaste option")
        if continuous_scan not in (0, 1, 2) or bouncy_scan not in (0, 1, 2) or autosave not in (0, 1, 2, 3):
            raise ValueError("Invalid scan property flag")
        if self.version < 14573 and options[autopaste]:
            raise NotImplementedError("Scan TCP autopaste requires R14573 or later")
        if (self._props_has_modules is None or series_name is None or comment is None
                or (self._props_has_modules and modules_names is None)):
            current = self.PropsGet()
            if series_name is None:
                series_name = current[3]
            if comment is None:
                comment = current[4]
            if modules_names is None:
                modules_names = current[5]
        if not self._props_has_modules and modules_names:
            raise NotImplementedError("Scan module-name configuration is not supported by this response layout")
        body = struct.pack(">III", continuous_scan, bouncy_scan, autosave)
        body += encode_string(series_name) + encode_string(comment)
        if self._props_has_modules:
            body += encode_string_array(modules_names or ())
        if self.version >= 14573:
            body += struct.pack(">I", options[autopaste])
        header = self.nanonisTCP.make_header("Scan.PropsSet", len(body))
        self.nanonisTCP.send_command(header + body.hex())
        self.nanonisTCP.receive_response(0)

    def PropsGet(self):
        """Return flags, series/comment, module names and optional autopaste.

        Saved R13520 replies also include the module/parameter extensions.
        Accept those documented fields when present in an older response,
        requiring their full structure and an exact error trailer. Remember
        the validated module-array layout for the matching PropsSet request.
        R14437 includes module parameter metadata but no autopaste field in
        this response. Later layouts may include autopaste before the error
        trailer. Missing autopaste is returned as None, rather than guessed
        from a parameter count. Continuous/bouncy getter flags are 0=off,
        1=on, whereas setters use 1=on, 2=off (0=no change). Autosave getter
        values are 0=all, 1=next, 2=off; setters use 1=all, 2=next, 3=off.
        """
        self._props_has_modules = None
        self.nanonisTCP.send_command(self.nanonisTCP.make_header("Scan.PropsGet", 0))
        response = self.nanonisTCP.receive_response()
        if is_complete_error_trailer(response):
            self.nanonisTCP.check_error(response, 0)
        reader = ResponseReader(response)
        flags = [reader.u32() for _ in range(3)]
        if flags[0] not in (0, 1) or flags[1] not in (0, 1) or flags[2] not in (0, 1, 2):
            raise ConnectionError("Invalid scan property readback flags")
        series_name, comment = reader.text(), reader.text()

        def at_error_trailer():
            tail = response[reader.position:]
            return (
                is_complete_error_trailer(tail)
                or is_complete_error_trailer(tail[4:])
            )

        modules_names = []
        has_modules = self.version > 14000 or not at_error_trailer()
        if has_modules:
            modules_names = reader.string_array()
        if self.version >= 14429 or not at_error_trailer():
            count = reader.i32()
            reader.validate_count(count)
            parameter_counts = [reader.i32() for _ in range(count)]
            if count != len(modules_names) or any(value < 0 for value in parameter_counts):
                raise ConnectionError("Invalid scan module parameter counts")
            rows, columns = reader.i32(), reader.i32()
            if rows < 0 or columns < 0:
                raise ConnectionError("Invalid scan module parameter dimensions")
            reader.texts(rows * columns)
        autopaste = None
        trailer = response[reader.position:]
        if not is_complete_error_trailer(trailer):
            if not is_complete_error_trailer(trailer[4:]):
                raise ConnectionError("Invalid scan properties error trailer")
            autopaste = reader.u32()
            if autopaste not in {0, 1, 2, 3}:
                raise ConnectionError("Invalid scan autopaste value")
        self.nanonisTCP.check_error(response, reader.position)
        self._props_has_modules = has_modules
        return [*flags, series_name, comment, modules_names, autopaste]

    def SpeedSet(self,fwd_speed=0,bwd_speed=0,fwd_line_time=0,bwd_line_time=0,const_param=-1,speed_ratio=0):
        """
        Configures the scan speed parameters. Best practice here is to define
        at least (fwd_speed or fwd_line_time)
               + (corresponding bwd param or speed_ratio)

        e.g like one of these:

            SpeedSet(fwd_speed=150e-9,bwd_speed=400e-9)
            SpeedSet(fwd_line_time=1,bwd_line_time=0.25)
            SpeedSet(fwd_speed=150e-9,speed_ratio=2)
            SpeedSet(fwd_line_time=1,speed_ratio=2)

        Parameters
        fwd_speed       : forward linear speed (m/s)
        bwd_speed       : backward linear speed (m/s)
        fwd_line_time   : forward time per line
        bwd_line_time   : backward time per line
        const_param     : defines which speed parameter to keep constant
                          0: No change (leave setting as is)
                          1: keeps linear speed constant
                          2: keeps time per line constant
        speed_ratio     : defines the backward tip speed relative to the
                          forward tip speed

        """
        buf_fwd_speed, buf_bwd_speed, buf_fwd_line_time, buf_bwd_line_time, buf_const_param, buf_speed_ratio = self.SpeedGet()

        if(const_param < 0):                                                    # If const_param is not provided, figure out what it should be based on inputs
            if(fwd_speed and not fwd_line_time):  const_param = 1               # If speed is provided and time is not, then assume we want to set speed
            if(not fwd_speed and fwd_line_time):  const_param = 2               # If time is provided and speed is not, then assume we want to set time

        if(const_param < 0):
            if(bwd_speed and not bwd_line_time):  const_param = 1               # If speed is provided and time is not, then assume we want to set speed
            if(not bwd_speed and bwd_line_time):  const_param = 2               # If time is provided and speed is not, then assume we want to set time

        if(bwd_speed and fwd_speed and not speed_ratio):                        # If bwd_speed and fwd_speed have been provided, then set the speed_ratio.)
            speed_ratio = bwd_speed/fwd_speed                                   # Nanonis Speed module seems to do literally nothing with the bwd parameters... it just used the speed_ratio to calc bwd from fwd

        if(bwd_line_time and fwd_line_time and not speed_ratio):                # If bwd_line_time and fwd_line_time have been provided...
            speed_ratio = fwd_line_time/bwd_line_time                           # then set the speed ratio similar to above. If speed and time have been provided then the ratio is calculated based on time

        # Could add more functionality here to accommodate for other combinations of inputs. Not going to do that unless necessary

        if const_param < 0:
            # Getter: 0=linear speed, 1=line time. Setter: 1/2 respectively.
            if buf_const_param not in (0, 1):
                raise ConnectionError("Invalid scan speed keep-parameter readback")
            const_param = buf_const_param + 1
        if const_param not in (0, 1, 2):
            raise ValueError("Invalid scan speed keep-parameter option")
        if(not fwd_speed):      fwd_speed     = buf_fwd_speed
        if(not bwd_speed):      bwd_speed     = buf_bwd_speed
        if(not fwd_line_time):  fwd_line_time = buf_fwd_line_time
        if(not bwd_line_time):  bwd_line_time = buf_bwd_line_time
        if(not speed_ratio):    speed_ratio   = buf_speed_ratio

        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.SpeedSet', body_size=22)

        ## arguments
        hex_rep += self.nanonisTCP.float32_to_hex(fwd_speed)
        hex_rep += self.nanonisTCP.float32_to_hex(bwd_speed)
        hex_rep += self.nanonisTCP.float32_to_hex(fwd_line_time)
        hex_rep += self.nanonisTCP.float32_to_hex(bwd_line_time)
        hex_rep += self.nanonisTCP.to_hex(const_param,2)
        hex_rep += self.nanonisTCP.float32_to_hex(speed_ratio)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response (check errors)
        self.nanonisTCP.receive_response(0)

    def SpeedGet(self):
        """
        Returns the scan speed parameters

        Returns
        fwd_speed       : forward linear speed (m/s)
        bwd_speed       : backward linear speed (m/s)
        fwd_line_time   : forward time per line
        bwd_line_time   : backward time per line
        const_param     : defines which speed parameter to keep constant
                          0: No change (leave setting as is)
                          1: keeps linear speed constant
                          2: keeps time per line constant
        speed_ratio     : defines the backward tip speed relative to the
                          forward tip speed

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.SpeedGet', body_size=0)

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response
        response = self.nanonisTCP.receive_response(22)

        fwd_speed     = self.nanonisTCP.hex_to_float32(response[0:4])
        bwd_speed     = self.nanonisTCP.hex_to_float32(response[4:8])
        fwd_line_time = self.nanonisTCP.hex_to_float32(response[8:12])
        bwd_line_time = self.nanonisTCP.hex_to_float32(response[12:16])
        const_param   = self.nanonisTCP.hex_to_uint16(response[16:18])
        speed_ratio   = self.nanonisTCP.hex_to_float32(response[18:22])

        return [fwd_speed,bwd_speed,fwd_line_time,bwd_line_time,const_param,speed_ratio]

    def FrameDataGrab(self,channel_index,data_direction):
        """
        Returns the scan data of the selected frame

        Parameters
        channel_index   : selects which channel to get the data from. The
                          channel must be one of the acquired channels. The
                          list of acquired channels while scanning can be
                          configured by the function Scan.BufferSet or read by
                          the function Scan.BufferGet
        data_direction : selects the data direction to be read.
                         0: backward
                         1: forward

        Returns
        -------
        None.

        """
        ## Make Header
        hex_rep = self.nanonisTCP.make_header('Scan.FrameDataGrab', body_size=8)

        ## arguments
        if data_direction not in (0, 1):
            raise ValueError("Scan data direction must be 0 or 1")
        hex_rep += struct.pack(">II", channel_index, data_direction).hex()

        self.nanonisTCP.send_command(hex_rep)

        # Receive Response
        response = self.nanonisTCP.receive_response()
        if is_complete_error_trailer(response):
            self.nanonisTCP.check_error(response, 0)
        reader = ResponseReader(response)
        channel_name = reader.text()
        rows, columns = reader.i32(), reader.i32()
        if rows <= 0 or columns <= 0:
            raise ConnectionError("Invalid Nanonis scan data dimensions")
        # Check the byte count before allocating an array from device metadata.
        raw_data = reader.take(rows * columns * 4)
        direction = reader.u32()
        if direction not in (0, 1):
            raise ConnectionError("Invalid Nanonis scan direction")
        if not is_complete_error_trailer(response[reader.position:]):
            raise ConnectionError("Invalid Scan.FrameDataGrab error trailer")
        self.nanonisTCP.check_error(response, reader.position)
        data = np.frombuffer(raw_data, dtype=">f4").astype(np.float32).reshape(rows, columns)
        return [channel_name, data, ("down", "up")[direction]]
