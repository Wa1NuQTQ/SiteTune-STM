#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 29 11:25:57 2022

@author: Julian Ceddia and Jack Hellerstedt
"""

import struct
import socket


class NanonisCommandError(RuntimeError):
    """A complete response reports a device command failure; framing is intact."""

    def __init__(self, status, description):
        self.status = status
        super().__init__(description or f"Nanonis command failed (status {status})")


class nanonisTCP:
    def __init__(
        self,
        IP='127.0.0.1',
        PORT=6501,
        max_buf_size=1024 * 1024,
        version=99999999,
        connect_timeout=5.0,
        response_timeout=10.0,
    ):
        """
        Parameters
        IP              : Listening IP address
        PORT            : Listening Port (check Nanonis File>Settings>TCP)
        max_buf_size    : maximum size of the response message. just make it big
        version         : Nanonis version. See Nanonis > help > info and take the RT Engine number.
                          Defaults to the latest version of Nanonis
        """
        self.IP   = IP
        self.PORT = PORT
        self.max_buf_size = max_buf_size
        self.version = version
        self.connect_timeout = connect_timeout
        self.response_timeout = response_timeout
        self._pending_command = None
        self.diagnostic = None
        self.diagnostic_phase = "protocol"

        self.s = self._open_socket()

    def _open_socket(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.connect_timeout)
        try:
            sock.connect((self.IP, self.PORT))
        except socket.timeout as exc:
            sock.close()
            raise TimeoutError(f"TCP connection timed out after {self.connect_timeout} s: {self.IP}:{self.PORT}") from exc
        except OSError:
            sock.close()
            raise
        sock.settimeout(self.response_timeout)
        return sock

    def set_response_timeout(self, timeout):
        self.response_timeout = timeout
        if self.s is not None:
            self.s.settimeout(timeout)

    def get_response_timeout(self):
        if self.s is None:
            return self.response_timeout
        return self.s.gettimeout()

    def make_header(self, command_name, body_size, resp=True):
        """
        Parameters
        command_name : name of the Nanonis function
        body_size    : size of the message body in bytes
        resp         : tell nanonis to send a response. response contains error
                       message so will nearly always want to receive it

        Returns
        hex_rep : hex representation of the header string
        """
        command = command_name.encode("utf-8")
        if len(command) > 32:
            raise ValueError("Nanonis command names are limited to 32 bytes")
        return struct.pack(">32sIHH", command, body_size, int(resp), 0).hex()

    ## Struct formatting:
    ## https://docs.python.org/3/library/struct.html#format-characters

    ## Hex to x conversions
    @staticmethod
    def _require_field(data, size, field):
        """Return a protocol field, with a useful error for short responses.

        Nanonis replies are binary messages with fixed-width fields.  A
        disconnected peer or a reply from a non-Nanonis service can therefore
        leave a slice empty; passing that slice to ``int('0x', 16)`` produces a
        misleading ValueError.  Validate at the conversion boundary so callers
        receive an actionable protocol error instead.
        """
        if len(data) < size:
            raise ConnectionError(
                f"Nanonis response is too short for {field}: "
                f"received {len(data)} bytes, expected {size}"
            )
        return data[:size]

    def hex_to_int16(self, data):
        return struct.unpack(">h", self._require_field(data, 2, "int16"))[0]

    def hex_to_uint16(self, data):
        return struct.unpack(">H", self._require_field(data, 2, "uint16"))[0]

    def hex_to_int32(self, data):
        return struct.unpack(">i", self._require_field(data, 4, "int32"))[0]

    def hex_to_uint32(self, data):
        return struct.unpack(">I", self._require_field(data, 4, "uint32"))[0]

    def hex_to_float64(self, data):
        return struct.unpack(">d", self._require_field(data, 8, "float64"))[0]

    def hex_to_float32(self, data):
        return struct.unpack(">f", self._require_field(data, 4, "float32"))[0]

    def float64_to_hex(self, value):
        return struct.pack(">d", value).hex()

    def float32_to_hex(self, value):
        return struct.pack(">f", value).hex()

    def to_hex(self,conv,num_bytes):
        if(conv >= 0): return hex(conv)[2:].zfill(2*num_bytes)
        if(conv < 0):  return hex((conv + (1 << 8*num_bytes)) % (1 << 8*num_bytes))[2:]

    def string_to_hex(self,string):
        return string.encode('utf-8').hex()

    def _log_protocol(self, event, command, **fields):
        diagnostic = getattr(self, "diagnostic", None)
        if diagnostic is not None:
            name = command.rstrip(b"\0").decode("utf-8", errors="replace") if command else "unknown"
            diagnostic.record(
                getattr(self, "diagnostic_phase", "protocol"), name,
                event=event, **fields,
            )

    def send_command(self, message):
        """
        Parameters
        message : message to send over TCP to nanonis
        """
        payload = bytes.fromhex(message)
        if len(payload) < 40:
            raise ValueError("Nanonis requests require a complete 40-byte header")
        command = payload[:32]
        request_fields = {"parameters_hex": payload[40:].hex(), "header_hex": payload[:40].hex()}
        self._pending_command = command
        try:
            if self.s is None:
                raise ConnectionError("Nanonis TCP connection is closed")
            self.s.sendall(payload)
        except socket.timeout as exc:
            self._log_protocol("send_failure", command, error=exc, **request_fields)
            raise TimeoutError(f"TCP send timed out after {self.s.gettimeout()} s") from exc
        except (ConnectionError, OSError) as exc:
            self._log_protocol("send_failure", command, error=exc, **request_fields)
            raise
        # In particular, an urgent BiasSpectr.Stop must reach the socket
        # before synchronous diagnostic file I/O can delay it.
        self._log_protocol("request", command, **request_fields)

    def _recv_exact(self, size, *, phase="response"):
        chunks = []
        remaining = size
        while remaining > 0:
            try:
                chunk = self.s.recv(min(self.max_buf_size, remaining))
            except socket.timeout as exc:
                command = getattr(self, "_pending_command", None)
                name = command.rstrip(b"\0").decode("utf-8", errors="replace") if command else "unknown command"
                stage = "response" if phase == "response" else f"response {phase}"
                raise TimeoutError(
                    f"TCP response timed out after {self.s.gettimeout()} s "
                    f"({name}; {stage}; received {size - remaining}/{size} bytes)"
                ) from exc
            if not chunk:
                raise ConnectionError("TCP connection closed while waiting for a Nanonis response")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def receive_response(self, error_index=-1, keep_header = False):
        """
        Parameters
        error_index : index of 'error status' within the body. -1 skip check
        keep_header : if true: return entire response. if false: return body

        Returns
        response    : either header + body or body only (keep_header)

        """
        expected = getattr(self, "_pending_command", None)
        try:
            if self.s is None:
                raise ConnectionError("Nanonis TCP connection is closed")
            header = self._recv_exact(40, phase="header")
            if expected is not None and header[:32] != expected:
                raise ConnectionError("Nanonis response command does not match the pending request")
            body_size = self.hex_to_int32(header[32:36])
            if body_size < 0:
                raise ConnectionError(f"Invalid negative Nanonis response body size: {body_size}")
            body = self._recv_exact(body_size, phase="body") if body_size else b""
            self._pending_command = None
            self._log_protocol(
                "response", expected or header[:32], readback_hex=body.hex(),
                header_hex=header.hex(),
            )
            if error_index > -1:
                self.check_error(body, error_index)
        except NanonisCommandError as exc:
            self._log_protocol("device_error", expected, error=exc)
            raise
        except (ConnectionError, TimeoutError, OSError) as exc:
            self._log_protocol("receive_failure", expected, error=exc)
            # A partial or malformed reply cannot be reused for the next
            # request. Complete NanonisCommandError replies retain framing.
            self.close_connection()
            raise
        response = header + body

        if(not keep_header):
            return body                                                         # Header is fixed to 40 bytes - drop it

        return response

    def check_error(self, response, error_index):
        """Decode the fixed uint32 status / int32 description-length trailer.

        RT releases select command schemas, not a different error trailer.
        A malformed trailer invalidates framing; a complete device error is a
        command failure and must retain the device's original description.
        """
        if error_index < 0 or error_index > len(response):
            raise ConnectionError("Invalid Nanonis error trailer offset")
        trailer = self._require_field(response[error_index:], 8, "error trailer")
        status, size = struct.unpack(">Ii", trailer)
        if size < 0:
            raise ConnectionError("Invalid negative Nanonis error description size")
        description = self._require_field(
            response[error_index + 8:], size, "error description"
        ).decode("utf-8", errors="replace")
        if status:
            raise NanonisCommandError(status, description)


    def connect(self):
        """
        Open a once closed connection
        """
        if self.s is None:
            self._pending_command = None
            self.s = self._open_socket()

    def close_connection(self):
        """
        Close the TCP connection
        """
        if self.s is not None:
            try:
                self.s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.s.close()
            self.s = None
        self._pending_command = None
