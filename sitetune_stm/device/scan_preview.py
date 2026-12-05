"""Read-only partial Z frames on the configured observation connection."""

from collections import deque
import logging
import socket
from threading import Event, Thread

import numpy as np

from nanonis.ExperimentClient import NanonisExperimentClient
from sitetune_stm.domain.scan import ScanDirection
from sitetune_stm.device.discovery import local_connection_owners


_logger = logging.getLogger(__name__)


class NativeScanPreview:
    def __init__(self, connection, config, channel, scan_direction):
        self.connection = connection
        self.config = config
        self.channel = channel
        self.scan_direction = scan_direction
        self._latest = deque(maxlen=1)
        self._socket = None
        self._done = Event()
        self._connecting = Event()
        self._thread = Thread(target=self._read, name="scan-z-preview", daemon=True)

    def start(self):
        try:
            self._thread.start()
        except RuntimeError as error:
            _logger.info("Partial Z preview thread unavailable: %s", error)

    def take(self):
        try:
            return self._latest.pop()
        except IndexError:
            return None

    def close(self, *, wait=False):
        self._done.set()
        # Release only this observer's port, even if FrameDataGrab is still
        # awaiting a reply. The acquisition/control socket is independent.
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if wait and self._connecting.is_set() and self._thread.is_alive():
            # Called after the primary Stop/transfer. The observer has a
            # bounded connect timeout and socket shutdown interrupts reads.
            # Later I–V monitors can now reuse the port.
            self._thread.join()

    def _read(self):
        connection = self.connection
        port = connection.iv_live_port
        try:
            if local_connection_owners(connection.host, port):
                return
            self._connecting.set()
            if self._done.is_set():
                return
            with NanonisExperimentClient(
                ip="127.0.0.1" if connection.host == "::1" else connection.host,
                port=port, version=connection.version,
                connect_timeout=min(connection.connect_timeout, 1.0),
                response_timeout=min(connection.response_timeout, 1.0),
            ) as reader:
                self._socket = reader.ntcp.s
                try:
                    self._read_frames(reader)
                finally:
                    self._socket = None
        except Exception as error:
            # Partial preview is optional. The main connection owns scan
            # status, Stop and the final validated frame transfer.
            _logger.info("Partial Z preview unavailable: %s", error)

    def _read_frames(self, reader):
        config = self.config
        shape = (config.pixels_y, config.pixels_x)
        data_direction = int(config.direction is ScanDirection.FORWARD)
        if self._done.is_set() or not reader.scan.StatusGet():
            return
        if tuple(reader.scan_channel_indexes_for_signal_names(("Z",))) != (self.channel,):
            return
        x, y, width, height, angle = reader.scan.FrameGet()
        if (not np.isclose(angle, 0., atol=1e-4) or not np.allclose(
                (x, y, width, height), (config.center_x, config.center_y, config.size_x, config.size_y),
                rtol=1e-6, atol=1e-12)):
            return
        previous_rows = None
        while not self._done.is_set():
            _, data, direction = reader.scan.FrameDataGrab(self.channel, data_direction)
            if direction != self.scan_direction or data.shape != shape:
                return
            # Require an advancing partial buffer. A static image, including
            # any previously completed frame, cannot establish scan progress.
            finite = np.isfinite(data)
            rows = finite.all(axis=1)
            n_complete = np.count_nonzero(rows)
            contiguous_edge = n_complete > 0 and (rows[:n_complete].all() or rows[-n_complete:].all())
            if (previous_rows is not None and contiguous_edge and (~finite.any(axis=1)).any()
                    and np.all(rows[previous_rows]) and np.any(rows & ~previous_rows)):
                image = np.where(rows[:, None], data, np.nan)
                image.setflags(write=False)
                self._latest.append(image)
            previous_rows = rows
            if self._done.wait(0.5):
                return
