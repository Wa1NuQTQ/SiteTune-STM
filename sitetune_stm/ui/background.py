from __future__ import annotations

from collections.abc import Callable
import logging

from PySide6.QtCore import QObject, QThread, Signal, Slot


_logger = logging.getLogger(__name__)


class _CallWorker(QObject):
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, function: Callable[[], object]) -> None:
        super().__init__()
        self.function = function

    @Slot()
    def run(self) -> None:
        try:
            self.succeeded.emit(self.function())
        except BaseException as error:
            _logger.exception("Background operation failed")
            self.failed.emit(error)
        finally:
            self.finished.emit()


class _CallResultReceiver(QObject):
    """Run arbitrary Python callbacks only on the receiver's Qt thread."""

    delivered = Signal(QThread)

    def __init__(
        self,
        thread: QThread,
        on_success: Callable[[object], None],
        on_error: Callable[[BaseException], None],
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self.thread = thread
        self.on_success = on_success
        self.on_error = on_error

    @Slot(object)
    def deliver_success(self, value: object) -> None:
        try:
            self.on_success(value)
        except Exception as error:
            self._deliver_error(error)
        finally:
            self._delivered()

    @Slot(object)
    def deliver_error(self, error: BaseException) -> None:
        try:
            self._deliver_error(error)
        finally:
            self._delivered()

    def _deliver_error(self, error: BaseException) -> None:
        try:
            self.on_error(error)
        except Exception:
            _logger.exception("Background result error callback failed")

    def _delivered(self) -> None:
        self.delivered.emit(self.thread)
        self.deleteLater()


class _BackgroundCallRegistry(QObject):
    """Keep child-thread lifecycle changes serialized on the UI thread."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._calls_by_thread: dict[
            QThread, tuple[QThread, _CallWorker, _CallResultReceiver]
        ] = {}
        self._finished_threads: set[QThread] = set()
        self._delivered_results: set[QThread] = set()

    def track(
        self,
        thread: QThread,
        worker: _CallWorker,
        receiver: _CallResultReceiver,
    ) -> None:
        call = (thread, worker, receiver)
        self._calls_by_thread[thread] = call
        thread.finished.connect(self._thread_finished)
        receiver.delivered.connect(self._result_delivered)

    @property
    def has_calls(self) -> bool:
        return bool(self._calls_by_thread)

    def discard(self, thread: QThread) -> None:
        """Forget a worker that failed before its thread could start."""
        self._calls_by_thread.pop(thread, None)
        self._finished_threads.discard(thread)
        self._delivered_results.discard(thread)

    @Slot()
    def _thread_finished(self) -> None:
        thread = self.sender()
        if isinstance(thread, QThread):
            self._finished_threads.add(thread)
            self._remove_finished_call_if_delivered(thread)

    @Slot(QThread)
    def _result_delivered(self, thread: QThread) -> None:
        self._delivered_results.add(thread)
        self._remove_finished_call_if_delivered(thread)

    def _remove_finished_call_if_delivered(self, thread: QThread) -> None:
        if thread not in self._finished_threads or thread not in self._delivered_results:
            return
        self._calls_by_thread.pop(thread, None)
        self._finished_threads.discard(thread)
        self._delivered_results.discard(thread)
        # A result callback may enter a modal event loop. Keep its QThread
        # alive until delivery finishes, even when the worker already exited.
        thread.deleteLater()


def run_in_thread(
    owner: QObject,
    function: Callable[[], object],
    on_success: Callable[[object], None],
    on_error: Callable[[BaseException], None],
) -> None:
    lifecycle_owner = _lifecycle_owner(owner)
    thread: QThread | None = None
    worker: _CallWorker | None = None
    receiver: _CallResultReceiver | None = None
    registry: _BackgroundCallRegistry | None = None
    try:
        thread = QThread(lifecycle_owner)
        worker = _CallWorker(function)
        receiver = _CallResultReceiver(
            thread, on_success, on_error, parent=lifecycle_owner
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.succeeded.connect(receiver.deliver_success)
        worker.failed.connect(receiver.deliver_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)

        registry = getattr(lifecycle_owner, "_background_registry", None)
        if registry is None:
            registry = _BackgroundCallRegistry(lifecycle_owner)
            setattr(lifecycle_owner, "_background_registry", registry)
        registry.track(thread, worker, receiver)
        thread.start()
    except Exception as error:
        if registry is not None and thread is not None:
            registry.discard(thread)
        for obj in (worker, receiver, thread):
            if obj is not None:
                obj.deleteLater()
        try:
            on_error(error)
        except Exception:
            _logger.exception("Background setup error callback failed")


def _lifecycle_owner(owner: QObject) -> QObject:
    """Track widget work at its top-level window so close/session guards see it."""
    window = getattr(owner, "window", None)
    if callable(window):
        candidate = window()
        if isinstance(candidate, QObject):
            return candidate
    return owner


def has_background_calls(owner: QObject) -> bool:
    lifecycle_owner = _lifecycle_owner(owner)
    registry = getattr(lifecycle_owner, "_background_registry", None)
    return bool(registry is not None and registry.has_calls)
