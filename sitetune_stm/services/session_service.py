from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

from sitetune_stm.data.repositories import (
    AnnotationRepository,
    IVSweepRepository,
    ModelRepository,
    ScanRepository,
    SessionRepository,
)
from sitetune_stm.domain.session import ExperimentSession, SessionScope
from sitetune_stm.domain.scan import ScanRole


class SessionService:
    """Selects the data scope shared by the session-aware repositories."""

    def __init__(
        self,
        sessions: SessionRepository,
        scans: ScanRepository,
        annotations: AnnotationRepository,
        models: ModelRepository,
        *,
        iv_sweeps: IVSweepRepository,
        models_root: Path | str | None = None,
    ) -> None:
        self.sessions = sessions
        self.scans = scans
        self.annotations = annotations
        self.models = models
        self.iv_sweeps = iv_sweeps
        self.scope = SessionScope()
        self.models_root = Path(
            models_root or (Path(self.scans.store.root).parent / "models")
        ).resolve()
        for repository in (self.scans, self.annotations, self.models, self.iv_sweeps):
            repository.bind_session_scope(self.scope)
        self.cleanup_warnings: tuple[str, ...] = ()

    @property
    def current_id(self) -> str | None:
        return self.scope.session_id

    def open_or_create_default(self) -> ExperimentSession:
        available = self.sessions.list()
        if available:
            return self.select(available[0].id)
        return self.create(datetime.now().strftime("Session %Y-%m-%d %H:%M"))

    def create(self, name: str) -> ExperimentSession:
        session = self.sessions.add(ExperimentSession(name=name.strip()))
        return self.select(session.id)

    def select(self, session_id: str) -> ExperimentSession:
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        self.scope.select(session.id)
        return session

    def list(self) -> list[ExperimentSession]:
        return self.sessions.list()

    def delete(self, session_id: str) -> ExperimentSession:
        was_current = self.current_id == session_id
        scan_ids = self.sessions.delete(session_id)
        warnings = []
        for scan_id in scan_ids:
            try:
                self.scans.store.delete(scan_id)
            except (OSError, ValueError) as error:
                warnings.append(f"scan {scan_id}: {error}")
        try:
            self._delete_model_directory(session_id)
        except (OSError, ValueError) as error:
            warnings.append(f"models for session {session_id}: {error}")

        if was_current:
            self.scope.select(None)
        elif self.current_id is not None:
            self.cleanup_warnings = tuple(warnings)
            return self.current()
        self.cleanup_warnings = tuple(warnings)
        available = self.sessions.list()
        if available:
            return self.select(available[0].id)
        return self.create(datetime.now().strftime("Session %Y-%m-%d %H:%M"))

    def current(self) -> ExperimentSession:
        if self.current_id is None:
            raise RuntimeError("No experiment session is selected")
        session = self.sessions.get(self.current_id)
        if session is None:
            raise RuntimeError("The selected experiment session no longer exists")
        return session

    def current_models_root(self) -> Path:
        """Return the model-package directory owned by the selected session."""
        return self._models_directory(self.current().id)

    def save_target_class(self, target_class: str) -> ExperimentSession:
        if self.current_id is None:
            raise RuntimeError("No experiment session is selected")
        return self.sessions.save_target_class(self.current_id, target_class)

    def touch(self) -> None:
        if self.current_id is not None:
            self.sessions.touch(self.current_id)

    def initial_scans(self):
        return self.scans.list(role=ScanRole.INITIAL)

    def _delete_model_directory(self, session_id: str) -> None:
        path = self._models_directory(session_id)
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()

    def _models_directory(self, session_id: str) -> Path:
        path = (self.models_root / session_id).resolve()
        if path.parent != self.models_root:
            raise ValueError(f"Invalid session id: {session_id!r}")
        return path
