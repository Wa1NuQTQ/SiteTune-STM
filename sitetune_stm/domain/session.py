from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


class SessionScope:
    """The single mutable session boundary shared by session-aware repositories."""

    def __init__(self) -> None:
        self._session_id: str | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def select(self, session_id: str | None) -> None:
        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("Session scope id must be a non-empty string or None")
        self._session_id = session_id


@dataclass(frozen=True)
class ExperimentSession:
    name: str
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    target_class: str = "1"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Session name is required")
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Session id is required")
        if not isinstance(self.target_class, str) or not self.target_class.strip():
            raise ValueError("Session target class is required")
        if not isinstance(self.created_at, datetime) or not isinstance(
            self.updated_at, datetime
        ):
            raise ValueError("Session timestamps must be datetime values")
