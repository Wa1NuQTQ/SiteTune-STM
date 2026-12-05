from __future__ import annotations

from sitetune_stm.data.database import Database
from sitetune_stm.domain.session import SessionScope


class ScopedRepository:
    """Share the selected session; concrete repositories own their SQL queries."""

    def __init__(self, database: Database, session_scope: SessionScope | None = None) -> None:
        self.database = database
        self.session_scope = session_scope or SessionScope()
        self.database.initialize()

    @property
    def session_id(self) -> str | None:
        return self.session_scope.session_id

    def bind_session_scope(self, scope: SessionScope) -> None:
        self.session_scope = scope
