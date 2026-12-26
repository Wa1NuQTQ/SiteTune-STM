from __future__ import annotations

from sitetune_stm.data.database import Database
from sitetune_stm.domain.session import ExperimentSession


class SessionRepository:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.database.initialize()

    def add(self, session: ExperimentSession) -> ExperimentSession:
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    id, name, created_at, updated_at, target_class
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session.id,
                    session.name.strip(),
                    session.created_at.isoformat(),
                    session.updated_at.isoformat(),
                    session.target_class.strip(),
                ),
            )
        return session

    def get(self, session_id: str) -> ExperimentSession | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return None if row is None else _session_from_row(row)

    def list(self) -> list[ExperimentSession]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
        return [_session_from_row(row) for row in rows]

    def save_target_class(self, session_id: str, target_class: str) -> ExperimentSession:
        target_class = target_class.strip()
        if not target_class:
            raise ValueError("Session target class is required")
        now = _now_iso()
        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE sessions SET target_class = ?, updated_at = ? WHERE id = ?
                """,
                (target_class, now, session_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(session_id)
        session = self.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def touch(self, session_id: str) -> None:
        with self.database.connect() as connection:
            cursor = connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (_now_iso(), session_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(session_id)

    def delete(self, session_id: str) -> list[str]:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM corral_runs WHERE session_id=? "
                                  "AND state IN ('running','hardware_uncertain') LIMIT 1", (session_id,)).fetchone():
                raise ValueError("Resolve the active or unverified corral run before deleting the session.")
            session = connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if session is None:
                raise KeyError(session_id)
            scan_ids = [
                str(row["id"])
                for row in connection.execute(
                    "SELECT id FROM scans WHERE session_id = ?", (session_id,)
                ).fetchall()
            ]
            if Database.table_exists(connection, "pulse_experiment_archive"):
                connection.execute(
                    "DELETE FROM pulse_experiment_archive WHERE session_id = ?",
                    (session_id,),
                )
            connection.execute(
                "DELETE FROM iv_sweeps WHERE session_id = ?", (session_id,)
            )
            connection.execute(
                """
                DELETE FROM annotations
                WHERE scan_id IN (SELECT id FROM scans WHERE session_id = ?)
                """,
                (session_id,),
            )
            connection.execute("DELETE FROM models WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM bias_point_models WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM bias_point_settings WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM scans WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return scan_ids


def _session_from_row(row) -> ExperimentSession:
    from datetime import datetime

    return ExperimentSession(
        id=str(row["id"]),
        name=str(row["name"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
        target_class=str(row["target_class"] or "1"),
    )


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
