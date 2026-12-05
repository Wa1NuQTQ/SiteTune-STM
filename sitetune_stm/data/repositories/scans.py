from __future__ import annotations

import json

from sitetune_stm.data.database import Database
from sitetune_stm.data.scan_store import ScanStore
from sitetune_stm.domain.scan import Scan, ScanRole
from sitetune_stm.domain.session import SessionScope
from .base import ScopedRepository


class ScanRepository(ScopedRepository):
    def __init__(
        self, database: Database, store: ScanStore,
        session_scope: SessionScope | None = None,
    ) -> None:
        super().__init__(database, session_scope)
        self.store = store

    @staticmethod
    def validate_role(role: ScanRole | str) -> ScanRole:
        try:
            return ScanRole(role)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Unsupported scan role: {role}") from error

    def add(
        self, scan: Scan, role: ScanRole | str = ScanRole.INITIAL
    ) -> Scan:
        role = self.validate_role(role)
        path = self.store.save(scan)
        try:
            with self.database.connect() as connection:
                connection.execute(
                    """
                    INSERT INTO scans (
                        id, created_at, zarr_path, config_json, channel_names_json,
                        session_id, role
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scan.id,
                        scan.created_at.isoformat(),
                        str(path),
                        json.dumps(scan.config.to_dict()),
                        json.dumps(list(scan.channels)),
                        self.session_id,
                        role.value,
                    ),
                )
        except Exception as insert_error:
            try:
                self.store.delete(scan.id)
            except OSError as cleanup_error:
                insert_error.add_note(
                    f"Orphaned Zarr data could not be removed at {path}: "
                    f"{cleanup_error}"
                )
            finally:
                scan.zarr_path = None
            raise
        return scan

    def get(self, scan_id: str) -> Scan | None:
        query = "SELECT id FROM scans WHERE id = ?"
        parameters: tuple = (scan_id,)
        if self.session_id is not None:
            query += " AND session_id = ?"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        return None if row is None else self.store.load(scan_id)

    def update_preparation(self, scan: Scan) -> None:
        """Keep later localization evidence attached to a frame in this scope."""
        query = "SELECT id FROM scans WHERE id = ?"
        parameters: tuple = (scan.id,)
        if self.session_id is not None:
            query += " AND session_id = ?"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        if row is None:
            raise ValueError(f"Scan does not exist in the current session: {scan.id}")
        self.store.update_preparation(scan)

    def list(self, role: ScanRole | str | None = None) -> list[Scan]:
        return [self.store.load(scan_id) for scan_id in self._ordered_ids(role)]

    def legacy_corral_sources(self) -> list[Scan]:
        """Restore adopted 20 nm source scans saved under the former role."""
        with self.database.connect() as connection:
            rows = connection.execute(
                """SELECT id FROM scans WHERE session_id IS ? AND role = ?
                   AND json_extract(config_json, '$.size_x') BETWEEN 19.99e-9 AND 20.01e-9
                   AND json_extract(config_json, '$.size_y') BETWEEN 19.99e-9 AND 20.01e-9
                   ORDER BY created_at DESC, id DESC""",
                (self.session_id, ScanRole.PREPARATION.value),
            ).fetchall()
        sources = []
        for row in rows:
            scan_id = row["id"]
            if not self.store.path_for(scan_id).is_dir():
                continue
            attrs = self.store.attributes(scan_id)
            if ((attrs.get("grid_context") or {}).get("corral_stage") == "source"
                    and (attrs.get("stability") or {}).get("adopted")):
                sources.append(self.store.load(scan_id))
        return sources

    def latest(self, role: ScanRole | str | None = None) -> Scan | None:
        ids = self._ordered_ids(role, limit=1)
        return self.store.load(ids[0]) if ids else None

    def _ordered_ids(
        self, role: ScanRole | str | None, *, limit: int | None = None,
    ) -> list[str]:
        conditions = []
        parameters: list[str | int] = []
        session_id = self.session_id
        if session_id is not None:
            conditions.append("session_id = ?")
            parameters.append(session_id)
        if role is not None:
            role = self.validate_role(role)
            conditions.append("role = ?")
            parameters.append(role.value)
        query = "SELECT id FROM scans"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            parameters.append(limit)
        with self.database.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [str(row["id"]) for row in rows]
