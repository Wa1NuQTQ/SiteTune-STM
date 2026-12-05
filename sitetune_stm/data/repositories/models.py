from __future__ import annotations

import json

from sitetune_stm.domain.model import ModelRecord, ModelState
from .base import ScopedRepository


class ModelRepository(ScopedRepository):

    def add(self, model: ModelRecord) -> ModelRecord:
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO models
                    (id, created_at, state, annotation_fingerprint, package_path,
                     metrics_json, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model.id,
                    model.created_at.isoformat(),
                    model.state.value,
                    model.annotation_fingerprint,
                    str(model.package_path) if model.package_path else None,
                    json.dumps(model.metrics, sort_keys=True),
                    self.session_id,
                ),
            )
        return model

    def latest(self) -> ModelRecord | None:
        records = self.list(limit=1)
        return records[0] if records else None

    def list(self, limit: int | None = None) -> list[ModelRecord]:
        query = "SELECT * FROM models"
        parameters: tuple = ()
        if self.session_id is not None:
            query += " WHERE session_id = ?"
            parameters = (self.session_id,)
        query += " ORDER BY created_at DESC, rowid DESC"
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("Model list limit must be a positive integer")
            query += " LIMIT ?"
            parameters += (limit,)
        with self.database.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._from_row(row) for row in rows]

    def _from_row(self, row) -> ModelRecord:
        from datetime import datetime
        from pathlib import Path

        package = None
        if row["package_path"]:
            stored = Path(row["package_path"])
            # Single-workspace models have no session component on disk.
            scope = (row["session_id"],) if row["session_id"] and stored.parent.name != "models" else ()
            package = self.database.model_package_path(stored, *scope)
        return ModelRecord(
            id=str(row["id"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            state=ModelState(str(row["state"])),
            annotation_fingerprint=str(row["annotation_fingerprint"]),
            package_path=package,
            metrics=json.loads(str(row["metrics_json"])),
        )
