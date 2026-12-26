from __future__ import annotations

import json
from datetime import datetime, timezone

from sitetune_stm.domain.experiment import ResultOutcome
from sitetune_stm.domain.iv_sweep import CandidateReview, IVSweepRecord, IVSweepStatus
from sitetune_stm.domain.values import finite_float
from sitetune_stm.data.iv_archive import IVArchive
from .base import ScopedRepository
from .iv_codec import _iv_sweep_from_row, _iv_sweep_values


class IVSweepRepository(ScopedRepository):

    def __init__(self, database, session_scope=None):
        super().__init__(database, session_scope)
        self.archive = IVArchive(database)

    def _archive_record(self, record):
        try:
            self.archive.save(record)
        except Exception as error:
            raise OSError(f"Saved database record {record.id} but the file archive failed · {error}") from error

    def save(self, record: IVSweepRecord) -> IVSweepRecord:
        session_id = self.session_id
        values = _iv_sweep_values(record, session_id)
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            tile = record.grid_context or {}
            reserved = record.start_attempted is not False or record.status is IVSweepStatus.RUNNING
            if tile.get("map_acquisition_id") and tile.get("tile_id") and reserved:
                # BEGIN IMMEDIATE serializes the unresolved pre-Start checkpoint across processes.
                duplicate = connection.execute("""
                    SELECT id FROM iv_sweeps WHERE session_id IS ? AND id != ?
                      AND json_extract(evidence_json, '$.measurement.grid_context.map_acquisition_id') = ?
                      AND json_extract(evidence_json, '$.measurement.grid_context.tile_id') = ?
                      AND (status = 'running' OR
                           json_extract(evidence_json, '$.measurement.start_attempted') IS NOT 0)
                    LIMIT 1""", (session_id, record.id, tile["map_acquisition_id"], tile["tile_id"])).fetchone()
                if duplicate:
                    raise ValueError("Bias was already applied or Start is unconfirmed. This cell cannot run again.")
            saved = connection.execute("SELECT * FROM iv_sweeps WHERE id = ?", (record.id,)).fetchone()
            if saved is not None and saved["session_id"] != session_id:
                raise KeyError(f"I–V record {record.id!r} belongs to another session")
            if saved is not None:
                evidence = json.loads(values["evidence_json"])
                stored_values = _iv_sweep_values(_iv_sweep_from_row(saved), session_id)
                stored = json.loads(stored_values["evidence_json"])
                # Late saves must keep a person's review of the same evidence.
                # A new comparison or new frames require a fresh review.
                ignored = {"human_result", "candidate_review", "reviewed_voltage_v", "evidence_json"}
                compared_fields = values.keys() - ignored
                reviewed_at = stored["measurement"].pop("reviewed_at", None)
                evidence["measurement"].pop("reviewed_at", None)
                same_evidence = (all(stored_values[key] == values[key] for key in compared_fields)
                                 and stored == evidence)
                values["human_result"] = saved["human_result"] if same_evidence else None
                if same_evidence:
                    values["candidate_review"] = saved["candidate_review"]
                    values["reviewed_voltage_v"] = saved["reviewed_voltage_v"]
                evidence["measurement"]["reviewed_at"] = (
                    reviewed_at if same_evidence else None
                )
                values["evidence_json"] = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
            if session_id is not None:
                for scan_id in dict.fromkeys(
                    value
                    for value in (
                        record.coarse_scan_id,
                        record.before_scan_id,
                        record.after_scan_id,
                        record.fifth_scan_id,
                        record.sixth_scan_id,
                        *(attempt["scan_id"] for attempt in record.post_scan_attempts),
                    )
                    if value is not None
                ):
                    scan = connection.execute(
                        "SELECT session_id FROM scans WHERE id = ?", (scan_id,)
                    ).fetchone()
                    if scan is None or scan["session_id"] != session_id:
                        raise KeyError(
                            f"Scan {scan_id!r} does not belong to the selected session"
                        )
            cursor = connection.execute(
                """
                INSERT INTO iv_sweeps (
                    id, batch_id, target_order, target_index, created_at,
                    coarse_scan_id, before_scan_id, after_scan_id,
                    target_class_id, target_class_name, detection_confidence,
                    classification_confidence, target_bbox_json, local_bbox_json,
                    selected_u, selected_v, physical_x, physical_y, config_json,
                    points_json, candidate_voltage_v, candidate_score,
                    candidate_review, reviewed_voltage_v, status, error,
                    ai_result, human_result, evidence_json, session_id
                ) VALUES (
                    :id, :batch_id, :target_order, :target_index, :created_at,
                    :coarse_scan_id, :before_scan_id, :after_scan_id,
                    :target_class_id, :target_class_name, :detection_confidence,
                    :classification_confidence, :target_bbox_json, :local_bbox_json,
                    :selected_u, :selected_v, :physical_x, :physical_y, :config_json,
                    :points_json, :candidate_voltage_v, :candidate_score,
                    :candidate_review, :reviewed_voltage_v, :status, :error,
                    :ai_result, :human_result, :evidence_json, :session_id
                ) ON CONFLICT(id) DO UPDATE SET
                    before_scan_id=excluded.before_scan_id,
                    after_scan_id=excluded.after_scan_id,
                    local_bbox_json=excluded.local_bbox_json,
                    selected_u=excluded.selected_u, selected_v=excluded.selected_v,
                    physical_x=excluded.physical_x, physical_y=excluded.physical_y,
                    points_json=excluded.points_json,
                    candidate_voltage_v=excluded.candidate_voltage_v,
                    candidate_score=excluded.candidate_score,
                    candidate_review=excluded.candidate_review,
                    reviewed_voltage_v=excluded.reviewed_voltage_v,
                    status=excluded.status, error=excluded.error,
                    ai_result=excluded.ai_result, human_result=excluded.human_result,
                    evidence_json=excluded.evidence_json
                WHERE iv_sweeps.session_id IS excluded.session_id
                """,
                values,
            )
            if cursor.rowcount != 1:
                raise KeyError(
                    f"I–V record {record.id!r} belongs to another session"
                )
            tile = record.grid_context or {}
            reserved = record.start_attempted is not False or record.status is IVSweepStatus.RUNNING
            if tile.get("map_acquisition_id") and tile.get("tile_id") and reserved:
                # BEGIN IMMEDIATE serializes the unresolved pre-Start checkpoint across processes.
                duplicate = connection.execute("""
                    SELECT id FROM iv_sweeps WHERE session_id IS ? AND id != ?
                      AND json_extract(evidence_json, '$.measurement.grid_context.map_acquisition_id') = ?
                      AND json_extract(evidence_json, '$.measurement.grid_context.tile_id') = ?
                      AND (status = 'running' OR
                           json_extract(evidence_json, '$.measurement.start_attempted') IS NOT 0)
                    LIMIT 1""", (session_id, record.id, tile["map_acquisition_id"], tile["tile_id"])).fetchone()
                if duplicate:
                    raise ValueError("Bias was already applied or Start is unconfirmed. This cell cannot run again.")
            saved = connection.execute("SELECT * FROM iv_sweeps WHERE id = ?", (record.id,)).fetchone()
            record = _iv_sweep_from_row(saved)
        self._archive_record(record)
        return record

    def get(self, sweep_id: str) -> IVSweepRecord | None:
        query = "SELECT * FROM iv_sweeps WHERE id = ?"
        parameters: tuple = (sweep_id,)
        if self.session_id is not None:
            query += " AND session_id = ?"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        return None if row is None else _iv_sweep_from_row(row)

    def list(self, batch_id: str | None = None) -> list[IVSweepRecord]:
        clauses = []
        parameters: tuple = ()
        if self.session_id is not None:
            clauses.append("session_id = ?")
            parameters += (self.session_id,)
        if batch_id is not None:
            clauses.append("batch_id = ?")
            parameters += (batch_id,)
        query = "SELECT * FROM iv_sweeps"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC, target_order"
        with self.database.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [_iv_sweep_from_row(row) for row in rows]

    def _completed_record(self, sweep_id: str) -> IVSweepRecord:
        record = self.get(sweep_id)
        if record is None:
            raise KeyError(sweep_id)
        if record.status is not IVSweepStatus.COMPLETE:
            raise ValueError("Only completed I–V measurements can be modified")
        return record

    def review_candidate(
        self, sweep_id: str, voltage_v: float | None, *, include: bool
    ) -> None:
        if not isinstance(include, bool):
            raise ValueError("include must be a boolean")
        record = self._completed_record(sweep_id)
        if include and voltage_v is None:
            raise ValueError("A candidate voltage is required to include this target")
        if include:
            voltage_v = finite_float(voltage_v, "Candidate voltage")
            if record.config is None:
                raise ValueError("The original curve has no verifiable sampling range")
            if not record.config.v_min <= voltage_v <= record.config.v_max:
                raise ValueError(
                    "Reviewed candidate voltage must be within the measured I–V range"
                )
        review = (
            CandidateReview.INCLUDED.value
            if include
            else CandidateReview.EXCLUDED.value
        )
        query = """UPDATE iv_sweeps SET candidate_review = ?, reviewed_voltage_v = ?
                   WHERE id = ? AND status = 'complete'"""
        parameters: tuple = (review, voltage_v if include else None, sweep_id)
        if self.session_id is not None:
            query += " AND session_id = ?"
            parameters += (self.session_id,)
        with self.database.connect() as connection:
            cursor = connection.execute(query, parameters)
            if cursor.rowcount != 1:
                raise ValueError("Only completed I–V measurements can be reviewed")
        self._archive_record(self._completed_record(sweep_id))

    def save_human_result(self, sweep_id: str, outcome: ResultOutcome | str) -> IVSweepRecord:
        return self._save_review(sweep_id, ResultOutcome(outcome))

    def acknowledge_review(self, sweep_id: str) -> IVSweepRecord:
        """Acknowledge a failed acquisition without inventing an image result."""
        return self._save_review(sweep_id, None)

    def _save_review(self, sweep_id: str, outcome: ResultOutcome | None) -> IVSweepRecord:
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            query, parameters = "SELECT * FROM iv_sweeps WHERE id = ?", (sweep_id,)
            if self.session_id is not None:
                query += " AND session_id = ?"
                parameters += (self.session_id,)
            row = connection.execute(query, parameters).fetchone()
            if row is None:
                raise KeyError(sweep_id)
            expected = IVSweepStatus.COMPLETE if outcome is not None else IVSweepStatus.FAILED
            if row["status"] != expected.value:
                raise ValueError("Only complete sweeps can be reviewed. Acknowledge failed runs separately.")
            evidence = json.loads(row["evidence_json"])
            evidence.setdefault("measurement", {})["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            connection.execute(
                "UPDATE iv_sweeps SET human_result = ?, evidence_json = ? WHERE id = ?",
                (outcome.value if outcome is not None else row["human_result"],
                 json.dumps(evidence, ensure_ascii=False, allow_nan=False), sweep_id),
            )
            record = _iv_sweep_from_row(connection.execute(
                "SELECT * FROM iv_sweeps WHERE id = ?", (sweep_id,)
            ).fetchone())
        self._archive_record(record)
        return record
