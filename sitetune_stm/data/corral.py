"""Session-owned corral plans and the ordered evidence for each manipulation."""
from datetime import datetime, timezone
import json
from uuid import uuid4

import psutil

from sitetune_stm.data.database import Database


def _now():
    return datetime.now(timezone.utc).isoformat()


class CorralStore:
    def __init__(self, database: Database, session_id: str):
        self.database = database
        self.session_id = session_id
        database.initialize()

    def create(self, plan: dict) -> str:
        run_id = uuid4().hex
        with self.database.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_new_source(db, plan["source_id"])
            db.execute("INSERT INTO corral_runs VALUES (?, ?, ?, ?, ?)",
                       (run_id, self.session_id, _now(), "planned",
                        json.dumps(plan, ensure_ascii=False, allow_nan=False)))
        return run_id

    def _require_new_source(self, db, source_id):
        used = db.execute("SELECT 1 FROM corral_runs WHERE session_id=? AND state!='planned' "
                          "AND json_extract(plan_json, '$.source_id')=? LIMIT 1",
                          (self.session_id, source_id)).fetchone()
        if used:
            raise ValueError("This assembly scan has already been used. Rescan before planning.")

    @staticmethod
    def _require_idle(db):
        active = db.execute("SELECT id, session_id FROM corral_runs WHERE state IN ('running','hardware_uncertain') "
                            "ORDER BY created_at LIMIT 1").fetchone()
        if active:
            raise RuntimeError(f"Corral run {active['id'][:8]} is still open. Check the instrument in the original session under Run history.")

    def assert_idle(self):
        with self.database.connect() as db:
            self._require_idle(db)

    def assert_coordinate_current(self, scanned_at: datetime):
        with self.database.connect() as db:
            reset = db.execute("SELECT checked_at FROM corral_coordinate_reset WHERE id=1").fetchone()
        if reset and scanned_at <= datetime.fromisoformat(reset[0]):
            raise ValueError("Instrument state verified. Acquire a new overview.")

    def used_clean_sites(self, coordinate_id: str) -> tuple[tuple[float, float], ...]:
        # Retain previously issued coordinates on reconnect within the same session.
        with self.database.connect() as db:
            rows = db.execute(
                """SELECT DISTINCT json_extract(e.event_json, '$.xy_m')
                   FROM corral_events e JOIN corral_runs r ON r.id=e.run_id
                   WHERE json_extract(e.event_json, '$.stage')='clean'
                     AND json_array_length(e.event_json, '$.xy_m')=2
                     AND (r.session_id=? OR json_extract(r.plan_json, '$.coordinate_id')=?)
                   UNION
                   SELECT json_extract(evidence_json, '$.xy_m') FROM tip_recovery_events
                   WHERE json_extract(evidence_json, '$.method')='bare_gold'
                     AND json_array_length(evidence_json, '$.xy_m')=2
                     AND (session_id=? OR json_extract(evidence_json, '$.coordinate_id')=?)""",
                (self.session_id, coordinate_id, self.session_id, coordinate_id),
            )
            return tuple(tuple(json.loads(row[0])) for row in rows)

    def claim(self, run_id: str):
        """One process may start a plan once. A crash leaves the claim visible."""
        proc = psutil.Process()
        with self.database.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_idle(db)
            if db.execute("SELECT 1 FROM tip_recovery_events WHERE state IN ('pending','executing','unknown') LIMIT 1").fetchone():
                raise RuntimeError("Resolve the previous tip operation before starting construction")
            source = db.execute("SELECT json_extract(plan_json, '$.source_id') FROM corral_runs "
                                "WHERE id=? AND session_id=? AND state='planned'", (run_id, self.session_id)).fetchone()
            if source is None:
                raise ValueError("Only unexecuted plans from this session can start.")
            self._require_new_source(db, source[0])
            db.execute("UPDATE corral_runs SET state='running' WHERE id=?", (run_id,))
            start = {"at": _now(), "stage": "start", "pid": proc.pid, "process_created": proc.create_time()}
            db.execute("INSERT INTO corral_events(run_id,event_json) VALUES (?,?)", (run_id, json.dumps(start)))

    def acknowledge(self, run_id: str, *, operator_confirmed: bool):
        if operator_confirmed is not True:
            raise PermissionError("Verify feedback, setpoints and tip condition on the instrument.")
        run = self.get(run_id)
        if run["state"] not in {"running", "hardware_uncertain"}:
            raise ValueError("This run does not require manual release.")
        if run["state"] == "running":
            start = next(e for e in run["events"] if e.get("stage") == "start")
            try:
                if abs(psutil.Process(start["pid"]).create_time() - start["process_created"]) < .01:
                    raise ValueError("The run is still active. Stop it on the experiment page first.")
            except psutil.NoSuchProcess:
                pass
        at = _now()
        with self.database.connect() as db:
            if db.execute("UPDATE corral_runs SET state='closed' WHERE id=? AND session_id=? AND state=?",
                          (run_id, self.session_id, run["state"])).rowcount != 1:
                raise ValueError("Run state changed. Refresh the records.")
            db.execute("INSERT INTO corral_events(run_id,event_json) VALUES (?,?)",
                       (run_id, json.dumps({"at": at, "stage": "operator_checked"})))
            # The coarse position may have changed on the instrument during recovery.
            # It stays invalid even if the session that required recovery is deleted.
            db.execute("INSERT OR REPLACE INTO corral_coordinate_reset VALUES (1,?)", (at,))

    def update(self, run_id: str, state: str, event: dict, *, expected_state: str | None = None):
        """Commit the step and its evidence together, before any dependent device action."""
        with self.database.connect() as db:
            query = "UPDATE corral_runs SET state=? WHERE id=? AND session_id=?"
            values = [state, run_id, self.session_id]
            if expected_state is not None:
                query += " AND state=?"
                values.append(expected_state)
            if db.execute(query, values).rowcount != 1:
                raise ValueError("Run belongs to another session or this step already ran.")
            db.execute("INSERT INTO corral_events(run_id,event_json) VALUES (?,?)",
                       (run_id, json.dumps({"at": _now(), **event}, ensure_ascii=False, allow_nan=False)))

    def get(self, run_id: str) -> dict:
        with self.database.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT id, created_at, state, plan_json FROM corral_runs WHERE id=? AND session_id=?",
                             (run_id, self.session_id)).fetchone()
            if row is None:
                raise KeyError(run_id)
            events = [json.loads(item[0]) for item in db.execute(
                "SELECT event_json FROM corral_events WHERE run_id=? ORDER BY number", (run_id,))]
        return {"id": row["id"], "created_at": row["created_at"], "state": row["state"],
                "plan": json.loads(row["plan_json"]), "events": events}

    def list(self) -> list[dict]:
        """Small index for the history selector. Load the selected run's images and events on demand."""
        with self.database.connect() as db:
            rows = db.execute(
                """SELECT id, created_at, state,
                          json_extract(plan_json, '$.source_id') AS source_id,
                          json_extract(plan_json, '$.overview_id') AS overview_id,
                          json_extract(plan_json, '$.cell_id') AS cell_id
                   FROM corral_runs WHERE session_id=? ORDER BY created_at DESC, id DESC""",
                (self.session_id,),
            )
            return [dict(row) for row in rows]
