"""Reserve a bare-gold site and journal an I–V recovery before any device write."""
from __future__ import annotations

from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from uuid import uuid4

from sitetune_stm.data.corral import CorralStore
from sitetune_stm.device.controller import TipShaperExecutionUnknown
from sitetune_stm.domain.scan import Scan
from sitetune_stm.domain.serialization import diagnostic_value
from sitetune_stm.domain.tip_recovery import CleanRecipe
from sitetune_stm.domain.workpoint import Workpoint, imaging_readback
from sitetune_stm.science.corral_surface import CLEAN_SITE_POLICY, CorralCleanSites
from sitetune_stm.services.frame_quality import persistent_tip_problem
from sitetune_stm.services.scan_service import ScanService
from sitetune_stm.services.tip_contact import TipContact


_TERMINAL_STATES = ("verified", "failed", "cancelled")


class TipRecoveryService:
    """A treatment invalidates the old tip reference even if verification fails."""

    def __init__(self, scan_service: ScanService) -> None:
        self.scan_service = scan_service
        self.nanonis_service = scan_service.nanonis_service
        self.repository = scan_service.repository

    def assert_ready(self) -> None:
        """Check the whole database, not only the currently selected session."""
        with self.repository.database.connect() as connection:
            row = connection.execute(
                "SELECT id, state FROM tip_recovery_events "
                "WHERE state NOT IN (?, ?, ?) ORDER BY created_at LIMIT 1",
                _TERMINAL_STATES,
            ).fetchone()
        if row is not None:
            raise RuntimeError(
                f"Tip recovery {row['id']} unverified ({row['state']}). "
                "Check the instrument. Automated cleaning and manipulation are blocked."
            )
        unknown = self.nanonis_service.tip_shaper_unknown
        if unknown is not None:
            raise TipShaperExecutionUnknown("Tip operation end state unverified", unknown)

    def recover(self, recipe: CleanRecipe, pair: tuple[Scan, Scan], overview: Scan, *,
                protected, authorize, cancel_event, trigger, progress=None):
        self.assert_ready()
        self._check_cancel(cancel_event)
        if type(recipe) is not CleanRecipe or len(pair) != 2 or not persistent_tip_problem(*pair):
            raise PermissionError("Two consecutive faulty frames or cleaning authorization missing")
        last = pair[-1]
        coordinate = self.nanonis_service.corral_coordinate_id
        ctx = (overview.grid_context or {}) if overview is not None else {}
        if (not coordinate or ctx.get("coordinate_id") != coordinate or ctx.get("device_source") != "nanonis"
                or ctx.get("sample_map_kind") != "overview" or not ctx.get("overview_started_at")
                or (overview.stability or {}).get("adopted") is not True
                or (overview.preparation or {}).get("frame_quality")
                or any((frame.grid_context or {}).get("coordinate_id") != coordinate for frame in pair)):
            raise ValueError("No valid bare gold overview for this connection. Stop and rescan the overview.")
        session_id = self.repository.session_id
        store = CorralStore(self.repository.database, session_id)
        started = datetime.fromisoformat(ctx["overview_started_at"])
        store.assert_coordinate_current(started)
        for frame in (overview, *pair):
            if self.repository.get(frame.id) is None:
                raise ValueError("Overview or rescan outside this session. Cleaning blocked.")
        sites = CorralCleanSites(overview, last.config, store.used_clean_sites(coordinate))
        for config in protected:
            sites.exclude_scan_field(config)
        xy = sites.next_site()
        if xy is None:
            raise ValueError("No unused bare gold site satisfies the spacing. Acquire a larger overview.")
        workpoint = imaging_readback(last.workpoint)
        imaging = Workpoint(workpoint["bias_v"], workpoint["setpoint_a"])
        if not workpoint.get("z_feedback") or not imaging.resolved:
            raise ValueError("Cannot verify imaging setpoints in the original area")
        evidence = {"id": uuid4().hex, "created_at": self._now(), "method": "bare_gold",
                    "session_id": session_id, "coordinate_id": coordinate,
                    "overview_id": overview.id, "xy_m": list(xy), "plan": asdict(recipe),
                    "clean_site_policy": CLEAN_SITE_POLICY, "minimum_spacing_m": sites.current_spacing_m,
                    "workpoint": asdict(imaging), "trigger": deepcopy(trigger)}
        self._approve(authorize, "clean_on_gold", {"recipe": recipe, "overview": overview.config,
            "overview_id": overview.id, "x_m": xy[0], "y_m": xy[1]}, cancel_event)
        self._begin(evidence)
        in_contact = False
        try:
            if progress:
                progress(f"Bare gold cleaning · X {xy[0]*1e9:.2f} nm · Y {xy[1]*1e9:.2f} nm")
            store.assert_coordinate_current(started)
            if coordinate != self.nanonis_service.corral_coordinate_id or session_id != self.repository.session_id:
                raise ValueError("Session or coordinates changed before cleaning")
            contact = TipContact(self.nanonis_service)
            state = contact.ready(last, imaging)
            self._check_cancel(cancel_event)
            self._write(evidence, "executing")
            in_contact = True
            response = contact.perform(xy, recipe.clean_pm, recipe, imaging, state, cancel_event, cleaning=True)
            in_contact = False
            evidence["readback"] = response
            self.scan_service.tip_epoch = evidence["tip_epoch"] = evidence["id"]
            if response["depth_confirmed"] is not True:
                raise ValueError("Cleaning height unconfirmed. Feedback restored. Run paused.")
            self._write(evidence, "verified")
            return evidence
        except Exception as error:
            if in_contact and not (getattr(error, "restored_after_contact", None)
                                   or getattr(error, "restored_before_approach", None)):
                state = "unknown"
                self.nanonis_service.restore_tip_shaper_unknown(evidence)
            else:
                state = "cancelled" if isinstance(error, CancelledError) else "failed"
            self._record_failure(evidence, state, error)
            raise

    @staticmethod
    def _approve(authorize, action, payload, cancel_event) -> None:
        TipRecoveryService._check_cancel(cancel_event)
        if authorize(action, deepcopy(payload)) is not True:
            raise PermissionError(f"Unauthorized tip recovery action · {action}")
        TipRecoveryService._check_cancel(cancel_event)

    @staticmethod
    def _check_cancel(cancel_event) -> None:
        if cancel_event.is_set():
            raise CancelledError("Bare gold cleaning canceled")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _json(evidence) -> str:
        return json.dumps(diagnostic_value(evidence), ensure_ascii=False, allow_nan=False)

    def _begin(self, evidence) -> None:
        with self.repository.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            CorralStore._require_idle(connection)
            pending = connection.execute(
                "SELECT id FROM tip_recovery_events WHERE state NOT IN (?, ?, ?) LIMIT 1",
                _TERMINAL_STATES,
            ).fetchone()
            if pending is not None:
                raise RuntimeError(f"Recovery record {pending['id']} unverified. No new recovery started.")
            evidence["state"] = "pending"
            connection.execute(
                "INSERT INTO tip_recovery_events(id, session_id, created_at, state, evidence_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (evidence["id"], evidence["session_id"], evidence["created_at"],
                 "pending", self._json(evidence)),
            )

    def _write(self, evidence, state) -> None:
        evidence["state"] = state
        evidence["updated_at"] = self._now()
        with self.repository.database.connect() as connection:
            cursor = connection.execute(
                "UPDATE tip_recovery_events SET state = ?, evidence_json = ? WHERE id = ?",
                (state, self._json(evidence), evidence["id"]),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("Recovery record lost. Further actions stopped.")

    def _record_failure(self, evidence, state, error) -> None:
        evidence["error"] = f"{type(error).__name__}: {error}"
        evidence["finished_at"] = self._now()
        error.tip_recovery_event_id = evidence["id"]
        try:
            self._write(evidence, state)
        except Exception as journal_error:
            # Keep the original failure and leave the earlier pending/executing
            # row blocking. A journal error must never permit a retry.
            error.add_note(f"Cannot update recovery record {type(journal_error).__name__} · {journal_error}")
            self.nanonis_service.restore_tip_shaper_unknown({
                "id": evidence["id"], "state": "unknown", "error": evidence["error"],
                "journal_error": f"{type(journal_error).__name__}: {journal_error}",
            })
        error.tip_recovery_evidence = deepcopy(evidence)
