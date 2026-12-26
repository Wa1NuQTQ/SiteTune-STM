from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from sitetune_stm.data.repositories import IVSweepRepository, ScanRepository
from sitetune_stm.domain.experiment import ImageChangeOutcome, ResultOutcome
from sitetune_stm.domain.iv_sweep import IVSweepRecord, IVSweepStatus
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL
from sitetune_stm.science.iv_sweep import batch_statistics
from sitetune_stm.science.iv_review import aligned_after, needle_points


@dataclass(frozen=True)
class IVSweepView:
    sweep: IVSweepRecord
    before: np.ndarray | None
    after: np.ndarray | None
    aligned_after: np.ndarray | None = None
    coarse: np.ndarray | None = None
    scans: dict = field(default_factory=dict)
    needle_points: dict = field(default_factory=dict)
    archive: dict | None = None
    archive_error: str | None = None
    image_errors: dict = field(default_factory=dict)


def target_result(record: IVSweepRecord) -> str:
    """Classify the recorded target for map colors and the session denominator."""
    if record.start_attempted is False and record.status is not IVSweepStatus.RUNNING:
        return "skipped"
    if (record.status is not IVSweepStatus.COMPLETE or
            not record.before_scan_id or not record.after_scan_id):
        return "uncertain"
    if record.human_result is not None:
        if record.human_result in (ResultOutcome.TARGET_CHANGED, ResultOutcome.BOTH_CHANGED):
            return "changed"
        if record.human_result in (ResultOutcome.OTHER_CHANGED, ResultOutcome.UNCHANGED):
            return "unchanged"
        return "uncertain"
    comparison = record.comparison
    if comparison is None:
        return "uncertain"
    if comparison.target_change is not None:
        return comparison.target_change.value.lower()
    # Early records may localize a change only in the saved result description.
    if comparison.outcome is ImageChangeOutcome.UNCHANGED:
        return "unchanged"
    location = comparison.legacy_location
    if location in (ResultOutcome.TARGET_CHANGED, ResultOutcome.BOTH_CHANGED):
        return "changed"
    if location is ResultOutcome.OTHER_CHANGED:
        return "unchanged"
    return "uncertain"


class HistoryService:
    """Load I–V records, including partial traces retained after interruption."""

    def __init__(
        self, scans: ScanRepository, iv_sweeps: IVSweepRepository
    ) -> None:
        self.scans = scans
        self.iv_sweeps = iv_sweeps
        self._scan_paths = {}
        self._resolved_scan_paths = {}

    def record_label(self, record):
        case_label = (record.grid_context or {}).get("case_label")
        if case_label:
            return str(case_label)
        archive = getattr(self.iv_sweeps, "archive", None)
        return archive.label(record) if archive is not None else f"IV-{record.id[:8]}"

    def list(self) -> list[IVSweepRecord]:
        database = getattr(self.scans, "database", None)
        archive = getattr(self.iv_sweeps, "archive", None)
        self._resolved_scan_paths.clear()
        if database is not None and archive is not None:
            with database.connect() as connection:
                query, parameters = "SELECT id, zarr_path FROM scans", ()
                if self.scans.session_id is not None:
                    query += " WHERE session_id = ?"
                    parameters = (self.scans.session_id,)
                self._scan_paths = {row["id"]: row["zarr_path"]
                                    for row in connection.execute(query, parameters)}
        return self.iv_sweeps.list()

    def search_keywords(self, record) -> str:
        words = [record.id, record.batch_id, record.target_class_name, record.target_class_id,
                 record.coarse_scan_id, record.before_scan_id or "", record.after_scan_id or "",
                 record.fifth_scan_id or "", record.sixth_scan_id or "",
                 record.created_at.astimezone().isoformat(), record.error or "", record.stop_reason or ""]
        words.extend(str(value) for value in (record.grid_context or {}).values())
        archive = getattr(self.iv_sweeps, "archive", None)
        if archive is not None:
            for key in (record.coarse_scan_id, record.before_scan_id, record.after_scan_id,
                        record.fifth_scan_id, record.sixth_scan_id):
                stored = self._scan_paths.get(key)
                if stored:
                    if key not in self._resolved_scan_paths:
                        self._resolved_scan_paths[key] = str(archive.resolve_raw_path(stored))
                    words.extend((stored, self._resolved_scan_paths[key]))
            try:
                words.extend(str(path) for path in archive.paths(record).values())
            except ValueError:
                pass
        return " ".join(words)

    def view(
        self, sweep_id: str, channel: str = ANALYSIS_CHANNEL, *, repair_archive: bool = True,
    ) -> IVSweepView:
        sweep = self.iv_sweeps.get(sweep_id)
        if sweep is None:
            raise KeyError(sweep_id)
        archive, archive_error = None, None
        if getattr(self.iv_sweeps, "archive", None) is not None:
            try:
                archive = {"files": {key: str(path) for key, path in self.iv_sweeps.archive.paths(sweep).items()},
                           "database_path": str(self.iv_sweeps.database.path.resolve())}
                if repair_archive:
                    archive = self.iv_sweeps.archive.ensure(sweep)
                else:
                    # Browsing during acquisition reads the atomically committed
                    # manifest, without scheduling archive repairs on the GUI thread.
                    manifest = json.loads(Path(archive["files"]["record_json"]).read_text(encoding="utf-8"))
                    if not isinstance(manifest, dict) or manifest.get("iv_id") != sweep.id:
                        raise ValueError("Archive manifest and record differ")
                    archive = {**manifest, **archive}
            except (OSError, ValueError, KeyError) as error:
                archive_error = f"Incomplete archive. Database record preserved · {error}"
        scans, image_errors = {}, {}
        for name, key in (("Coarse", sweep.coarse_scan_id), ("Before", sweep.before_scan_id),
                          ("After", sweep.after_scan_id), ("Fifth", sweep.fifth_scan_id),
                          ("Sixth", sweep.sixth_scan_id)):
            try:
                scans[name] = self.scans.get(key) if key is not None else None
                if key is not None and scans[name] is None:
                    image_errors[name] = "Scan record missing"
                elif scans[name] is not None and channel not in scans[name].channels:
                    image_errors[name] = f"Channel {channel} was not saved"
            except (OSError, ValueError, KeyError) as error:
                scans[name] = None
                image_errors[name] = str(error)
        coarse = scans["Coarse"]
        if coarse is not None and (coarse.stability or {}).get("kind") == "stable_scan":
            scans["StableFinal"] = coarse
            reference_id = coarse.stability.get("previous_scan_id")
            try:
                scans["StableReference"] = self.scans.get(reference_id) if reference_id else None
                if scans["StableReference"] is None:
                    image_errors["StableReference"] = "No stability reference frame"
                elif channel not in scans["StableReference"].channels:
                    image_errors["StableReference"] = f"Channel {channel} was not saved"
            except (OSError, ValueError, KeyError) as error:
                scans["StableReference"] = None
                image_errors["StableReference"] = str(error)
        before_scan, after_scan = scans["Before"], scans["After"]
        before = (
            before_scan.channels.get(channel) if before_scan is not None else None
        )
        after = after_scan.channels.get(channel) if after_scan is not None else None
        return IVSweepView(
            sweep, before, after, aligned_after(sweep, before, after),
            coarse=scans["Coarse"].channels.get(channel) if scans["Coarse"] is not None else None,
            scans=scans, needle_points=needle_points(sweep, scans), archive=archive,
            archive_error=archive_error, image_errors=image_errors,
        )

    def review_candidate(
        self, sweep_id: str, voltage_v: float, *, include: bool
    ) -> None:
        self.iv_sweeps.review_candidate(
            sweep_id, voltage_v if include else None, include=include
        )

    def batch_statistics(self, batch_id: str) -> dict[str, float | int | None]:
        completed = [
            record
            for record in self.iv_sweeps.list(batch_id=batch_id)
            if record.status is IVSweepStatus.COMPLETE
        ]
        if not completed:
            return batch_statistics(())
        first = completed[0]
        comparable = [
            record for record in completed
            if record.target_class_id == first.target_class_id
            and record.config == first.config
        ]
        return batch_statistics(comparable)

    def confirm_result(self, sweep_id: str, outcome: ResultOutcome) -> IVSweepRecord:
        return self.iv_sweeps.save_human_result(sweep_id, ResultOutcome(outcome))

    def acknowledge_review(self, sweep_id: str) -> IVSweepRecord:
        return self.iv_sweeps.acknowledge_review(sweep_id)
