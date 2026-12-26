"""Portable per-sweep files and a daily index, backed by committed SQLite data."""
from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
from io import StringIO
import json
import hashlib
from pathlib import Path
import re
import shutil
from threading import RLock
from uuid import uuid4

from sitetune_stm.data.scan_store import ScanStore
from sitetune_stm.data.previews import current_curve_preview, current_scan_preview, curve_svg, write_scan_preview
from sitetune_stm.domain.serialization import diagnostic_value
from sitetune_stm.science.iv_review import aligned_after, alignment_transform, needle_points
from sitetune_stm.science.leveling import HEIGHT_DISPLAY_STYLE


class IVArchive:
    """Write only after acquisition has returned; never on the Stop watcher."""

    _lock = RLock()

    INDEX_COLUMNS = (
        "record_time", "session_name", "batch_id", "position_number", "target_number", "iv_id",
        "coarse_scan_id", "before_scan_id", "after_scan_id", "workflow_status", "iv_status",
        "stop_reason", "integrated_points", "live_points", "candidate_voltage_v", "start_attempted", "error",
        "ai_outcome", "human_result", "review_status", "review_reasons", "reviewed_at", "needle_u_px", "needle_v_px",
        "needle_x_m", "needle_y_m", "iv_csv", "live_csv", "record_json",
        "coarse_raw", "before_raw", "after_raw", "coarse_png", "before_png", "after_png", "changes_png",
        "scan_bias_v", "scan_setpoint_a", "manipulation_bias_v", "manipulation_setpoint_a",
        "rescan_bias_v", "rescan_setpoint_a",
        "grid_cell_number", "grid_cell_name", "grid_center_x_m", "grid_center_y_m", "grid_index_csv",
        "fifth_scan_id", "sixth_scan_id", "fifth_raw", "sixth_raw", "fifth_png", "sixth_png",
        "manipulation_number", "manipulation_folder", "iv_svg",
    )

    def __init__(self, database):
        self.database = database
        self.root = database.path.resolve().parent / "records"

    @staticmethod
    def _identifier(value):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
            raise ValueError("Invalid characters in archive ID")
        return value

    def _entry(self, record, *, create=False):
        self._identifier(record.id)
        self._identifier(record.batch_id)
        with self.database.connect() as connection:
            if create:
                connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT number, relative_folder FROM iv_archive_entries WHERE iv_id = ?", (record.id,)
            ).fetchone()
            if row is None and create:
                cursor = connection.execute(
                    "INSERT INTO iv_archive_entries(iv_id, relative_folder) VALUES (?, ?)",
                    (record.id, "pending-" + record.id))
                number = cursor.lastrowid
                day = record.created_at.astimezone().strftime("%Y-%m-%d")
                folder = f"{day}/{self._parameter_name(record)}_{number:04d}"
                if (self.root / folder).exists():
                    raise FileExistsError(f"Run folder already exists. Preserved {self.root / folder}")
                connection.execute("UPDATE iv_archive_entries SET relative_folder = ? WHERE iv_id = ?",
                                   (folder, record.id))
                return {"number": number, "relative_folder": folder}
        if row is not None:
            folder = (self.root / row["relative_folder"]).resolve()
            if not folder.is_relative_to(self.root.resolve()) or folder == self.root.resolve():
                raise ValueError("Run folder outside the archive")
            return dict(row)
        return None

    @staticmethod
    def _parameter_name(record):
        config = record.config
        if config is None:
            return "PPT-IV"
        parts = [f"IV{config.v_min:.6g}-{config.v_max:.6g}V", f"N{len(config.voltages)}"]
        workpoints = record.stage_workpoints or {}
        state = (workpoints.get("plan") or {}).get("manipulation") or {}
        if not state:
            evidence = workpoints.get("manipulation") or {}
            state = evidence.get("requested") or evidence.get("after") or {}
        if state.get("bias_v") is not None:
            parts.append(f"U{state['bias_v']:.6g}V")
        if state.get("setpoint_a") is not None:
            parts.append(f"I{state['setpoint_a']*1e12:.6g}pA")
        if hasattr(config, "integration_time"):
            parts.extend((f"S{config.settling_time*1000:.6g}ms", f"T{config.integration_time*1000:.6g}ms"))
        return "_".join(parts)

    def label(self, record):
        entry = self._entry(record)
        return f"Run {entry['number']:04d}" if entry else f"IV-{record.id[:8]}"

    @staticmethod
    def _scan_roles(record):
        return {
            "Coarse": record.coarse_scan_id,
            "Before": record.before_scan_id,
            "After": record.after_scan_id,
            "Fifth": record.fifth_scan_id,
            "Sixth": record.sixth_scan_id,
        }

    def _preparation_ids(self, entry, scan):
        if scan is not None and scan.preparation:
            ids = list(scan.preparation.get("frame_ids", ()))
            if len(ids) <= 6 and len(set(ids)) == len(ids) and ids and ids[-1] == scan.id:
                return [self._identifier(key) for key in ids]
        path = self.root / entry["relative_folder"] / "record.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict):
                return [self._identifier(frame["id"]) for frame in manifest.get("preparation_scans", ())]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return []

    def paths(self, record):
        entry = self._entry(record)
        if entry is None:
            return self._legacy_paths(record)
        coarse, _, _ = self._scan(record.coarse_scan_id)
        return self._numbered_paths(record, entry, self._preparation_ids(entry, coarse))

    def _numbered_paths(self, record, entry, preparation_ids):
        folder = self.root / entry["relative_folder"]
        paths = {"folder": folder, "iv_csv": folder / "IV.csv", "live_csv": folder / "IV_live.csv",
                 "iv_svg": folder / "IV.svg", "record_json": folder / "record.json",
                 "diagnostic": folder / "diagnostics.jsonl", "index_csv": folder.parent / "index.csv"}
        for index in range(1, len(preparation_ids) + 1):
            name = f"scan_{index:02d}"
            paths[name + "_png"] = folder / f"{name}.png"
            paths[name + "_raw"] = folder / "raw" / f"{name}.zarr"
        for index, attempt in enumerate(record.post_scan_attempts, 1):
            self._identifier(attempt["scan_id"])
            name = f"rescan_{index:02d}"
            paths[name + "_png"] = folder / f"{name}.png"
            paths[name + "_raw"] = folder / "raw" / f"{name}.zarr"
        for role, key in self._scan_roles(record).items():
            if key is not None:
                self._identifier(key)
                name = f"scan_{preparation_ids.index(key)+1:02d}" if key in preparation_ids else {
                    "Coarse": "overview", "Before": "before", "After": "rescan",
                    "Fifth": "scan_05", "Sixth": "scan_06"}[role]
                if role == "After" and record.post_scan_attempts:
                    name = f"rescan_{len(record.post_scan_attempts):02d}"
                paths[role + "_png"] = folder / f"{name}.png"
                paths[role + "_raw"] = folder / "raw" / f"{name}.zarr"
        if record.after_scan_id is not None and alignment_transform(record.comparison) is not None:
            paths["Changes_png"] = folder / "changes.png"
        return paths

    def _legacy_paths(self, record):
        batch = self._identifier(record.batch_id)
        key = self._identifier(record.id)
        day = record.created_at.astimezone().strftime("%Y-%m-%d")
        folder = self.root / day / batch
        paths = {"iv_csv": folder / f"iv_{key}.csv", "live_csv": folder / f"iv_{key}_live.csv",
                 "record_json": folder / f"record_{key}.json", "index_csv": folder.parent / "index.csv"}
        for role, scan_id in self._scan_roles(record).items():
            if scan_id is not None:
                scan_id = self._identifier(scan_id)
                filename = f"scan_{scan_id}.png" if role == "Coarse" else f"iv_{key}_{role.lower()}_{scan_id}.png"
                paths[role + "_png"] = folder / filename
        if record.after_scan_id is not None and alignment_transform(record.comparison) is not None:
            paths["Changes_png"] = folder / f"iv_{key}_aligned_{self._identifier(record.after_scan_id)}.png"
        return paths

    def _raw_candidates(self, stored):
        path = Path(stored)
        base = self.database.path.resolve().parent
        candidates = [path] if path.is_absolute() else [base.parent / path, base / path, path]
        if path.suffix.lower() == ".zarr" and path.parent.name.lower() == "scans":
            # Standard experiment stores travel with the DB, even when the recipient
            # renames the data folder. An explicit external store remains authoritative.
            source_dir = path.parent.parent.name.lower()
            if source_dir in {"data", base.name.lower()} or len(path.parts) == 2:
                candidates.insert(0, base / "scans" / path.name)
            elif path.is_absolute() and not path.exists():
                # An installation may also have used a custom data directory.
                candidates.append(base / "scans" / path.name)
        return tuple(dict.fromkeys(candidate.resolve() for candidate in candidates))

    def resolve_raw_path(self, stored):
        candidates = self._raw_candidates(stored)
        if Path(stored).suffix.lower() == ".zarr":
            return next((p for p in candidates if self._current_raw(p, p.stem)), candidates[0])
        return next((p for p in candidates if p.exists()), candidates[0])

    def grid_paths(self, batch_id, started_at):
        day = datetime.fromisoformat(started_at).astimezone().strftime("%Y-%m-%d")
        folder = self.root / day / self._identifier(batch_id)
        return {"grid_json": folder / "grid.json", "grid_index_csv": folder / "grid_index.csv"}

    def save_grid(self, batch_id, started_at, cells, *, scan=None, geometry=None):
        """Journal every planned cell, including scans with no detected targets."""
        with self._lock:
            paths = self.grid_paths(batch_id, started_at)
            if scan is not None:
                preview = paths["grid_json"].parent / f"scan_{self._identifier(scan.id)}.png"
                if not current_scan_preview(preview):
                    role = "Stable adopted frame" if (scan.stability or {}).get("adopted") else "Stability attempt"
                    if (scan.preparation or {}).get("kind") != "stable_scan":
                        role = {2: "Precheck", 6: "Sixth"}.get((scan.preparation or {}).get("frame_number"), "Coarse")
                    write_scan_preview(preview, scan.channels["Z"], role, scan.id, None)
                fifth_id = (scan.preparation or {}).get("fifth_scan_id")
                if fifth_id is not None:
                    fifth, _, error = self._scan(fifth_id)
                    if fifth is None:
                        raise OSError(f"Cannot read fifth scan {fifth_id} · {error}")
                    preview = paths["grid_json"].parent / f"scan_{self._identifier(fifth_id)}.png"
                    if not current_scan_preview(preview):
                        write_scan_preview(preview, fifth.channels["Z"], "Fifth", fifth_id, None)
            columns = ("position_number", "cell_number", "cell_name", "center_x_m", "center_y_m",
                       "size_x_m", "size_y_m", "status", "started_at", "finished_at", "scan_id",
                       "raw_path", "preview_path", "fifth_scan_id", "fifth_raw_path", "fifth_preview_path",
                       "scan_passes", "preliminary_scan_id", "preliminary_target_count",
                       "target_count", "iv_ids", "iv_csv_paths", "error")
            stream = StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for cell in cells:
                row = {name: cell.get(name, "") for name in columns}
                for name in ("iv_ids", "iv_csv_paths"):
                    row[name] = json.dumps(row[name] or [], ensure_ascii=False)
                writer.writerow(row)
            self._atomic_text(paths["grid_index_csv"], stream.getvalue(), encoding="utf-8-sig")
            self._atomic_text(paths["grid_json"], json.dumps(diagnostic_value({
                "schema_version": 1, "batch_id": batch_id, "started_at": started_at,
                "database_path": str(self.database.path.resolve()), "cells": cells,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "geometry": geometry or "7 nm squares; center first, then N, NE, E, SE, S, SW, W, NW; first grid center specified, subsequent grid centers (0, 0); X/Y in scanner coordinates",
            }), ensure_ascii=False, indent=2, allow_nan=False))
            return paths

    def _scan(self, scan_id):
        if scan_id is None:
            return None, None, None
        with self.database.connect() as connection:
            row = connection.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            return None, {"id": scan_id, "raw_path": None}, "No image record in the database"
        paths = self._raw_candidates(row["zarr_path"])
        info = {"id": scan_id, "raw_path": str(paths[0]), "created_at": row["created_at"],
                "config": json.loads(row["config_json"])}
        errors = []
        for path in paths:
            if path.stem != scan_id or path.suffix.lower() != ".zarr":
                errors.append(f"{path} · File name does not match the scan ID")
                continue
            try:
                scan = ScanStore(path.parent).load(scan_id)
            except (OSError, ValueError, KeyError) as error:
                errors.append(f"{path}: {error}")
                continue
            info.update(raw_path=str(path), workpoint=scan.workpoint, stability=scan.stability,
                        preparation=scan.preparation)
            return scan, info, None
        return None, info, " · ".join(errors)

    def _recovery_scans(self, record, preparation):
        """Use explicit recovery links, including a post-bias failure before the new baseline existed."""
        before = (preparation or {}).get("tip_recovery")
        after = (record.stage_workpoints or {}).get("tip_recovery")
        required = record.comparison and (record.comparison.scan_quality or {}).get("tip_recovery_required")
        if required and not after:
            with self.database.connect() as connection:
                row = connection.execute(
                    "SELECT evidence_json FROM tip_recovery_events "
                    "WHERE json_extract(evidence_json, '$.trigger.iv_id') = ? "
                    "AND json_extract(evidence_json, '$.trigger.phase') = 'after_bias' "
                    "ORDER BY created_at DESC LIMIT 1", (record.id,),
                ).fetchone()
            after = json.loads(row["evidence_json"]) if row else {}
        frames = []
        for phase, event, baseline in (("before_bias", before, record.coarse_scan_id),
                                       ("after_bias", after, (after or {}).get("new_baseline_scan_id"))):
            if event is None:
                continue
            trigger_ids = (event.get("trigger") or {}).get("scan_ids") or []
            verification_ids = [frame.get("scan_id") for frame in event.get("verification_frames", ())]
            adopted = event.get("verification_scan_id")
            if adopted and adopted not in verification_ids:
                verification_ids.append(adopted)
            for role, ids in (("trigger", trigger_ids), ("verification", verification_ids),
                              ("returned_baseline", [baseline])):
                for number, scan_id in enumerate(ids or [None], 1):
                    selected = bool(adopted and role == "verification" and scan_id == adopted)
                    frames.append({"event_id": event.get("id"), "phase": phase, "state": event.get("state"),
                                   "role": role, "number": number, "scan_id": scan_id,
                                   "adopted_verification": selected})
        return frames

    def _export_recovery_scans(self, frames, paths, record, preparation_ids, image_errors):
        if not frames:
            return
        raw = {key: paths[role + "_raw"] for role, key in self._scan_roles(record).items() if key}
        raw.update((key, paths[f"scan_{n:02d}_raw"]) for n, key in enumerate(preparation_ids, 1))
        raw.update((attempt["scan_id"], paths[f"rescan_{n:02d}_raw"])
                   for n, attempt in enumerate(record.post_scan_attempts, 1))
        for frame in frames:
            key = frame["scan_id"]
            error = None
            target = None
            if key:
                target = raw.setdefault(key, paths["folder"] / "raw" / f"tip_{self._identifier(key)}.zarr")
                if not self._current_raw(target, key):
                    scan, _, error = self._scan(key)
                    if scan is not None:
                        self._export_raw(scan, target)
            else:
                error = "No scan ID recorded for this stage"
            frame["relative_raw_path"] = target.relative_to(paths["folder"]).as_posix() if target and not error else None
            if error:
                frame["error"] = error
                image_errors[f"tip_{frame['phase']}_{frame['role']}_{frame['number']}"] = error

    def _recovery_copy_current(self, folder, frame):
        if frame.get("error"):
            key = frame.get("scan_id")
            return not key or self._scan(key)[0] is None
        path = (folder / (frame.get("relative_raw_path") or "")).resolve()
        return path.is_relative_to((folder / "raw").resolve()) and self._current_raw(path, frame["scan_id"])

    def save(self, record):
        from .repositories.iv_codec import _iv_sweep_from_row

        with self._lock:
            # Review and acquisition commit independently. A caller may have
            # waited here with an older snapshot, including during ensure().
            with self.database.connect() as connection:
                row = connection.execute("SELECT * FROM iv_sweeps WHERE id = ?", (record.id,)).fetchone()
            if row is None:
                raise KeyError(record.id)
            record = _iv_sweep_from_row(row)
            entry = self._entry(record, create=True)
            coarse_id = record.coarse_scan_id
            cached_coarse = self._scan(coarse_id)
            preparation_ids = self._preparation_ids(entry, cached_coarse[0])
            paths = self._numbered_paths(record, entry, preparation_ids)
            self._atomic_text(paths["iv_csv"], self._curve_csv(record, record.points,
                "integrated" if record.acquisition_method == "native_bias_spectroscopy" else "stepped_mean"), encoding="utf-8-sig")
            self._atomic_text(paths["live_csv"], self._curve_csv(record, record.live_points, "live_observation"), encoding="utf-8-sig")
            self._atomic_text(paths["iv_svg"], curve_svg(record))
            scans, scan_info, image_errors = {}, {}, {}
            cache = {coarse_id: cached_coarse}
            for role, scan_id in self._scan_roles(record).items():
                if scan_id not in cache:
                    cache[scan_id] = self._scan(scan_id)
                scans[role], info, error = cache[scan_id]
                scan_info[role] = dict(info) if info else None
                if error:
                    image_errors[role] = error
            points = needle_points(record, scans)
            for role, scan in scans.items():
                path = paths.get(role + "_png")
                if scan is not None:
                    self._export_raw(scan, paths[role + "_raw"])
                    scan_info[role]["exported_raw_path"] = str(paths[role + "_raw"])
                if scan is not None and "Z" not in scan.channels:
                    image_errors[role] = "Z channel missing"
                if (scan is not None and "Z" in scan.channels and path is not None
                        and (role != "Coarse" or not current_scan_preview(path))):
                    write_scan_preview(path, scan.channels["Z"], role, scan.id,
                                  None if role == "Coarse" else points[role],
                                  iv_id=f"{entry['number']:04d}", scan_label=path.stem)
            if record.post_scan_attempts and "After" in image_errors:
                image_errors[f"rescan_{len(record.post_scan_attempts):02d}"] = image_errors["After"]
            preparation_info = []
            coarse = scans["Coarse"]
            stability = (coarse.stability or {}) if coarse is not None else {}
            stable_sequence = stability.get("kind") == "stable_scan"
            preparation = (coarse.preparation or {}) if coarse is not None else {}
            single_frame = preparation.get("kind") == "single_pre_bias"
            expected_frames = 1 if single_frame else 6
            if stable_sequence:
                expected_frames = len(preparation.get("frame_ids", ()))
            for index, scan_id in enumerate(preparation_ids, 1):
                role = f"scan_{index:02d}"
                if scan_id not in cache:
                    cache[scan_id] = self._scan(scan_id)
                scan, info, error = cache[scan_id]
                item = {**(info or {"id": scan_id}), "number": index,
                        "preview_path": str(paths[role + "_png"]),
                        "exported_raw_path": str(paths[role + "_raw"])}
                if error:
                    image_errors[role] = error
                if scan is not None:
                    self._export_raw(scan, paths[role + "_raw"])
                    point = needle_points(record, {"Before": scans["Before"], "Coarse": scan})["Coarse"]
                    item["needle_point_px"] = point
                    if "Z" in scan.channels:
                        write_scan_preview(paths[role + "_png"], scan.channels["Z"],
                            ("Pre-bias frame" if single_frame else
                             f"Stability frame {index}/{expected_frames}" if stable_sequence else
                             {5: "Fifth", 6: "Sixth"}.get(index, f"Before pass {index}/6")),
                            scan.id, point, iv_id=f"{entry['number']:04d}", scan_label=f"scan_{index:02d}")
                    else:
                        image_errors[role] = "Z channel missing"
                preparation_info.append(item)
            for index, attempt in enumerate(record.post_scan_attempts[:-1], 1):
                role = f"rescan_{index:02d}"
                scan, _, error = self._scan(attempt["scan_id"])
                if error:
                    image_errors[role] = error
                if scan is None:
                    continue
                self._export_raw(scan, paths[role + "_raw"])
                if "Z" not in scan.channels:
                    image_errors[role] = "Z channel missing"
                    continue
                point = needle_points(record, {"Before": scans["Before"], "After": scan})["After"]
                write_scan_preview(paths[role + "_png"], scan.channels["Z"], "After", scan.id,
                              point, iv_id=f"{entry['number']:04d}", scan_label=role)
            preparation = coarse.preparation if coarse else None
            if coarse is None and coarse_id and self._current_raw(paths["Coarse_raw"], coarse_id):
                attributes = json.loads((paths["Coarse_raw"] / ".zattrs").read_text(encoding="utf-8"))
                preparation = attributes.get("preparation")
                scan_info["Coarse"]["preparation"] = preparation
            recovery_scans = self._recovery_scans(record, preparation)
            self._export_recovery_scans(recovery_scans, paths, record, preparation_ids, image_errors)
            before, after = scans["Before"], scans["After"]
            aligned = aligned_after(record, before.channels.get("Z") if before else None,
                                    after.channels.get("Z") if after else None)
            if aligned is not None:
                write_scan_preview(paths["Changes_png"], aligned, "Aligned After", record.after_scan_id,
                              points["Changes"], record.comparison.change_regions,
                              iv_id=f"{entry['number']:04d}", scan_label="rescan (aligned)")
            diagnostic_error = None
            if record.diagnostic_path:
                source = self.resolve_raw_path(record.diagnostic_path)
                if source.is_file():
                    self._atomic_bytes(paths["diagnostic"], source.read_bytes())
                else:
                    diagnostic_error = f"Original diagnostic file missing · {source}"
            with self.database.connect() as connection:
                row = connection.execute(
                    "SELECT sessions.id, sessions.name FROM iv_sweeps LEFT JOIN sessions "
                    "ON sessions.id = iv_sweeps.session_id WHERE iv_sweeps.id = ?", (record.id,)
                ).fetchone()
                position_scans = connection.execute(
                    "SELECT coarse_scan_id FROM iv_sweeps WHERE batch_id = ? ORDER BY target_order, created_at",
                    (record.batch_id,),
                ).fetchall()
            coarse_ids = list(dict.fromkeys(item[0] for item in position_scans))
            position = (record.position_index + 1 if record.position_index is not None
                        else coarse_ids.index(record.coarse_scan_id) + 1 if record.coarse_scan_id in coarse_ids else None)
            manifest = {
                "schema_version": 2, "iv_id": record.id, "batch_id": record.batch_id,
                "manipulation_number": entry["number"], "folder_name": paths["folder"].name,
                "display_style": HEIGHT_DISPLAY_STYLE,
                "position_number": position, "record_time": record.created_at.isoformat(),
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "session_id": row["id"] if row else None, "session_name": row["name"] if row else None,
                "database_path": str(self.database.path.resolve()),
                "files": {name: str(path) for name, path in paths.items()},
                "relative_files": {name: path.relative_to(paths["folder"]).as_posix()
                    for name, path in paths.items() if path.is_relative_to(paths["folder"])},
                "scans": scan_info, "needle_points_px": points, "image_errors": image_errors,
                "preparation_scans": preparation_info, "diagnostic_error": diagnostic_error,
                "scan_stability": stability, "tip_recovery_scans": recovery_scans,
                "package_complete": (len(preparation_info) == expected_frames and (single_frame or expected_frames >= 2)
                                     and (not single_frame or preparation.get("adopted") is True)
                                     and (not stable_sequence or stability.get("adopted") is True)
                                     and record.after_scan_id is not None
                                     and not image_errors),
                "preparation_note": (None if len(preparation_info) == expected_frames else
                    "Incomplete scan sequence. Only acquired images are retained."),
                "derived_images": ({"Changes": {"id": "aligned_" + record.id,
                    "source_scan_id": record.after_scan_id, "reference_scan_id": record.before_scan_id,
                    "alignment_matrix": record.comparison.alignment_matrix,
                    "registration_method": record.comparison.registration_method}}
                    if "Changes_png" in paths else {}),
                "record": asdict(record),
                "review": {"status": record.review_status_label, "required": record.needs_review,
                           "reasons": record.review_reasons, "reviewed_at": record.reviewed_at},
                "record_fingerprint": self._fingerprint(record),
                "notes": {
                    "raw_images": "Zarr retains original float32 values and scan geometry",
                    "previews": "Z channel, robust plane subtraction, 1st/99th percentile grayscale; row 0 at top like STMCanvas",
                    "non_finite_metadata": "Native non-finite readbacks use {non_finite: inf/-inf/nan}; not a measured zero or a change to device settings",
                    "markers": "Commanded tip point; raw After uses scan geometry, Aligned After uses the inverse registration matrix (legacy translation supported)",
                    "package": "scan_01 through scan_N retain the preparation sequence. Each post-manipulation attempt has its own numbered rescan file. Legacy rescan files retain their original names.",
                    "preparation": ("Adjacent frames are compared until stable, at most five. Only the last stable frame is used for detection and point prediction. One manipulation per view." if stable_sequence else "Legacy fixed-pass sequence; original Fifth/Sixth links are retained."),
                    "timestamps": "Native integrated point timestamps are host parse time; live points use host observation time",
                    "units": "voltage V, current A/pA, geometry m, needle_points_px pixels",
                    "reaction": "Current jump and AI image changes do not establish a chemical reaction",
                },
            }
            manifest = diagnostic_value(manifest)
            self._update_index(record, manifest, paths)
            # Write the manifest last: a failed earlier write leaves a stale
            # fingerprint, so the next review can repair the generated files.
            self._atomic_text(paths["record_json"], json.dumps(
                manifest, ensure_ascii=False, indent=2, allow_nan=False))
            return manifest

    def ensure(self, record):
        """Recover missing files for historical records from saved data only."""
        with self._lock:
            if self._entry(record) is None:
                return self.save(record)
            paths = self.paths(record)
            if all(paths[name].is_file() for name in ("record_json", "iv_csv", "live_csv", "index_csv")):
                try:
                    manifest = json.loads(paths["record_json"].read_text(encoding="utf-8"))
                    if not isinstance(manifest, dict):
                        raise ValueError("Invalid archive manifest")
                    missing_preview = any(not current_scan_preview(path)
                        and ("After" if name == "Changes_png" else name.removesuffix("_png")) not in manifest.get("image_errors", {})
                        for name, path in paths.items() if name.endswith("_png"))
                    raw_ids = {name: (info or {}).get("id") for name, info in manifest.get("scans", {}).items()}
                    raw_ids.update({f"scan_{info['number']:02d}": info["id"]
                                    for info in manifest.get("preparation_scans", ())})
                    raw_ids.update({f"rescan_{number:02d}": attempt["scan_id"]
                                    for number, attempt in enumerate(record.post_scan_attempts, 1)})
                    missing_raw = any(not self._current_raw(path, raw_ids.get(name.removesuffix("_raw")))
                        and name.removesuffix("_raw") not in manifest.get("image_errors", {})
                        for name, path in paths.items() if name.endswith("_raw"))
                    preparation = (manifest.get("scans", {}).get("Coarse") or {}).get("preparation")
                    expected = self._recovery_scans(record, preparation)
                    archived = manifest.get("tip_recovery_scans", [])
                    current_recovery = len(expected) == len(archived) and all(
                        all(saved.get(k) == v for k, v in ref.items())
                        and self._recovery_copy_current(paths["folder"], saved)
                        for ref, saved in zip(expected, archived))
                    archive_current = (
                        manifest.get("record_fingerprint") == self._fingerprint(record)
                        and manifest.get("schema_version") == 2
                        and manifest.get("display_style") == HEIGHT_DISPLAY_STYLE
                        and not missing_preview and not missing_raw and current_recovery
                    )
                except (ValueError, OSError):
                    pass
                else:
                    if archive_current:
                        if not current_curve_preview(paths["iv_svg"]):
                            self._atomic_text(paths["iv_svg"], curve_svg(record))
                        return manifest
            return self.save(record)

    @staticmethod
    def _current_raw(path, scan_id):
        try:
            if not (path / ".zgroup").is_file():
                return False
            attributes = json.loads((path / ".zattrs").read_text(encoding="utf-8"))
            return isinstance(attributes, dict) and attributes.get("scan_id") == scan_id
        except (OSError, ValueError):
            return False

    def _export_raw(self, scan, path):
        """Copy immutable completed Zarr groups; keep every channel and attribute."""
        root = self.root.resolve()
        if not path.resolve().is_relative_to(root):
            raise ValueError("Raw copy outside the archive")
        if path.exists():
            if not self._current_raw(path, scan.id):
                raise OSError(f"Raw copy is incomplete or has a different ID. Preserved {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            shutil.copytree(scan.zarr_path, temporary)
            temporary.rename(path)
        finally:
            if temporary.exists() and temporary.resolve().is_relative_to(root):
                shutil.rmtree(temporary)

    @staticmethod
    def _fingerprint(record):
        value = json.dumps(diagnostic_value(record), sort_keys=True, allow_nan=False)
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _curve_csv(record, points, series):
        stream = StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(("iv_id", "batch_id", "series", "acquisition_method", "point_index", "voltage_v", "current_a", "current_pa", "std_current_a",
                         "sample_count", "samples_a", "confirmation_samples_a", "host_timestamp",
                         "jump_score", "candidate"))
        for index, point in enumerate(points):
            count = len(point.samples_a) + len(point.confirmation_samples_a)
            writer.writerow((record.id, record.batch_id, series, record.acquisition_method,
                             index, point.voltage_v, point.mean_current_a, point.mean_current_pa,
                             point.std_current_a if count > 1 else "", count,
                             ";".join(map(str, point.samples_a)), ";".join(map(str, point.confirmation_samples_a)),
                             point.created_at.isoformat(), point.jump_score, point.candidate))
        return stream.getvalue()

    @staticmethod
    def _atomic_text(path, value, *, encoding="utf-8"):
        IVArchive._atomic_bytes(path, value.encode(encoding))

    @staticmethod
    def _atomic_bytes(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_bytes(value)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _update_index(self, record, manifest, paths):
        index = paths["index_csv"]
        rows = {}
        if index.is_file():
            with index.open(encoding="utf-8-sig", newline="") as stream:
                rows = {row["iv_id"]: row for row in csv.DictReader(stream)}
        files, scans = manifest["files"], manifest["scans"]
        row = dict.fromkeys(self.INDEX_COLUMNS, "")
        row.update(record_time=manifest["record_time"], session_name=manifest["session_name"] or "",
                   batch_id=record.batch_id, position_number=manifest["position_number"],
                   target_number=record.target_order + 1, iv_id=record.id, coarse_scan_id=record.coarse_scan_id,
                   before_scan_id=record.before_scan_id or "", after_scan_id=record.after_scan_id or "",
                   fifth_scan_id=record.fifth_scan_id or "", sixth_scan_id=record.sixth_scan_id or "",
                   workflow_status=record.status.value, iv_status=record.iv_status.value if record.iv_status else "unknown",
                   stop_reason=record.stop_reason or "", ai_outcome=record.comparison.outcome.value if record.comparison else "",
                   integrated_points=len(record.points), live_points=len(record.live_points),
                   candidate_voltage_v=record.candidate_voltage_v, start_attempted=record.start_attempted, error=record.error,
                   human_result=record.human_result.value if record.human_result else "",
                   review_status=record.review_status_label, review_reasons=" / ".join(record.review_reasons),
                   reviewed_at=record.reviewed_at.isoformat() if record.reviewed_at is not None else "",
                   needle_u_px=record.selected_u, needle_v_px=record.selected_v,
                   needle_x_m=record.physical_x, needle_y_m=record.physical_y)
        for key in ("iv_csv", "live_csv", "record_json"):
            row[key] = files[key]
        row.update(manipulation_number=manifest["manipulation_number"],
                   manipulation_folder=files["folder"], iv_svg=files["iv_svg"])
        for role in ("Coarse", "Before", "After", "Fifth", "Sixth"):
            row[role.lower() + "_raw"] = (scans[role] or {}).get("raw_path") or ""
        for role in ("Coarse", "Before", "After", "Changes", "Fifth", "Sixth"):
            row[role.lower() + "_png"] = files.get(role + "_png", "")
        for phase in ("scan", "manipulation", "rescan"):
            evidence = (record.stage_workpoints or {}).get(phase) or {}
            state = evidence.get("scan_start_readback", evidence.get("after", {}))
            row[phase + "_bias_v"] = state.get("bias_v", "")
            row[phase + "_setpoint_a"] = state.get("setpoint_a", "")
        grid = record.grid_context or {}
        for name in ("cell_number", "cell_name", "center_x_m", "center_y_m", "index_csv"):
            row["grid_" + name] = grid.get(name, "")
        rows[record.id] = row
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=self.INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda value: (value["record_time"], value["iv_id"])))
        self._atomic_text(index, stream.getvalue(), encoding="utf-8-sig")
