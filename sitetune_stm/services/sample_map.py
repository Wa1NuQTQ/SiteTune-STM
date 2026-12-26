"""Project adopted scans into their recorded, session-local scanner coordinates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime
import json
import math

import zarr

from sitetune_stm.data.repositories.scans import ScanRepository
from sitetune_stm.domain.scan import ScanConfig, ScanRole
from sitetune_stm.science.scan_grid import is_molecule_annotation_config


@dataclass(frozen=True)
class MapFrame:
    scan_id: str
    config: ScanConfig
    created_at: datetime
    role: ScanRole
    kind: str
    tile_scan_id: str | None = None
    record_ids: tuple[str, ...] = ()
    point_xy_nm: tuple[float, float] | None = None
    measurement_ids: tuple[str, ...] = ()
    attempted: bool = False
    angle_deg: float = 0.0  # Archive acquisition accepts unrotated frames.
    display_center_nm: tuple[float, float] | None = None
    tile_id: str | None = None
    acquired: bool = False

    @property
    def annotation_scan_id(self) -> str | None:
        if self.tile_scan_id or (self.kind == "overview" and is_molecule_annotation_config(self.config)):
            return self.scan_id
        return None

    @property
    def display_config(self) -> ScanConfig:
        if self.display_center_nm is None:
            return self.config
        x, y = self.display_center_nm
        return replace(self.config, center_x=x * 1e-9, center_y=y * 1e-9)

    def display_point(self, point):
        if point is None or self.display_center_nm is None:
            return point
        x, y = self.display_center_nm
        return x + (point[0] - self.config.center_x_nm), y + (point[1] - self.config.center_y_nm)


@dataclass(frozen=True)
class MapGroup:
    key: str
    label: str
    frames: tuple[MapFrame, ...]
    planned: tuple[ScanConfig, ...] = ()
    record_labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Measurement:
    id: str
    batch: str
    position: int | None
    before: str
    after: str | None
    point_nm: tuple[float, float] | None
    attempted: bool
    source_tile: str | None
    label: str


class SampleMapService:
    """Build a read-only view; pixels are loaded by ScanRepository only for display."""

    def __init__(self, scans: ScanRepository):
        self.scans = scans
        self.warnings: list[str] = []

    @staticmethod
    def _image_pairs(db, session_id: str, scan_id: str | None = None):
        query = ("SELECT p.before_scan_id, p.after_scan_id, p.label FROM imported_scan_pairs p "
                 "JOIN scans b ON b.id=p.before_scan_id AND b.role='initial' "
                 "JOIN scans a ON a.id=p.after_scan_id AND a.role='post' "
                 "WHERE b.session_id=? AND a.session_id=b.session_id")
        if scan_id is None:
            return db.execute(query, (session_id,)).fetchall()
        return db.execute(query + " AND (b.id=? OR a.id=?)", (session_id, scan_id, scan_id)).fetchall()

    def annotation_pairs(self, scan_id: str, record_ids: tuple[str, ...] = ()):
        """Resolve each visit's own frames, without fetching any scan pixels."""
        session_id = self.scans.session_id
        if not session_id:
            return []
        # A displayed map already resolved older preparation metadata and repeat
        # visits to this tile. Direct opening also works for pre-map archives.
        evidence = "CASE WHEN json_valid(v.evidence_json) THEN v.evidence_json END"
        if record_ids:
            placeholders = ",".join("?" for _ in record_ids)
            condition = f"v.id IN ({placeholders})"
            args = record_ids
        else:
            source = f"json_extract({evidence}, '$.measurement.grid_context.sample_map_source_scan_id')"
            condition = (f"(v.before_scan_id=? OR v.after_scan_id=? OR {source}=? "
                         f"OR ({source} IS NULL AND v.coarse_scan_id=?))")
            args = (scan_id, scan_id, scan_id, scan_id)
        with self.scans.database.connect() as db:
            images = self._image_pairs(db, session_id, scan_id)
            rows = db.execute(
                f"SELECT v.id, v.created_at, ar.number, json_extract({evidence}, '$.measurement.grid_context.case_label') AS case_label, "
                "b.id AS before_id, a.id AS after_id FROM iv_sweeps v "
                "LEFT JOIN iv_archive_entries ar ON ar.iv_id=v.id "
                "LEFT JOIN scans b ON b.session_id=v.session_id AND b.id=v.before_scan_id "
                "LEFT JOIN scans a ON a.session_id=v.session_id AND a.id=v.after_scan_id "
                f"WHERE v.session_id=? AND {condition} ORDER BY v.created_at DESC,v.id DESC",
                (session_id, *args),
            ).fetchall()
        pairs = []
        for row in rows:
            label = self._record_label(row, row["case_label"])
            frames = []
            for key in ("before_id", "after_id"):
                frame_id = row[key]
                frames.append(frame_id if frame_id and self.scans.store.path_for(frame_id).is_dir() else None)
            pairs.append((row["id"], label, *frames))
        if record_ids:
            # The map preserves the exact visit selected in History.
            pairs.sort(key=lambda item: item[0] != record_ids[0])
        for before, after, label in images:
            pairs.append((f"images:{before}", label, before if self.scans.store.path_for(before).is_dir() else None,
                          after if self.scans.store.path_for(after).is_dir() else None))
        return pairs

    def _record_label(self, row, case_label) -> str:
        if case_label:
            return str(case_label)
        number = f"{row['number']:04d}" if row["number"] is not None else row["id"][:8]
        label = f"Run {number}"
        try:
            stamp = datetime.fromisoformat(row["created_at"]).astimezone()
        except (TypeError, ValueError, OverflowError):
            self.warnings.append(f"Invalid timestamp for {label}")
            return label
        return f"{label} · {stamp:%m-%d %H:%M}"

    def _records(self, session_id: str):
        with self.scans.database.connect() as db:
            db.execute("BEGIN")
            # Imported PNGs in offline workspaces have placeholder SI geometry.
            imported = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='image_imports'"
            ).fetchone()
            calibrated = " AND id NOT IN (SELECT scan_id FROM image_imports)" if imported else ""
            scans = db.execute(
                "SELECT id, created_at, role, config_json FROM scans "
                "WHERE session_id=? AND role!='preparation'" + calibrated +
                " ORDER BY created_at, id", (session_id,),
            ).fetchall()
            images = self._image_pairs(db, session_id)
            rows = db.execute(
                "SELECT v.id, v.status, v.batch_id, v.before_scan_id, v.coarse_scan_id, v.after_scan_id, "
                "v.evidence_json, v.created_at, a.number FROM iv_sweeps v "
                "LEFT JOIN iv_archive_entries a ON a.iv_id=v.id "
                "WHERE v.session_id=? ORDER BY v.created_at DESC, v.id DESC", (session_id,),
            ).fetchall()
        records = []
        for row in rows:
            try:
                measurement = json.loads(row["evidence_json"] or "{}").get("measurement") or {}
                if not isinstance(measurement, dict):
                    raise ValueError("Expected a measurement object")
                pos = measurement.get("position_index")
                if pos is not None and (type(pos) is not int or pos < 0):
                    raise ValueError("Invalid position number")
            except (ValueError, TypeError, AttributeError) as error:
                self.warnings.append(f"Cannot read metadata for {row['id'][:8]} · {error}")
                continue
            xy = measurement.get("tip_xy_readback_m")
            point = None
            if (measurement.get("start_attempted") is True and isinstance(xy, (tuple, list))
                    and len(xy) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in xy)):
                point = (xy[0] * 1e9, xy[1] * 1e9)
            context = measurement.get("grid_context") or {}
            context = context if isinstance(context, dict) else {}
            label = self._record_label(row, context.get("case_label"))
            source_tile = context.get("sample_map_source_scan_id")
            records.append(_Measurement(
                row["id"], row["batch_id"], measurement.get("position_index"),
                row["before_scan_id"] or row["coarse_scan_id"], row["after_scan_id"], point, row["status"] == "running" or measurement.get("start_attempted") is not False,
                source_tile if isinstance(source_tile, str) else None, str(label),
            ))
        return scans, records, images

    def groups(self) -> list[MapGroup]:
        self.warnings.clear()
        session_id = self.scans.session_id
        if session_id is None:
            return []
        rows, measurements, images = self._records(session_id)
        before_records: dict[str, list[_Measurement]] = defaultdict(list)
        for record in measurements:
            before_records[record.before].append(record)

        frames: dict[str, MapFrame] = {}
        groups: dict[str, list[str]] = defaultdict(list)
        labels: dict[str, str] = {}
        group_for: dict[str, str] = {}
        planned: dict[str, dict[str, ScanConfig]] = defaultdict(dict)
        acquired: dict[str, set[str]] = defaultdict(set)
        tile_keys: dict[tuple[str, str], str] = {}
        anchor_for: dict[str, str] = {}
        post_rows = {}
        linked_post = {record.after for record in measurements if record.after}
        linked_post.update(after for _, after, _ in images)
        for row in rows:
            scan_id = row["id"]
            if row["role"] == ScanRole.POST.value and scan_id not in linked_post:
                continue
            try:
                role = ScanRole(row["role"])
                config = ScanConfig.from_dict(json.loads(row["config_json"]))
                if "Z" not in config.channels:
                    continue
                at = datetime.fromisoformat(row["created_at"])
                path = self.scans.store.path_for(scan_id)
                attrs = zarr.open_group(str(path), mode="r").attrs.asdict()
                if attrs["scan_id"] != scan_id or ScanConfig.from_dict(attrs["config"]) != config:
                    raise ValueError("Source ID or geometry differs from scan record")
                context = attrs.get("grid_context") or {}
                prep = attrs.get("preparation") or {}
                if not isinstance(context, dict) or not isinstance(prep, dict):
                    raise ValueError("Invalid scan metadata")
                if context.get("corral_stage"):
                    continue
                if context.get("sample_map_kind") == "local" and not context.get("tile_id"):
                    raise ValueError("Missing cell ID for local scan")
                display_center = context.get("map_display_center_nm")
                if display_center is not None:
                    if (context.get("device_source") != "offline-replay"
                            or not isinstance(display_center, (list, tuple)) or len(display_center) != 2
                            or not all(type(v) in (int, float) and math.isfinite(v) for v in display_center)):
                        raise ValueError("Invalid offline mosaic coordinates")
                    display_center = tuple(display_center)
                source_id = prep.get("sample_map_source_scan_id")
                if source_id is not None and not isinstance(source_id, str):
                    raise ValueError("Invalid source scan ID")
                plans = {str(t["tile_id"]): ScanConfig.from_dict(t["config"])
                         for t in prep.get("survey_tiles", ())}
            except (OSError, ValueError, TypeError, KeyError, zarr.errors.MetadataError) as error:
                self.warnings.append(f"Cannot read scan {scan_id[:8]} or its metadata · {error}")
                continue
            is_acquired = prep.get("adopted") is True and context.get("device_source") == "nanonis"
            frame = MapFrame(scan_id, config, at, role, "before", scan_id, display_center_nm=display_center,
                             tile_id=context.get("tile_id"), acquired=is_acquired)
            if role is ScanRole.POST:
                post_rows[scan_id] = replace(frame, kind="after")
                continue
            if prep.get("adopted") is False:
                continue
            at_label = at.astimezone().strftime("%m-%d %H:%M")
            map_id, kind = context.get("map_acquisition_id"), context.get("sample_map_kind")
            records = before_records.get(scan_id, ())
            anchor = scan_id
            if (map_id and (role is ScanRole.INITIAL and kind in {"overview", "local"}
                            or role is ScanRole.APPLICATION and kind == "local")):
                key = f"map:{map_id}"
                label = context.get("display_group") or f"Sample map · {at_label}"
                if kind == "overview":
                    frame = replace(frame, kind="overview", tile_scan_id=None)
                    planned[key].update(plans)
                else:
                    tile = str(context["tile_id"])
                    acquired[key].add(tile)
                    # A second overview may schedule exactly the same physical grid cell.
                    anchor = tile_keys.setdefault((key, tile), scan_id)
                    frame = replace(frame, kind="tile")
            elif source_id in frames and frames[source_id].kind == "tile":
                key = group_for[source_id]
                label = labels[key]
                frame = replace(frame, tile_scan_id=source_id)
                anchor = anchor_for[source_id]
            elif role is ScanRole.INITIAL:
                # Old initial scans have no common acquisition / motor-position identity.
                key, label = f"initial:{scan_id}", f"Survey · {at_label}"
                frame = replace(frame, kind="initial")
            else:
                batch = context.get("batch_id") or (records[0].batch if records else None)
                position = context.get("position_number")
                if position is None and records and records[0].position is not None:
                    position = records[0].position + 1
                if batch and position is not None:
                    key = f"batch:{batch}:{position}"
                    label = f"Run {at_label} · Position {position}"
                    cell = context.get("cell_number")
                    if cell is not None:
                        anchor = tile_keys.setdefault((key, str(cell)), scan_id)
                else:
                    key, label = f"frame:{scan_id}", f"Before scan · {at_label}"
            anchor_for[scan_id] = anchor
            groups[key].append(scan_id)
            labels.setdefault(key, label)
            group_for[scan_id] = key
            frames[scan_id] = frame

        records_for_tile: dict[str, list[str]] = defaultdict(list)
        attempted_tiles = set()
        for record in measurements:
            before = frames.get(record.before)
            if before is None:
                # A failed revisit may have no readable pre-frame. The explicitly
                # recorded source tile still identifies its entry on the I–V map.
                source = frames.get(record.source_tile)
                if source is None or source.kind != "tile":
                    continue
                anchor = anchor_for[source.scan_id]
                records_for_tile[anchor].append(record.id)
                if record.attempted:
                    attempted_tiles.add(anchor)
                continue
            anchor = anchor_for[before.scan_id]
            records_for_tile[anchor].append(record.id)
            if record.attempted:
                attempted_tiles.add(anchor)
            frames[before.scan_id] = replace(
                before, measurement_ids=(*before.measurement_ids, record.id),
                record_ids=(*before.record_ids, record.id), point_xy_nm=before.point_xy_nm or before.display_point(record.point_nm))
            after = post_rows.pop(record.after, None)
            if after is not None:
                key = group_for[before.scan_id]
                groups[key].append(after.scan_id)
                anchor_for[after.scan_id] = anchor
                frames[after.scan_id] = replace(after, tile_scan_id=before.tile_scan_id,
                                                record_ids=(record.id,), measurement_ids=(record.id,),
                                                point_xy_nm=after.display_point(record.point_nm))

        for before_id, after_id, _ in images:
            after = post_rows.pop(after_id, None)
            if after is None or before_id not in frames:
                continue
            groups[group_for[before_id]].append(after_id)
            anchor_for[after_id] = anchor_for[before_id]
            frames[after_id] = replace(after, tile_scan_id=frames[before_id].tile_scan_id)

        result = []
        record_labels = {record.id: record.label for record in measurements}
        for key, ids in groups.items():
            ordered = sorted((frames[i] for i in ids), key=lambda f: (f.created_at, f.scan_id))
            linked = []
            for frame in ordered:
                related = records_for_tile.get(anchor_for[frame.scan_id], ())
                # A map tile opens its newest visit. An acquired experiment frame
                # opens the sweep that produced it before offering other visits.
                ids_for_frame = (tuple(related) if frame.kind == "tile"
                                 else tuple(dict.fromkeys((*frame.record_ids, *related))))
                linked.append(replace(frame, record_ids=ids_for_frame,
                                      attempted=anchor_for[frame.scan_id] in attempted_tiles))
            pending = tuple(cfg for tile, cfg in planned[key].items() if tile not in acquired[key])
            titles = {rid: record_labels[rid] for frame in linked for rid in frame.record_ids}
            result.append(MapGroup(key, labels[key], tuple(linked), pending, titles))
        return sorted(result, key=lambda group: group.frames[-1].created_at, reverse=True)
