from __future__ import annotations

from datetime import datetime
from pathlib import Path
import os
import time
import re
import shutil
from uuid import uuid4

import numpy as np
import zarr

from sitetune_stm.domain.scan import Scan, ScanConfig


class ScanStore:
    _SCAN_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+\Z")

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def path_for(self, scan_id: str) -> Path:
        if (
            not isinstance(scan_id, str)
            or self._SCAN_ID_PATTERN.fullmatch(scan_id) is None
        ):
            raise ValueError("Scan id must contain only letters, digits, '_' or '-'")
        return self.root / f"{scan_id}.zarr"

    def save(self, scan: Scan) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.path_for(scan.id)
        if path.exists():
            raise FileExistsError(f"Scan already exists: {path}")
        temporary_path = self.root / f".{scan.id}.{uuid4().hex}.tmp"

        try:
            group = zarr.open_group(str(temporary_path), mode="w")
            group.attrs.update(
                {
                    "scan_id": scan.id,
                    "created_at": scan.created_at.isoformat(),
                    "config": scan.config.to_dict(),
                    "channel_names": list(scan.channels),
                    "workpoint": scan.workpoint,
                    "grid_context": scan.grid_context,
                    "stability": scan.stability,
                    "preparation": scan.preparation,
                }
            )
            channel_group = group.create_group("channels")
            for index, (name, raw) in enumerate(scan.channels.items()):
                array = np.asarray(raw, dtype=np.float32)
                channel_group.create_dataset(
                    f"channel_{index:03d}",
                    data=array,
                    shape=array.shape,
                    dtype=np.float32,
                    chunks=_chunks(array.shape),
                )
                channel_group[f"channel_{index:03d}"].attrs["name"] = name
            self._publish_scan(temporary_path, path)
        except Exception as write_error:
            try:
                if temporary_path.is_dir():
                    shutil.rmtree(temporary_path)
                elif temporary_path.exists():
                    temporary_path.unlink()
            except OSError as cleanup_error:
                write_error.add_note(
                    f"Incomplete Zarr data could not be removed at {temporary_path}: "
                    f"{cleanup_error}"
                )
            raise
        scan.zarr_path = path
        return path

    @staticmethod
    def _publish_scan(temporary_path: Path, path: Path) -> None:
        # Windows indexers/virus scanners can briefly hold freshly written Zarr
        # files. Retry only the atomic directory commit, never device acquisition.
        delays_s = (0., .02, .05, .1, .2, .4)
        for index, delay in enumerate(delays_s):
            if delay:
                time.sleep(delay)
            try:
                temporary_path.rename(path)
                return
            except PermissionError as error:
                if (os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33}
                        or index == len(delays_s) - 1):
                    raise

    def _open_scan(self, scan_id: str):
        path = self.path_for(scan_id)
        group = zarr.open_group(str(path), mode="r")
        attributes = group.attrs.asdict()
        if attributes.get("scan_id") != scan_id:
            raise ValueError(f"Scan identity does not match {scan_id}: {path}")
        return path, group, attributes

    def attributes(self, scan_id: str) -> dict:
        return self._open_scan(scan_id)[2]

    def load(self, scan_id: str) -> Scan:
        path, group, attributes = self._open_scan(scan_id)
        names = attributes.get("channel_names")
        if not isinstance(names, list) or not isinstance(attributes.get("config"), dict):
            raise ValueError(f"Invalid stored scan metadata for {scan_id}: {path}")
        try:
            config = ScanConfig.from_dict(attributes["config"])
        except TypeError as error:
            raise ValueError(f"Invalid stored scan configuration for {scan_id}: {path}") from error
        channel_group = group["channels"]
        channels = {}
        for index, name in enumerate(names):
            array = channel_group[f"channel_{index:03d}"]
            # ScanStore writes every pixel. Zarr otherwise substitutes the fill
            # value for missing chunks, which can look like a real STM image.
            if array.nchunks_initialized != array.nchunks:
                raise ValueError(f"Incomplete stored scan {scan_id}, channel {name}: {path}")
            try:
                channels[name] = np.asarray(array, dtype=np.float32)
            except RuntimeError as error:
                raise ValueError(f"Unreadable stored scan {scan_id}, channel {name}: {error}") from error
        return Scan(
            id=scan_id,
            created_at=datetime.fromisoformat(str(attributes["created_at"])),
            config=config,
            channels=channels,
            zarr_path=path,
            workpoint=attributes.get("workpoint"),
            grid_context=attributes.get("grid_context"),
            stability=attributes.get("stability"),
            preparation=attributes.get("preparation"),
        )

    def update_preparation(self, scan: Scan) -> None:
        """Append preparation evidence to an existing frame without rewriting pixels."""
        path = self.path_for(scan.id)
        group = zarr.open_group(str(path), mode="r+")
        if group.attrs.get("scan_id") != scan.id:
            raise ValueError(f"Scan identity does not match its stored data: {scan.id}")
        preparation = dict(group.attrs.get("preparation") or {})
        preparation.update(scan.preparation or {})
        group.attrs["preparation"] = preparation
        scan.preparation = preparation

    def delete(self, scan_id: str) -> None:
        root = self.root.resolve()
        path = self.path_for(scan_id).resolve()
        if path.parent != root:
            raise ValueError(f"Invalid scan id: {scan_id!r}")
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _chunks(shape: tuple[int, int]) -> tuple[int, int]:
    return min(shape[0], 256), min(shape[1], 256)
