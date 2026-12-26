"""Screen 20 × 20 nm STM height maps for double-tip artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pickle
import zipfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from sitetune_stm.domain.scan import TIP_PROFILES
from sitetune_stm.science.leveling import subtract_plane

ASSETS = Path(__file__).resolve().parents[2] / "assets"
DOUBLE_TIP_METHOD = "dinov3-convnext-dual-view-v1"
# The two networks have identical shapes. Verify their identity before using
# predictions for an instrument decision, even if the files have been renamed.
PROFILE_DIGESTS = {
    "relaxed": "e9f38db9f0e322ddc198419b85bd2bb8bd764dc77e6cee562ff74188c7c2c07a",
    "strict": "0ebd630c37ecef8f2166da2b1b2218a5d405a0966177c91552c7e4958ec67b93",
}
MAX_FRAME_BYTES = 48 * 1024 * 1024
MIN_ANALYSIS_SIDE = 96


def is_double_tip_field(size_x_m: float, size_y_m: float) -> bool:
    """Only the physical field of view used for training, allowing for device readback rounding."""
    # Keep both endpoints inclusive after converting nm to metres.
    tolerance_m = 0.01e-9 + math.ulp(20e-9)
    return all(math.isclose(side, 20e-9, rel_tol=0, abs_tol=tolerance_m) for side in (size_x_m, size_y_m))


def model_input(z: np.ndarray) -> np.ndarray:
    """Only resample the model input. Line checks and positioning use the native image."""
    z = np.asarray(z)
    if (z.ndim != 2 or min(z.shape) < MIN_ANALYSIS_SIDE
            or z.dtype.kind != "f" or not np.isfinite(z).all()):
        raise ValueError(f"Expected a finite floating-point Z image of at least {MIN_ANALYSIS_SIDE} pixels per axis")
    if z.shape == (512, 512):
        return z
    method = cv2.INTER_AREA if max(z.shape) > 512 else cv2.INTER_LINEAR
    return cv2.resize(z.astype(np.float32, copy=False), (512, 512), interpolation=method)


def _normalized_view(z: np.ndarray) -> np.ndarray:
    corrected = subtract_plane(model_input(z)).astype("f")
    low, high = np.percentile(corrected, (1, 99))
    if not np.isfinite(corrected).all() or high <= low:
        raise ValueError("No usable Z contrast after leveling")
    return np.clip(np.round((corrected - low) * 255 / (high - low)), 0, 255).astype("uint8")


def texture_features(z: np.ndarray) -> np.ndarray:
    """Legacy descriptor for exported ridge models and offline comparisons."""
    image = _normalized_view(z)
    # Measure intensity, gradients and local height differences at several scales.
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    contrast = small.std()
    if contrast <= 0:
        raise ValueError("No usable texture")
    normalized = (small.astype("f") - small.mean()) / contrast
    values = [np.percentile(normalized, np.arange(5, 100, 5))]
    for sigma in (1, 3, 6, 9, 13, 16, 20, 25):
        smooth = cv2.GaussianBlur(normalized, (0, 0), sigma)
        delta = normalized - smooth
        gradient = np.hypot(*np.gradient(smooth))
        values.extend([
            np.percentile(gradient, [5, 25, 50, 75, 95]),
            np.percentile(delta, [1, 5, 25, 50, 75, 95, 99]),
            np.array([smooth.std(), delta.std()]),
        ])

    # Radial aggregation reduces sensitivity to lattice orientation.
    win = np.hanning(512)
    low, high = np.percentile(image, (1, 99))
    if high <= low:
        raise ValueError("Cannot estimate spectral contrast")
    scaled = (image.astype("f") - low) / (high - low)
    signal = (scaled - scaled.mean()) * np.sqrt(win[:, None] * win[None, :])
    log_amplitude = np.log(1.e-6 + np.abs(np.fft.fftshift(np.fft.fft2(signal))))
    coord = np.arange(512) - 256
    radius = np.rint(np.sqrt(coord[:, None]**2 + coord[None, :]**2)).astype(int).ravel()
    count = np.maximum(1, np.bincount(radius))
    mean = np.bincount(radius, weights=log_amplitude.ravel()) / count
    variance = np.bincount(radius, weights=(log_amplitude**2).ravel()) / count - mean**2
    # Keep the training band of 4–55 cycles per field.
    band = slice(4, 56)
    values.extend([mean[band], np.sqrt(np.maximum(0, variance[band]))])
    return np.concatenate(values)


class TextureModel:
    """DBPE classifier for 20 × 20 nm Z scans."""

    def __init__(self, path: Path):
        weights = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(weights).hexdigest()
        with np.load(io.BytesIO(weights), allow_pickle=False) as data:
            self.center = data["center"]
            self.spread = data["spread"]
            self.weight = data["weight"]
            self.bias = float(data["bias"])
            self.cutoff = float(data["cutoff"])
        if any(a.shape != (235,) for a in (self.center, self.spread, self.weight)):
            raise ValueError("Unexpected texture feature dimensions")
        params = np.r_[self.center, self.spread, self.weight, self.bias, self.cutoff]
        if not np.isfinite(params).all() or np.any(self.spread <= 0) or not 0 < self.cutoff < 1:
            raise ValueError("Invalid texture weights or normalization")

    def score(self, z: np.ndarray) -> float:
        values = np.clip((texture_features(z) - self.center) / self.spread, -6, 6)
        score = float(values @ self.weight + self.bias)
        if not np.isfinite(score):
            raise ValueError("Invalid double-tip score")
        return score


class DoubleTipModel:
    """Fine-tuned neural model for one labeling protocol, loaded from local files."""

    cutoff = .5

    def __init__(self, path: Path, *, expected_hash: str | None = None):
        from sitetune_stm.ai.tip_network import TipNetwork

        with path.open("rb") as stream:
            self.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_hash is not None and self.sha256 != expected_hash:
                raise ValueError("This checkpoint does not match the selected profile")
            stream.seek(0)
            self.network = TipNetwork(ASSETS / "models/dinov3-convnext-tiny", stream)

    def score(self, z: np.ndarray) -> float:
        return self.network.score(_normalized_view(z))


@cache
def bundled_double_tip(profile: str = TIP_PROFILES[0]) -> DoubleTipModel:
    """Never switch models implicitly during an acquisition."""
    if profile not in TIP_PROFILES:
        raise ValueError(f"Unknown double-tip model: {profile}")
    path = ASSETS / f"double_tip_{profile}.pt"
    try:
        return DoubleTipModel(path, expected_hash=PROFILE_DIGESTS[profile])
    except (OSError, EOFError, ValueError, TypeError, KeyError, RuntimeError, ImportError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot load {path.name}: {exc}") from exc


def load_z(raw: bytes, metadata: bytes | None, assume_20nm: bool = False) -> np.ndarray:
    if metadata is not None:
        cfg = json.loads(metadata.decode("utf-8-sig"))["config"]
        if not is_double_tip_field(float(cfg["size_x"]), float(cfg["size_y"])):
            raise ValueError("Double-tip detection requires a 20 × 20 nm scan")
    elif not assume_20nm:
        raise ValueError("Missing matching JSON. Use --assume-20nm only for verified 20 nm scans.")
    stream = io.BytesIO(raw)
    with zipfile.ZipFile(stream) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_FRAME_BYTES:
            raise ValueError("Uncompressed NPZ exceeds the frame size limit")
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as data:
        names = data["channel_names"].tolist()
        if not isinstance(names, list) or names.count("Z") != 1:
            raise ValueError("Expected exactly one Z channel")
        return data[f"channel_{names.index('Z'):03d}"]


def scan_files(path: Path) -> Iterator[tuple[str, bytes, bytes | None]]:
    if path.suffix.lower() == ".npz":
        meta = path.with_suffix(".json")
        if path.stat().st_size > MAX_FRAME_BYTES or (meta.exists() and meta.stat().st_size > MAX_FRAME_BYTES):
            raise ValueError("File exceeds the frame size limit")
        yield path.stem, path.read_bytes(), meta.read_bytes() if meta.exists() else None
        return
    if path.suffix.lower() != ".zip":
        raise ValueError("Provide an NPZ file or a ZIP containing NPZ files")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for info in archive.infolist():
            if not info.filename.lower().endswith(".npz"):
                continue
            item = PurePosixPath(info.filename)
            meta = item.with_suffix(".json").as_posix()
            if info.file_size > MAX_FRAME_BYTES or (meta in names and archive.getinfo(meta).file_size > MAX_FRAME_BYTES):
                raise ValueError(f"{item.name} exceeds the frame size limit")
            yield item.stem, archive.read(info), archive.read(meta) if meta in names else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Raw NPZ or ZIP")
    parser.add_argument("-o", type=Path, required=True, help="New output CSV. Existing files are preserved.")
    parser.add_argument("--assume-20nm", action="store_true", help="Confirm a 20 nm field when matching JSON files are missing")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--profile", choices=TIP_PROFILES, default=TIP_PROFILES[0])
    choice.add_argument("--weights", type=Path, help="Local DINOv3 .pt or legacy texture .npz weights")
    args = parser.parse_args()
    if args.o.suffix.lower() != ".csv" or args.o.exists():
        parser.error("Choose a new .csv path")
    cv2.setNumThreads(1)
    if args.weights is None:
        model = bundled_double_tip(args.profile)
    elif args.weights.suffix.lower() == ".npz":
        model = TextureModel(args.weights)
    else:
        model = DoubleTipModel(args.weights)
    fields = ["scan_id", "prediction", "score", "status"]
    result = []
    errors = 0
    for name, raw, meta in scan_files(args.input):
        row = {"scan_id": "'" + name if name.startswith(("=", "+", "-", "@", "\t", "\r")) else name}
        try:
            score = model.score(load_z(raw, meta, args.assume_20nm))
            row["prediction"] = "double_tip" if score > model.cutoff else "normal"
            row["score"] = f"{score:.6f}"
            row["status"] = "scored"
        except (ValueError, KeyError, TypeError, zipfile.BadZipFile, OSError) as exc:
            row["status"] = f"skipped, {exc}"
            errors += 1
        result.append(row)
    if not result:
        parser.error("No NPZ files found")
    with args.o.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)
    print(f"Scored {len(result)-errors}, skipped {errors}. Saved to {args.o}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
