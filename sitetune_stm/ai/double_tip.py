"""围栏重影离线识别。只处理 20 nm、512 × 512 的 DBPE Z 通道，输出分数和判断。"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from sitetune_stm.science.leveling import subtract_plane

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "assets" / "double_tip.npz"
MAX_FRAME_BYTES = 48 * 1024 * 1024


def texture_features(z: np.ndarray) -> np.ndarray:
    """从原始 Z 高度图提取 131 个空间统计量和 104 个径向频谱统计量。"""
    if z.shape != (512, 512) or z.dtype.kind != "f" or not np.isfinite(z).all():
        raise ValueError("需要 512 × 512 的有效浮点 Z 图")
    corrected = subtract_plane(z).astype("f")
    low, high = np.percentile(corrected, (1, 99))
    if not np.isfinite(corrected).all() or high <= low:
        raise ValueError("Z 图没有足够的有效对比度")
    image = np.clip(np.round((corrected - low) * 255 / (high - low)), 0, 255).astype("uint8")

    # 在统一尺寸下统计亮度、梯度和不同尺度的局部高度差。
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    contrast = small.std()
    if contrast <= 0:
        raise ValueError("没有可用的图像纹理")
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

    # 加窗后按空间频率半径统计幅度，减少对组装朝向的依赖。
    win = np.hanning(512)
    low, high = np.percentile(image, (1, 99))
    if high <= low:
        raise ValueError("无法估计频谱对比度")
    scaled = (image.astype("f") - low) / (high - low)
    signal = (scaled - scaled.mean()) * np.sqrt(win[:, None] * win[None, :])
    log_amplitude = np.log(1.e-6 + np.abs(np.fft.fftshift(np.fft.fft2(signal))))
    coord = np.arange(512) - 256
    radius = np.rint(np.sqrt(coord[:, None]**2 + coord[None, :]**2)).astype(int).ravel()
    count = np.maximum(1, np.bincount(radius))
    mean = np.bincount(radius, weights=log_amplitude.ravel()) / count
    variance = np.bincount(radius, weights=(log_amplitude**2).ravel()) / count - mean**2
    # 训练与推理都使用同一段频率，4–55 周期/视野。
    band = slice(4, 56)
    values.extend([mean[band], np.sqrt(np.maximum(0, variance[band]))])
    return np.concatenate(values)


class DoubleTipModel:
    """离线判读 20 nm DBPE 原图。岭回归得分超过模型阈值时提示重影。"""

    def __init__(self, path: Path = DEFAULT_WEIGHTS):
        with np.load(path, allow_pickle=False) as data:
            self.center = data["center"]
            self.spread = data["spread"]
            self.weight = data["weight"]
            self.bias = float(data["bias"])
            self.cutoff = float(data["cutoff"])
        if any(a.shape != (235,) for a in (self.center, self.spread, self.weight)):
            raise ValueError("纹理模型特征维数不符")
        params = np.r_[self.center, self.spread, self.weight, self.bias, self.cutoff]
        if not np.isfinite(params).all() or np.any(self.spread <= 0):
            raise ValueError("纹理权重或标准化参数无效")

    def score(self, z: np.ndarray) -> float:
        values = np.clip((texture_features(z) - self.center) / self.spread, -6, 6)
        return float(values @ self.weight + self.bias)


def load_z(raw: bytes, metadata: bytes | None, assume_20nm: bool = False) -> np.ndarray:
    if metadata is not None:
        cfg = json.loads(metadata.decode("utf-8-sig"))["config"]
        for key in ("size_x", "size_y"):
            if not np.isclose(float(cfg[key]) * 1.e9, 20, atol=.01, rtol=0):
                raise ValueError("该模型仅验证过 20 nm × 20 nm 的扫描")
    elif not assume_20nm:
        raise ValueError("缺少同名 JSON，确认视野为 20 nm 后可用 --assume-20nm")
    stream = io.BytesIO(raw)
    with zipfile.ZipFile(stream) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_FRAME_BYTES:
            raise ValueError("单个 NPZ 解压后过大")
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as data:
        names = data["channel_names"].tolist()
        if not isinstance(names, list) or names.count("Z") != 1:
            raise ValueError("需要一个明确的 Z 通道")
        return data[f"channel_{names.index('Z'):03d}"]


def scan_files(path: Path) -> Iterator[tuple[str, bytes, bytes | None]]:
    if path.suffix.lower() == ".npz":
        meta = path.with_suffix(".json")
        if path.stat().st_size > MAX_FRAME_BYTES or (meta.exists() and meta.stat().st_size > MAX_FRAME_BYTES):
            raise ValueError("文件超过单帧大小限制")
        yield path.stem, path.read_bytes(), meta.read_bytes() if meta.exists() else None
        return
    if path.suffix.lower() != ".zip":
        raise ValueError("请输入 NPZ 文件或包含它们的 ZIP")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for info in archive.infolist():
            if not info.filename.lower().endswith(".npz"):
                continue
            item = PurePosixPath(info.filename)
            meta = item.with_suffix(".json").as_posix()
            if info.file_size > MAX_FRAME_BYTES or (meta in names and archive.getinfo(meta).file_size > MAX_FRAME_BYTES):
                raise ValueError(f"{item.name} 超过单帧大小限制")
            yield item.stem, archive.read(info), archive.read(meta) if meta in names else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="原始 NPZ 或 ZIP")
    parser.add_argument("-o", type=Path, required=True, help="新建结果 CSV，不覆盖已有文件")
    parser.add_argument("--assume-20nm", action="store_true", help="无同名 JSON 时确认该批数据为 20 nm 视野")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="改用自行训练的纹理模型")
    args = parser.parse_args()
    if args.o.suffix.lower() != ".csv" or args.o.exists():
        parser.error("请使用尚不存在的 .csv 结果路径")
    cv2.setNumThreads(1)
    model = DoubleTipModel(args.weights)
    fields = ["图号", "纹理判断", "纹理得分", "状态"]
    result = []
    errors = 0
    for name, raw, meta in scan_files(args.input):
        row = {"图号": "'" + name if name.startswith(("=", "+", "-", "@", "\t", "\r")) else name}
        try:
            score = model.score(load_z(raw, meta, args.assume_20nm))
            row["纹理判断"] = "疑似双针尖" if score > model.cutoff else "未提示重影"
            row["纹理得分"] = f"{score:.6f}"
            row["状态"] = "已判读"
        except (ValueError, KeyError, TypeError, zipfile.BadZipFile, OSError) as exc:
            row["状态"] = f"跳过，{exc}"
            errors += 1
        result.append(row)
    if not result:
        parser.error("输入中找不到 NPZ")
    with args.o.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)
    print(f"已判读 {len(result)-errors} 张，跳过 {errors} 张。结果保存在 {args.o}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
