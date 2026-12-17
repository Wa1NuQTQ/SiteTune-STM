"""使用同格式的人工标注包训练新的抗干扰纹理分类器，不覆盖原模型。"""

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

from sitetune_stm.ai.double_tip import MAX_FRAME_BYTES, load_z, model_input, texture_features


def augment(z: np.ndarray, seed: int) -> Iterator[np.ndarray]:
    """每个扰动只施加给训练图，保留其原始标签。"""
    rng = np.random.default_rng(seed)
    scale = np.ptp(np.percentile(z, (1, 99)))
    y = int(rng.integers(93, 420))
    dx, dy = rng.uniform(3., 16.) * rng.choice([-1, 1]), rng.uniform(-3., 3.)
    shifted = z.copy()
    matrix = np.array([[1., 0., dx], [0., 1., dy]], dtype="f")
    shifted[y:] = cv2.warpAffine(
        z, matrix, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )[y:]
    yield shifted

    lines = z.copy()
    for _ in range(int(rng.integers(1, 5))):
        y = int(rng.integers(15, 480))
        left = int(rng.integers(0, 120))
        right = int(rng.integers(195, 510))
        lines[y:y + int(rng.integers(1, 5)), left:right] += rng.choice([1, -1]) * rng.uniform(.18, .9) * scale
    yield lines

    x, y = rng.uniform(70, 445, 2)
    yy, xx = np.mgrid[:512, :512].astype("f")
    region = np.exp(-((xx - x)**2 + (yy - y)**2) / float(rng.uniform(450., 2000.)))
    yield z * (1 - region) + np.percentile(z, 3) * region

    noise = z.copy()
    noise += rng.standard_normal(z.shape).astype("f") * (scale * rng.uniform(.003, .018))
    yield noise


def read_labels(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, labels, groups = [], [], []
    seen = set()
    with zipfile.ZipFile(path) as pack:
        def read(name: str) -> bytes:
            if pack.getinfo(name).file_size > MAX_FRAME_BYTES:
                raise ValueError(f"{name} 过大")
            return pack.read(name)

        rows = list(csv.DictReader(io.StringIO(read("labels.csv").decode("utf-8-sig"), newline="")))
        rows.sort(key=lambda row: row["created_at"])
        for i, row in enumerate(rows):
            name = row["scan_id"]
            meta = read(row["metadata_file"])
            data = json.loads(meta.decode("utf-8-sig"))
            if not name or name in seen or name != data["scan_id"] or row["label"] not in ("good", "bad"):
                raise ValueError(f"图号或标签无效，{name}")
            seen.add(name)
            group = data["grid_context"].get("coordinate_id") or row["run_ids"]
            if not group:
                raise ValueError(f"缺少采集分组，{name}")
            groups.append(group)
            labels.append(int(row["label"] == "bad"))
            if PurePosixPath(row["raw_file"]).stem != name:
                raise ValueError(f"原始数据与标注图号不符，{name}")
            z = model_input(load_z(read(row["raw_file"]), meta))
            sample = [texture_features(z)]
            sample.extend(texture_features(frame) for frame in augment(z, 864395 + i))
            features.append(sample)
            if (i + 1) % 50 == 0:
                print(f"提取图像特征 {i + 1}/{len(rows)}", flush=True)
    return np.array(features), np.array(labels), np.array(groups)


def fit(features: np.ndarray, labels: np.ndarray) -> dict:
    # 先按增强类型展开，每一块的标签顺序与原始图一致。
    matrix = np.vstack(features.transpose(1, 0, 2))
    y = np.tile(labels, features.shape[1])
    center = matrix.mean(0)
    spread = np.maximum(.005, matrix.std(0))
    x = np.clip((matrix - center) / spread, -6, 6)
    bias = y.mean()
    penalty = x.shape[1] * features.shape[1]
    weight = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (y - bias))
    return dict(center=center, spread=spread, weight=weight, bias=bias)


def choose_cutoff(features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> float:
    """同一坐标的原图和增强图一起留出，仅用留出组原图选阈值。"""
    groups_set = np.unique(groups)
    if len(groups_set) < 2:
        raise ValueError("至少需要两个独立采集组")
    scores = np.empty(len(labels))
    for group in groups_set:
        use = groups != group
        if len(np.unique(labels[use])) != 2:
            raise ValueError("每次留出一个采集组后，训练数据仍需包含正常和重影两类")
        model = fit(features[use], labels[use])
        x = (features[~use, 0] - model["center"]) / model["spread"]
        scores[~use] = np.clip(x, -6, 6) @ model["weight"] + model["bias"]
    options = np.arange(1, 100) / 100
    flags = scores[:, None] > options
    balanced = (flags[labels == 1].mean(0) + 1 - flags[labels == 0].mean(0)) / 2
    acc = (flags == labels[:, None]).mean(0)
    # 先最大化两类召回率的均值，再比较准确率。平分时取更高阈值以少报重影。
    return float(options[np.lexsort((options, acc, balanced))[-1]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="包含 labels.csv 及配套 NPZ、JSON 的人工标注包")
    parser.add_argument("-o", type=Path, required=True, help="新建纹理权重 .npz")
    args = parser.parse_args()
    if args.o.suffix.lower() != ".npz" or args.o.exists():
        parser.error("请使用尚不存在的 .npz 模型路径")
    cv2.setNumThreads(1)
    features, y, groups = read_labels(args.archive)
    cutoff = choose_cutoff(features, y, groups)
    model = fit(features, y)
    with args.o.open("xb") as fp:
        np.savez(fp, **model, cutoff=cutoff)
    print(f"共 {len(y)} 张实图，{len(np.unique(groups))} 个采集组。阈值 {cutoff:.2f}，权重已保存到 {args.o}")


if __name__ == "__main__":
    main()
