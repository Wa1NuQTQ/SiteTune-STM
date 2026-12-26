from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sitetune_stm.domain.model import ModelRecord, ModelState
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan
from sitetune_stm.data.molecule_rectangles import DBPE_MOLECULE_CLASSES, OBB_CHECKPOINT


DETECTOR_CHECKPOINT = "detector/detector.pt"
CLASSIFIER_CHECKPOINT = "classifier/classifier_head.pt"


def has_dino_backbone(directory: Path) -> bool:
    return all((directory / name).is_file() for name in (
        "config.json", "preprocessor_config.json", "model.safetensors",
    ))


def supports_dbpe_comparison(model) -> bool:
    categories = getattr(model, "categories", ())
    return all(name in categories for name in DBPE_MOLECULE_CLASSES)


def read_model_manifest(package: Path) -> dict | None:
    try:
        manifest = json.loads((package / "model_manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def scan_source_ids(scan: Scan) -> set[str]:
    """Include the original stability sequence when its frame IDs are known."""
    frame_ids = (scan.preparation or {}).get("frame_ids", ())
    if not isinstance(frame_ids, (tuple, list)):
        frame_ids = ()
    previous = (scan.stability or {}).get("previous_scan_id")
    return {scan.id, *(value for value in (*frame_ids, previous) if isinstance(value, str) and value)}


def scan_image_digest(scan: Scan, channel: str = ANALYSIS_CHANNEL) -> str:
    pixels = scan.channels[channel]
    digest = hashlib.sha256(str(pixels.shape).encode("ascii"))
    digest.update(pixels)
    return digest.hexdigest()


def detection_source_label(checkpoint: Path, scan: Scan) -> str:
    """Describe training provenance without equating a different scan with independent data."""
    try:
        manifest = read_model_manifest(checkpoint.parent.parent)
        if manifest is None:
            return "Training sources unknown"
        sources = manifest["detection_training_sources"]
        scan_ids = sources["scan_ids"]
        image_digests = sources["image_digests"]
        if (not isinstance(scan_ids, list) or not scan_ids
                or not isinstance(image_digests, list) or not image_digests
                or any(not isinstance(value, str) for value in (*scan_ids, *image_digests))
                or sha256_file(checkpoint) != manifest["artifacts"][DETECTOR_CHECKPOINT]):
            return "Training sources unknown"
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        return "Training sources unknown"
    if scan_source_ids(scan).intersection(scan_ids) or scan_image_digest(scan) in image_digests:
        return "Training or related frame"
    return "No matching training source"


def load_molecule_geometry(checkpoint: Path):
    """Open the same per-molecule predictor for preview, targeting and comparison."""
    if checkpoint.name == OBB_CHECKPOINT:
        from sitetune_stm.ai.molecule_obb import MoleculeOBBModel

        return MoleculeOBBModel(checkpoint)
    from sitetune_stm.ai.molecule_masks import MoleculeMaskModel

    model = MoleculeMaskModel()
    model.load(checkpoint)
    return model


def read_training_fingerprint(package: Path) -> str | None:
    try:
        value = (package / "training_fingerprint.txt").read_text(
            encoding="ascii"
        ).strip()
    except (OSError, UnicodeError):
        return None
    if len(value) != 64:
        return None
    try:
        int(value, 16)
    except ValueError:
        return None
    return value


def class_names(model: ModelRecord | None) -> list[str]:
    """Return the labels published in a ready inference package."""
    if (
        model is None
        or model.state is not ModelState.READY
        or model.package_path is None
    ):
        return []
    manifest = read_model_manifest(model.package_path)
    classes = manifest.get("classes") if manifest is not None else None
    if not isinstance(classes, list):
        return []
    return [
        item["name"]
        for item in classes
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and item["name"].strip()
    ]


def detector_class_names(package: Path) -> dict[str, str]:
    """Resolve multiclass YOLO IDs; legacy single-class packages return empty."""
    try:
        manifest = read_model_manifest(package)
        if not manifest or not manifest.get("detector_classes"):
            return {}
        return {item["id"]: item["name"] for item in manifest.get("classes", [])
                if isinstance(item, dict) and isinstance(item.get("id"), str)
                and isinstance(item.get("name"), str)
                and item["id"] in manifest["detector_classes"]}
    except (OSError, UnicodeError, ValueError, TypeError):
        return {}


def write_model_manifest(package: Path, fingerprint: str) -> str | None:
    """Publish an inference package only after its weights and classes agree."""
    try:
        detector = package / DETECTOR_CHECKPOINT
        classifier = package / CLASSIFIER_CHECKPOINT
        for path in (detector, classifier):
            if not is_nonempty_file(path):
                raise ValueError(f"Missing or empty inference checkpoint: {path}")

        classes_payload = json.loads(
            (package / "dino_dataset" / "classes.json").read_text(encoding="utf-8")
        )
        classes = classes_payload["classes"]
        if not isinstance(classes, dict) or not classes:
            raise ValueError("DINO class map is empty or invalid")
        class_ids = sorted(str(class_id) for class_id in classes)
        class_names = [str(classes[class_id]) for class_id in class_ids]

        from ultralytics import YOLO

        names = YOLO(str(detector)).names
        detector_classes = [str(names[index]) for index in range(len(names))]
        if detector_classes != class_ids:
            raise ValueError("YOLO class IDs do not match the training dataset")

        import torch

        head = torch.load(classifier, map_location="cpu", weights_only=True)
        if not isinstance(head, dict):
            raise ValueError("Classifier checkpoint is not a mapping")
        weight, bias = head.get("weight"), head.get("bias")
        head_ids, head_names = head.get("class_ids"), head.get("class_names")
        if (
            not torch.is_tensor(weight)
            or not torch.is_tensor(bias)
            or weight.ndim != 2
            or bias.ndim != 1
            or weight.shape[0] != len(class_ids)
            or bias.shape[0] != len(class_ids)
            or weight.shape[1] == 0
            or not torch.isfinite(weight).all().item()
            or not torch.isfinite(bias).all().item()
            or [str(value) for value in head_ids or []] != class_ids
            or [str(value) for value in head_names or []] != class_names
        ):
            raise ValueError(
                "Classifier weights, dimensions, or class map do not match "
                "the training dataset"
            )

        payload = {
            "format_version": 1,
            "classifier_backbone": head.get("backbone_id", "dinov3-convnext-tiny"),
            "annotation_fingerprint": fingerprint,
            "detector_classes": detector_classes,
            "classes": [
                {"id": class_id, "name": classes[class_id]}
                for class_id in class_ids
            ],
            "artifacts": {
                DETECTOR_CHECKPOINT: sha256_file(detector),
                CLASSIFIER_CHECKPOINT: sha256_file(classifier),
            },
        }
        sources = package / "yolo_dataset" / "training_sources.json"
        if sources.is_file():
            payload["detection_training_sources"] = json.loads(sources.read_text(encoding="utf-8"))
        manifest = package / "model_manifest.json"
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(manifest)
        return None
    except Exception as error:
        return f"Invalid inference package: {type(error).__name__}: {error}"


def has_valid_model_manifest(package: Path | None, fingerprint: str) -> bool:
    if package is None:
        return False
    try:
        manifest = read_model_manifest(package)
        if (
            manifest is None
            or manifest.get("format_version") != 1
            or manifest.get("annotation_fingerprint") != fingerprint
            or not isinstance(manifest.get("classes"), list)
            or not manifest["classes"]
        ):
            return False
        dataset = json.loads(
            (package / "dino_dataset" / "classes.json").read_text(
                encoding="utf-8"
            )
        )
        dataset_classes = dataset.get("classes") if isinstance(dataset, dict) else None
        expected_classes = (
            [
                {"id": class_id, "name": dataset_classes[class_id]}
                for class_id in sorted(dataset_classes)
            ]
            if isinstance(dataset_classes, dict)
            else None
        )
        if (
            read_training_fingerprint(package) != fingerprint
            or manifest["classes"] != expected_classes
        ):
            return False
        if "detector_classes" in manifest and manifest["detector_classes"] != sorted(dataset_classes):
            return False

        expected = (DETECTOR_CHECKPOINT, CLASSIFIER_CHECKPOINT)
        artifacts = manifest.get("artifacts")
        return (
            isinstance(artifacts, dict)
            and set(artifacts) == set(expected)
            and all(
                is_nonempty_file(package / name) and artifacts[name] == sha256_file(package / name)
                for name in expected
            )
        )
    except (
        AttributeError,
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ):
        return False


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False
