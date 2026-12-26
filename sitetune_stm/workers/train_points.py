"""Train one class's pressure-point head from actual clicks and raw scan crops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from sitetune_stm.ai.bias_point_model import (
    backbone_fingerprint, build_point_head, extract_point_features,
    release_point_backbones, sha256_file,
)
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.bias_point import (
    MIN_POINT_SAMPLES, POINT_METHOD, POINT_HEATMAP_SIZE, POINT_INFERENCE_SCALES,
    PointLocalizationError, crop_point_rgb, decode_point_views, point_crop,
    point_heatmap_mask, point_rgb, validate_point_contrast, validate_point_image,
    validate_predicted_point,
)
from sitetune_stm.workers.progress import append_progress
from sitetune_stm.workers.train_dino import _load_scan_channel

TRAINING_VIEWS = 12


def evaluation_split(samples: list[dict]) -> tuple[list[int], list[int], str]:
    groups = sorted({s["scan_id"] for s in samples})
    if len(groups) > 1:
        for group in reversed(groups):
            held = [i for i,s in enumerate(samples) if s["scan_id"] == group]
            train = [i for i,s in enumerate(samples) if s["scan_id"] != group]
            if len(train) >= 2:
                return train,held,"scan_holdout"
    if len(samples) >= 5:
        return list(range(len(samples)-1)),[len(samples)-1],"within_scan_holdout"
    return list(range(len(samples))),list(range(len(samples))),"training_only"


def evaluation_folds(samples: list[dict]) -> list[tuple[list[int], list[int], str]]:
    groups = sorted({sample["scan_id"] for sample in samples})
    if len(groups) < 6:
        return [evaluation_split(samples)]
    # Keep every molecule from the same scan on one side of each split.
    # Scan grouping alone does not establish independence of nearby STM fields.
    folds = []
    for fold in range(3):
        held_groups = set(groups[fold::3])
        held = [i for i, sample in enumerate(samples) if sample["scan_id"] in held_groups]
        train = [i for i, sample in enumerate(samples) if sample["scan_id"] not in held_groups]
        folds.append((train, held, "scan_grouped_3fold"))
    return folds


def augment_point_crop(image: np.ndarray, rng) -> np.ndarray:
    """Change appearance while preserving pixel geometry and orientation labels."""
    gray = image[..., 0].astype(np.float32)/255
    gray = np.power(gray, rng.uniform(.65, 1.5))
    gray = (gray-.5)*rng.uniform(.75, 1.25)+.5+rng.uniform(-.06, .06)
    if rng.random() < .5:
        gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(.3, 1.2))
    gray += rng.normal(0, rng.uniform(0, .018), gray.shape).astype(np.float32)
    # Small row offsets model acquisition noise; severe scratches remain vetoes.
    gray += rng.normal(0, .006, (gray.shape[0], 1)).astype(np.float32)
    return np.repeat(np.clip(gray*255, 0, 255).round().astype(np.uint8)[..., None], 3, axis=2)


def fit_head(views: list[dict], indices: list[int], *, epochs: int, device: str,
             progress_path: Path | None, phase: str, fold: int = 0, folds: int = 0):
    import torch

    torch.manual_seed(20261030)
    head = build_point_head().to(device).train()
    optimizer = torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    rng = np.random.default_rng(20261030)
    selected = [v for v in views if v["training"] and v["sample_index"] in indices]
    if not selected:
        raise ValueError("No site examples")
    yy,xx = torch.meshgrid(torch.arange(POINT_HEATMAP_SIZE,device=device),
                           torch.arange(POINT_HEATMAP_SIZE,device=device),indexing="ij")
    for epoch in range(epochs):
        losses = []
        for _ in range(max(3,int(np.ceil(len(selected)/8)))):
            batch = [selected[i] for i in rng.choice(len(selected),size=min(8,len(selected)),replace=False)]
            features = tuple(torch.stack([v["features"][k] for v in batch]).to(device).float() for k in range(4))
            gray = torch.stack([v["gray"] for v in batch]).to(device).float()
            coords = torch.tensor([v["coordinate"] for v in batch],device=device)
            target = torch.exp(-((xx[None]-coords[:,0,None,None])**2
                                +(yy[None]-coords[:,1,None,None])**2)/(2*1.5**2))
            optimizer.zero_grad()
            prediction = head(features,gray).sigmoid()
            mask = torch.stack([v["mask"] for v in batch]).to(device)
            loss = (((prediction-target).square()*(1+target*80))*mask).sum()/mask.sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite site training loss")
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        append_progress(progress_path,{"stage":"points","phase":phase,"epoch":epoch+1,
                                       "epochs":epochs,"loss":float(np.mean(losses)),
                                       **({"fold":fold,"folds":folds} if fold else {})})
    return head.eval(),float(np.mean(losses))


def evaluate_head(head, views: list[dict], indices: list[int], samples: list[dict], device: str) -> dict:
    import torch

    errors = []
    predictions = []
    for i in indices:
        sample = samples[i]
        expected = sample["point"]
        candidate_views = [v for v in views if v["sample_index"] == i and v["evaluation"]]
        base = candidate_views[0]
        entry = {"annotation_id":sample["annotation_id"], "scan_id":sample["scan_id"], "expected":expected}
        if base["contrast_issue"] is not None:
            predictions.append({**entry, "accepted":False, "reason":base["contrast_issue"]})
            continue
        features = tuple(torch.stack([v["features"][k] for v in candidate_views]).to(device).float()
                         for k in range(4))
        gray = torch.stack([v["gray"] for v in candidate_views]).to(device).float()
        with torch.no_grad():
            scores = head(features,gray).sigmoid().cpu().numpy()
        heatmaps = [np.where(view["mask"].numpy(), score, 0.)
                    for view, score in zip(candidate_views, scores, strict=True)]
        try:
            point, quality = decode_point_views(heatmaps, [v["crop"] for v in candidate_views],
                                                BoundingBox(*sample["bbox"]), base["shape"], consensus=True)
        except PointLocalizationError as error:
            predictions.append({**entry, "accepted":False, "reason":str(error)})
            continue
        error = float(np.hypot(point.u-expected[0],point.v-expected[1]))
        errors.append(error)
        predictions.append({**entry, "accepted":True, "predicted":[point.u,point.v], "error_px":error, **quality})
    report = {"samples":len(indices), "accepted":len(errors), "rejected":len(indices)-len(errors),
              "acceptance_rate":len(errors)/len(indices), "predictions":predictions}
    if errors:
        report.update(mean_error_px=float(np.mean(errors)), p95_error_px=float(np.percentile(errors,95)))
    return report


def train_points(manifest_path: Path, backbone_dir: Path, output: Path, *,
                 epochs: int = 160, progress_path: Path | None = None) -> dict:
    import torch

    if not 1 <= epochs <= 2000:
        raise ValueError("Site training requires 1 to 2,000 epochs")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    samples = payload["samples"]
    if len(samples) < MIN_POINT_SAMPLES or len({s["class_id"] for s in samples}) != 1:
        raise ValueError(f"Label at least {MIN_POINT_SAMPLES} distinct molecules in this class")
    started = time.perf_counter()
    identity = backbone_fingerprint(backbone_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(20261030)
    cache,prepared,views = {},{},[]
    try:
        for i,sample in enumerate(samples):
            raw = _load_scan_channel(sample,cache)
            box = BoundingBox(*sample["bbox"])
            validate_point_image(raw,box)
            point = PixelPoint(*sample["point"])
            validate_predicted_point(point,box,raw.shape)
            if sample["scan_id"] not in prepared:
                prepared[sample["scan_id"]] = point_rgb(raw)
            rgb = prepared[sample["scan_id"]]
            contrast_issue = None
            try:
                validate_point_contrast(rgb, box)
            except PointLocalizationError as error:
                contrast_issue = str(error)
            crops,images,coordinates = [],[],[]
            for j in range(TRAINING_VIEWS):
                crop = point_crop(box) if j == 0 else point_crop(box,rng.uniform(.7,1.4),rng.uniform(-.15,.15),rng.uniform(-.15,.15))
                u,v = crop.encode(point)
                if not (0 <= u < POINT_HEATMAP_SIZE and 0 <= v < POINT_HEATMAP_SIZE):
                    crop = point_crop(box); u,v = crop.encode(point)
                image = crop_point_rgb(rgb,crop,normalize=True)
                if j:
                    image = augment_point_crop(image, rng)
                crops.append(crop);images.append(image);coordinates.append((u,v))
            for scale in POINT_INFERENCE_SCALES[1:]:
                crop = point_crop(box, scale=scale)
                crops.append(crop)
                images.append(crop_point_rgb(rgb, crop, normalize=True))
                coordinates.append(crop.encode(point))
            features,gray = extract_point_features(images,backbone_dir,device=device)
            for j in range(len(crops)):
                views.append({"sample_index":i,"training":j<TRAINING_VIEWS,
                              "evaluation":j==0 or j>=TRAINING_VIEWS, "crop":crops[j],
                              "coordinate":coordinates[j],"contrast_issue":contrast_issue,"shape":raw.shape,
                              "features":tuple(f[j].cpu().half() for f in features),"gray":gray[j].cpu().half(),
                              "mask":torch.from_numpy(point_heatmap_mask(crops[j],box))})
            del features,gray
            append_progress(progress_path,{"stage":"points","phase":"features","sample":i+1,"samples":len(samples)})
    finally:
        release_point_backbones()
    folds = evaluation_folds(samples)
    kind = folds[0][2]
    fold_reports = []
    if kind != "training_only":
        for fold_number, (train_indices, test_indices, _) in enumerate(folds, start=1):
            evaluation_head,_ = fit_head(views,train_indices,epochs=epochs,device=device,
                                        progress_path=progress_path,phase="evaluation",
                                        fold=fold_number,folds=len(folds))
            report = evaluate_head(evaluation_head,views,test_indices,samples,device)
            report.update(fold=fold_number, training_samples=len(train_indices))
            fold_reports.append(report)
            del evaluation_head
        predictions = [p for report in fold_reports for p in report["predictions"]]
        errors = [p["error_px"] for p in predictions if p["accepted"]]
        evaluation = {"samples":len(predictions), "accepted":len(errors),
                      "rejected":len(predictions)-len(errors), "acceptance_rate":len(errors)/len(predictions),
                      "predictions":predictions, "folds":fold_reports,
                      "independence":"scan_grouping_does_not_establish_cross_experiment_accuracy"}
        if errors:
            evaluation.update(mean_error_px=float(np.mean(errors)), p95_error_px=float(np.percentile(errors,95)))
    head,loss = fit_head(views,list(range(len(samples))),epochs=epochs,device=device,
                         progress_path=progress_path,phase="training")
    training_error = evaluate_head(head,views,list(range(len(samples))),samples,device)
    if kind == "training_only":
        evaluation = training_error.copy()
    evaluation.update(kind=kind,training_samples=min(len(train) for train, _, _ in folds),
                      scope="separate_holdout_head_before_all_label_refit" if kind != "training_only" else "training_data_only")
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    temporary = output/"point_head.pt.tmp"
    torch.save({key:value.detach().cpu() for key,value in head.state_dict().items()},temporary)
    temporary.replace(output/"point_head.pt")
    metadata = {"method":POINT_METHOD,"fingerprint":payload["fingerprint"],"class_id":samples[0]["class_id"],
                "backbone_fingerprint":identity,"checkpoint_sha256":sha256_file(output/"point_head.pt"),
                "samples":len(samples),"scans":len({s["scan_id"] for s in samples}),
                "epochs":epochs,"loss":loss,"training_error":training_error,"evaluation":evaluation,
                "training_time_seconds":time.perf_counter()-started,
                "augmentation":{"views_per_label":TRAINING_VIEWS,"crop_scale":[.7,1.4],
                                "center_jitter_ratio":.15,"rotation":False,"flip":False,
                                "local_percentile_contrast":[2,98], "gamma":[.65,1.5],
                                "blur_sigma_px":[.3,1.2], "noise_std_max":.018,
                                "row_noise_std":.006},
                "inference":{"minimum_reliable_views":2,"peak_threshold":.35,
                             "confident_disagreement":"reject"}}
    temporary = output/"point_manifest.json.tmp"
    temporary.write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(output/"point_manifest.json")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a SiteTune-STM pressure-point heatmap head")
    parser.add_argument("--manifest",required=True,type=Path)
    parser.add_argument("--backbone",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--epochs",type=int,default=160)
    args = parser.parse_args()
    result = train_points(args.manifest,args.backbone,args.output,epochs=args.epochs,
                          progress_path=args.output/"training_progress.jsonl")
    print(json.dumps({"samples":result["samples"],"model":str(args.output/"point_head.pt")}),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
