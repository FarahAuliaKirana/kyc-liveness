"""Calibrate the serving front-end on validation images (never test).

1. Detector alignment: run the serving detector on original val images, compare
   its boxes with the dataset's RetinaFace boxes, and store the median ratio and
   centre offset so serving crops match training crops (train/serve skew).
   Then check it worked: score the same images with (a) the training crop,
   (b) the naive detector crop, (c) the aligned detector crop.
2. Quality gate: place blur / brightness thresholds at a fixed false-retry rate
   on clean genuine images, and report how many degraded genuine images
   (blur, low light) they catch.

Single process, no DataLoader workers: it is meant to run beside training.

    python scripts/calibrate_serving.py runs/debiased_mnv3s --images 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from kyc_liveness.data.face_crop import read_bbox, square_crop_box, to_image_coords
from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.eval.report import operating_thresholds
from kyc_liveness.eval.robustness import Blur, LowLight
from kyc_liveness.models.backbone import build_model
from kyc_liveness.serve.detector import HaarFaceDetector, aligned_crop, calibrate
from kyc_liveness.serve.quality import QualityThresholds, brightness, sharpness
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv

FALSE_RETRY = 0.02  # share of clean genuine selfies we accept sending back for a retake


def _resize(crop: Image.Image) -> Image.Image:
    return crop.resize((256, 256), Image.Resampling.BICUBIC)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--images", type=int, default=600, help="half live, half spoof")
    ap.add_argument("--out", type=Path, default=Path("serving/calibration.json"))
    args = ap.parse_args()

    load_dotenv()
    torch.set_num_threads(2)
    state = load_checkpoint(args.run_dir / "best.pt")
    cfg = state["config"]
    model = build_model(cfg["model"]["name"], pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    tf = eval_transform(cfg["data"]["image_size"])
    manifest = pd.read_csv(cfg["data"]["manifest"], dtype={"subject": str},
                           keep_default_na=False)
    root = Path(cfg["data"]["manifest"]).parent
    val = manifest[manifest.split == "val"]
    half = args.images // 2
    sample = pd.concat([g.sample(half, random_state=0) for _, g in val.groupby("is_spoof")])

    detector = HaarFaceDetector()
    recs, pairs = [], []
    for row in sample.itertuples():
        with Image.open(root / row.path) as im:
            image = im.convert("RGB")
        w, h = image.size
        rb = read_bbox(root / row.bbox_path)
        if rb is None:
            continue
        ref = to_image_coords(rb, w, h)
        det = detector(image)
        rec = {"path": row.path, "is_spoof": row.is_spoof, "detected": det is not None,
               "ref": ref, "det": det.box if det else None, "n_faces": det.n_faces if det else 0}
        if det is not None:
            cx, cy = det.box.left + det.box.width / 2, det.box.top + det.box.height / 2
            rec["same_face"] = (ref.left <= cx <= ref.left + ref.width
                                and ref.top <= cy <= ref.top + ref.height)
            if rec["same_face"]:
                pairs.append((det.box, ref))
        recs.append(rec)
    align = calibrate(pairs)
    print("alignment", align)

    def score(crops: list[Image.Image]) -> np.ndarray:
        with torch.inference_mode():
            x = torch.stack([tf(_resize(c)) for c in crops])
            return torch.sigmoid(torch.cat([model(b) for b in x.split(64)])).numpy()

    ok = [r for r in recs if r["detected"] and r["same_face"]]
    crops = {"train_crop": [], "naive_detector": [], "aligned_detector": []}
    quality = {"clean": [], "blur_r1.5": [], "low_light": []}
    live_crops = {k: [] for k in quality}
    for r in ok:
        with Image.open(root / r["path"]) as im:
            image = im.convert("RGB")
        w, h = image.size
        crops["train_crop"].append(image.crop(square_crop_box(r["ref"], 1.5, w, h)))
        crops["naive_detector"].append(image.crop(square_crop_box(r["det"], 1.5, w, h)))
        crops["aligned_detector"].append(aligned_crop(image, r["det"], align))
        if not r["is_spoof"]:
            for name, deg in [("clean", None), ("blur_r1.5", Blur(1.5)), ("low_light", LowLight())]:
                img = deg(image) if deg else image
                c = aligned_crop(img, r["det"], align)
                quality[name].append((sharpness(c), brightness(c)))
                live_crops[name].append(c)
    y = np.array([r["is_spoof"] for r in ok])
    scores = {k: score(v) for k, v in crops.items()}
    skew = {k: {"auc": float(roc_auc_score(y, s)),
                "corr_with_train_crop": float(np.corrcoef(scores["train_crop"], s)[0, 1]),
                "mean_abs_diff": float(np.abs(scores["train_crop"] - s).mean())}
            for k, s in scores.items()}

    clean = np.array(quality["clean"])
    t = QualityThresholds(
        min_sharpness=float(np.quantile(clean[:, 0], FALSE_RETRY)),
        min_brightness=float(np.quantile(clean[:, 1], FALSE_RETRY / 2)),
        max_brightness=float(np.quantile(clean[:, 1], 1 - FALSE_RETRY / 2)),
    )

    def flagged(name: str) -> np.ndarray:
        q = np.array(quality[name])
        return ((q[:, 0] < t.min_sharpness) | (q[:, 1] < t.min_brightness)
                | (q[:, 1] > t.max_brightness))

    def caught(name: str) -> float:
        return float(flagged(name).mean())

    # What the gate is for: genuine images the MODEL would wrongly reject. Of those,
    # how many does the gate turn into a retry before the model ever sees them?
    val_scores = pd.read_csv(args.run_dir / "scores_val.csv", keep_default_na=False)
    t_reject = operating_thresholds(val_scores)["apcer0.01"]
    rescue = {}
    for name in quality:
        rejected = score(live_crops[name]) >= t_reject
        rescue[name] = {
            "model_false_reject_rate": float(rejected.mean()),
            "share_of_those_caught_by_gate": (float(flagged(name)[rejected].mean())
                                              if rejected.any() else None),
            "false_reject_after_gate": float((rejected & ~flagged(name)).mean()),
        }

    det_rate = pd.DataFrame(recs).groupby("is_spoof").detected.mean()
    report = {
        "source": "val split, original images", "images": len(recs),
        "detection_rate": {"live": float(det_rate.get(0, np.nan)),
                           "spoof": float(det_rate.get(1, np.nan))},
        "wrong_face_rate": float(np.mean([not r["same_face"] for r in recs if r["detected"]])),
        "alignment": align.__dict__, "crop_skew": skew,
        "quality_thresholds": t.to_dict(),
        "genuine_retry_rate": {k: caught(k) for k in quality},
        "threshold_apcer1_from_val": t_reject,
        "gate_vs_model_errors": rescue,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
