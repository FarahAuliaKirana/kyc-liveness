"""Calibrate the serving front-end on validation images (never test).

1. Detector alignment: run the serving detector on original val images, compare
   its boxes with the dataset's RetinaFace boxes, and store the median ratio and
   centre offset per detector stage, so serving crops match training crops
   (train/serve skew). Then check it: score the same images with (a) the
   training crop, (b) the naive detector crop, (c) the aligned detector crop.
2. Quality gate: place blur / brightness thresholds at a fixed false-retry rate
   on clean genuine images, and measure how many of the model's false rejects on
   degraded genuine images (blur, low light) the gate turns into retries.
3. Serving-path scores: every val image goes through the real serving path
   (detect -> align -> gate -> score); scores of those that reach the model are
   written to <run>/serving_scores_val.csv, so build_serving.py picks the
   decision thresholds on the score distribution production will actually see.

Single process, no DataLoader workers: it is meant to run beside training.

    python scripts/calibrate_serving.py runs/debiased_mnv3s --images 3000
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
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
from kyc_liveness.serve import quality as q
from kyc_liveness.serve.detector import CropAlignment, aligned_crop, build_detector, calibrate
from kyc_liveness.serve.quality import QualityThresholds
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv

FALSE_RETRY = 0.02    # share of clean genuine selfies we accept sending back for a retake
MIN_STAGE_PAIRS = 30  # below this a stage uses the global alignment
MULTI_FACE_RATIO = 0.5


def _resize(crop: Image.Image) -> Image.Image:
    return crop.resize((256, 256), Image.Resampling.BICUBIC)


def _same_face(det, ref) -> bool:
    cx, cy = det.left + det.width / 2, det.top + det.height / 2
    return ref.left <= cx <= ref.left + ref.width and ref.top <= cy <= ref.top + ref.height


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--images", type=int, default=3000, help="half live, half spoof")
    ap.add_argument("--out", type=Path, default=Path("serving/calibration.json"))
    ap.add_argument("--detector", choices=["haar", "yunet"], default="yunet")
    ap.add_argument("--detector-path", help="YuNet .onnx (opencv_zoo face_detection_yunet)")
    ap.add_argument("--detect-side", type=int, default=480)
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
    sample = pd.concat([g.sample(min(half, len(g)), random_state=0)
                        for _, g in val.groupby("is_spoof")])

    def load(path: str) -> Image.Image:
        with Image.open(root / path) as im:
            return im.convert("RGB")

    def score(crops: list[Image.Image]) -> np.ndarray:
        if not crops:
            return np.array([])
        with torch.inference_mode():
            x = torch.stack([tf(_resize(c)) for c in crops])
            return torch.sigmoid(torch.cat([model(b) for b in x.split(64)])).numpy()

    # ---- pass 1: detect, collect alignment pairs per stage -----------------------
    detector = build_detector(args.detector, args.detector_path, args.detect_side)
    recs, pairs = [], {}
    for row in sample.itertuples():
        image = load(row.path)
        w, h = image.size
        rb = read_bbox(root / row.bbox_path)
        ref = to_image_coords(rb, w, h) if rb is not None else None
        det = detector(image)
        recs.append({"row": row, "ref": ref, "det": det})
        if det is not None and ref is not None and _same_face(det.box, ref):
            pairs.setdefault(det.stage, []).append((det.box, ref))
    everything = [p for ps in pairs.values() for p in ps]
    align = calibrate(everything)
    stage_align = {s: calibrate(ps) for s, ps in pairs.items() if len(ps) >= MIN_STAGE_PAIRS}
    print("alignment", align, "per stage", {s: len(p) for s, p in pairs.items()})

    def align_for(stage: str) -> CropAlignment:
        return stage_align.get(stage, align)

    # ---- pass 2: crops for skew + quality statistics -------------------------------
    ok = [r for r in recs if r["det"] and r["ref"] and _same_face(r["det"].box, r["ref"])]
    skew_crops = {"train_crop": [], "naive_detector": [], "aligned_detector": []}
    live_quality = {"clean": [], "blur_r1.5": [], "low_light": []}
    live_crops = {k: [] for k in live_quality}
    for r in ok:
        image, det, ref = load(r["row"].path), r["det"], r["ref"]
        w, h = image.size
        skew_crops["train_crop"].append(image.crop(square_crop_box(ref, 1.5, w, h)))
        skew_crops["naive_detector"].append(image.crop(square_crop_box(det.box, 1.5, w, h)))
        skew_crops["aligned_detector"].append(aligned_crop(image, det.box, align_for(det.stage)))
        if not r["row"].is_spoof and len(live_crops["clean"]) < 600:
            for name, deg in [("clean", None), ("blur_r1.5", Blur(1.5)), ("low_light", LowLight())]:
                c = aligned_crop(deg(image) if deg else image, det.box, align_for(det.stage))
                live_quality[name].append((q.sharpness(c), q.brightness(c)))
                live_crops[name].append(c)
    y_ok = np.array([r["row"].is_spoof for r in ok])
    skew_scores = {k: score(v) for k, v in skew_crops.items()}
    skew = {k: {"auc": float(roc_auc_score(y_ok, s)),
                "corr_with_train_crop": float(np.corrcoef(skew_scores["train_crop"], s)[0, 1]),
                "mean_abs_diff": float(np.abs(skew_scores["train_crop"] - s).mean())}
            for k, s in skew_scores.items()}
    del skew_crops

    clean = np.array(live_quality["clean"])
    t = QualityThresholds(
        min_sharpness=float(np.quantile(clean[:, 0], FALSE_RETRY)),
        min_brightness=float(np.quantile(clean[:, 1], FALSE_RETRY / 2)),
        max_brightness=float(np.quantile(clean[:, 1], 1 - FALSE_RETRY / 2)),
    )

    def flagged(name: str) -> np.ndarray:
        a = np.array(live_quality[name])
        return ((a[:, 0] < t.min_sharpness) | (a[:, 1] < t.min_brightness)
                | (a[:, 1] > t.max_brightness))

    t_iso = operating_thresholds(pd.read_csv(args.run_dir / "scores_val.csv",
                                             keep_default_na=False))["apcer0.01"]
    rescue = {}
    for name in live_quality:
        rejected = score(live_crops[name]) >= t_iso
        rescue[name] = {
            "genuine_retry_rate": float(flagged(name).mean()),
            "model_false_reject_rate": float(rejected.mean()),
            "share_of_those_caught_by_gate": (float(flagged(name)[rejected].mean())
                                              if rejected.any() else None),
            "false_reject_after_gate": float((rejected & ~flagged(name)).mean()),
        }
    del live_crops

    # ---- pass 3: the real serving path on every sampled image ----------------------
    funnel = {0: Counter(), 1: Counter()}
    reached, crops = [], []
    for r in recs:
        row, det = r["row"], r["det"]
        if det is None:
            funnel[row.is_spoof]["no_face"] += 1
            continue
        if det.second_area_ratio >= MULTI_FACE_RATIO:
            funnel[row.is_spoof]["multiple_faces"] += 1
            continue
        crop = aligned_crop(load(row.path), det.box, align_for(det.stage))
        reasons = q.check(crop, max(det.box.width, det.box.height), t)
        if reasons:
            funnel[row.is_spoof]["quality:" + reasons[0]] += 1
            continue
        funnel[row.is_spoof]["scored"] += 1
        reached.append({"subject": row.subject, "is_spoof": row.is_spoof,
                        "attack_name": row.attack_name, "stage": det.stage})
        crops.append(crop)
    scores = np.concatenate([score(crops[i:i + 256]) for i in range(0, len(crops), 256)])
    serving = pd.DataFrame(reached).assign(score=scores)
    serving.to_csv(args.run_dir / "serving_scores_val.csv", index=False)

    n = {s: int((sample.is_spoof == s).sum()) for s in (0, 1)}
    report = {
        "source": "val split, original images", "images": len(recs),
        "detector": args.detector, "detect_side": args.detect_side,
        # File name only: the committed calibration must not carry local paths.
        "detector_file": Path(args.detector_path).name if args.detector_path else None,
        "detection_stage_pairs": {s: len(p) for s, p in pairs.items()},
        "alignment": align.__dict__,
        "stage_alignment": {s: a.__dict__ for s, a in stage_align.items()},
        "crop_skew": skew,
        "quality_thresholds": t.to_dict(),
        "gate_vs_model_errors_on_genuine": rescue,
        "funnel": {("live" if s == 0 else "spoof"): {k: v / n[s] for k, v in funnel[s].items()}
                   for s in (0, 1)},
        "serving_scores": str(args.run_dir / "serving_scores_val.csv"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("alignment", "stage_alignment", "crop_skew",
                                             "quality_thresholds",
                                             "gate_vs_model_errors_on_genuine", "funnel")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
