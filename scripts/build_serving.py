"""Package a trained run for serving: model (ONNX for FP32) + detector + config.json.

The accept/reject thresholds are the cost-optimal three-way policy chosen on
THIS model's val scores (INT8 scores differ from FP32, so they get their own).
--genuine-accept tightens the accept threshold: at most that share of genuine val
selfies is accepted without a retry (the served model uses 0.9763).
Detector alignment and quality thresholds come from serving/calibration.json
(scripts/calibrate_serving.py).

    python scripts/build_serving.py runs/debiased_20ep_mnv3s --model fp32 --genuine-accept 0.9763
    python scripts/build_serving.py runs/debiased_mnv3s --model int8_mixed

FP32 is exported to ONNX and served by ONNX Runtime (no PyTorch in the image).
The INT8 mixed-precision model cannot be expressed in ONNX and stays TorchScript.

Output (gitignored, weights are derived data): serving/models/<run>_<model>/
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch

from kyc_liveness.decision.cost_model import (
    CostAssumptions,
    best_policy,
    cap_genuine_accept,
    expected_cost,
    outcome_rates,
)
from kyc_liveness.models.backbone import build_model
from kyc_liveness.quant.ptq import export_onnx
from kyc_liveness.serve.detector import CropAlignment
from kyc_liveness.serve.quality import QualityThresholds
from kyc_liveness.serve.service import ServingConfig, file_sha256
from kyc_liveness.train.callbacks import load_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--model", choices=["fp32", "int8_mixed"], default="fp32")
    ap.add_argument("--calibration", type=Path, default=Path("serving/calibration.json"))
    ap.add_argument("--out-root", type=Path, default=Path("serving/models"))
    ap.add_argument("--detector-path", type=Path, help="YuNet .onnx used in calibration")
    ap.add_argument("--genuine-accept", type=float,
                    help="cap on the share of genuine val scores accepted without a retry")
    args = ap.parse_args()

    state = load_checkpoint(args.run_dir / "best.pt")
    cfg = state["config"]
    out = args.out_root / f"{args.run_dir.name}_{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    size = cfg["data"]["image_size"]
    if args.model == "fp32":
        model_file = "model.onnx"
        model = build_model(cfg["model"]["name"], pretrained=False)
        model.load_state_dict(state["model"])
        export_onnx(model.eval(), torch.zeros(1, 3, size, size), out / model_file)
        (out / "model.ts").unlink(missing_ok=True)  # older packages served TorchScript
    else:
        model_file = "model.ts"
        ts = args.run_dir / f"model_{args.model}.ts"
        if not ts.exists():
            raise SystemExit(f"{ts} missing: run scripts/quantize.py first")
        shutil.copyfile(ts, out / model_file)

    # Preferred: val scores through the real serving path (Haar crop, quality gate),
    # written by calibrate_serving.py for the FP32 model. Fallback: packed-crop scores.
    scores_path = args.run_dir / f"scores_val_{args.model}.csv"
    if args.model == "fp32":
        serving_path = args.run_dir / "serving_scores_val.csv"
        scores_path = serving_path if serving_path.exists() else args.run_dir / "scores_val.csv"
    val = pd.read_csv(scores_path, keep_default_na=False)
    policy, cost = best_policy(val.score, val.is_spoof, CostAssumptions(), three_way=True)
    if args.genuine_accept:
        policy = cap_genuine_accept(policy, val.score, val.is_spoof, args.genuine_accept)
        cost = expected_cost(outcome_rates(val.score, val.is_spoof, policy), CostAssumptions())

    calib = json.loads(args.calibration.read_text())
    detector = calib.get("detector", "haar")
    detector_path = None
    if detector == "yunet":  # ship the detector next to the model: one folder to mount
        if not args.detector_path:
            raise SystemExit(f"--detector-path required (calibrated with {calib['detector_file']})")
        src = args.detector_path
        detector_path = "yunet.onnx"
        shutil.copyfile(src, out / detector_path)
    sha = file_sha256(out / model_file)
    config = ServingConfig(
        model_path=model_file,
        model_version=f"{args.run_dir.name}-{args.model}-{sha[:12]}",
        t_accept=policy.t_accept, t_reject=policy.t_reject,
        image_size=cfg["data"]["image_size"],
        detector=detector, detector_path=detector_path,
        detect_side=calib.get("detect_side", 480),
        alignment=CropAlignment(**calib["alignment"]),
        stage_alignment={k: CropAlignment(**v)
                         for k, v in calib.get("stage_alignment", {}).items()},
        quality=QualityThresholds(**calib["quality_thresholds"]),
    )
    config.save(out / "config.json")
    print(f"{out}: version {config.model_version}, accept < {policy.t_accept:.4f}, "
          f"reject >= {policy.t_reject:.4f} (val cost {1000 * cost:,.0f} IDR / 1000 attempts, "
          f"from {scores_path.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
