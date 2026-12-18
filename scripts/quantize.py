"""Quantize a trained run to INT8 and evaluate it against FP32 on the full val/test splits.

One conversion per process (repeated mixed-precision conversions have crashed
natively with oneDNN), so run once per variant:

    python scripts/quantize.py runs/debiased_mnv3s --variant mixed --with-fp32
    python scripts/quantize.py runs/debiased_mnv3s --variant full

Calibration images come from val (seeded sample); each model's operating
threshold is chosen on its OWN val scores, then applied to test. Outputs in the
run directory (gitignored: weights are derived data):
    model_int8_<variant>.ts, model_fp32.ts, model_fp32.onnx
    scores_{val,test}_<model>.csv, quant_<variant>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from kyc_liveness.data.packed import PackedLivenessDataset
from kyc_liveness.data.protocols import hold_out_attacks
from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.eval.report import headline, operating_thresholds
from kyc_liveness.models.backbone import build_model
from kyc_liveness.quant.ptq import (
    MNV3S_KEEP_FLOAT,
    export_onnx,
    quantize_static,
    save_torchscript,
)
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv

VARIANTS = {"mixed": MNV3S_KEEP_FLOAT, "full": ()}


def score(models: dict[str, torch.nn.Module], ds: PackedLivenessDataset, workers: int,
          ) -> dict[str, pd.DataFrame]:
    """Run every model on the same decoded batches (decode once, score many)."""
    loader = DataLoader(ds, batch_size=64, num_workers=workers)
    out = {name: [] for name in models}
    idx = []
    with torch.inference_mode():
        for x, _, i in loader:
            idx.append(i.numpy())
            for name, m in models.items():
                out[name].append(torch.sigmoid(m(x)).numpy())
    idx_arr = np.concatenate(idx)
    frame = ds.frame.iloc[idx_arr].reset_index(drop=True)
    return {name: frame.assign(score=np.concatenate(s)) for name, s in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--variant", choices=VARIANTS, default="mixed")
    ap.add_argument("--with-fp32", action="store_true", help="also score FP32 on CPU")
    ap.add_argument("--calib", type=int, default=512, help="val images for calibration")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=300)
    args = ap.parse_args()

    load_dotenv()
    torch.set_num_threads(4)
    state = load_checkpoint(args.run_dir / "best.pt", map_location="cpu")
    cfg = state["config"]
    fp32 = build_model(cfg["model"]["name"], pretrained=False)
    fp32.load_state_dict(state["model"])
    fp32.eval()

    manifest = pd.read_csv(cfg["data"]["manifest"], dtype={"subject": str},
                           keep_default_na=False)
    if cfg["data"].get("exclude_attack_groups"):
        manifest = hold_out_attacks(manifest, cfg["data"]["exclude_attack_groups"])
    packs, size = Path(cfg["data"]["packs"]), cfg["data"]["image_size"]
    data = {s: PackedLivenessDataset(manifest, packs / s, s, eval_transform(size))
            for s in ("val", "test")}

    pick = np.random.default_rng(0).choice(len(data["val"]), args.calib, replace=False)
    calib = [x for x, _, _ in DataLoader(Subset(data["val"], pick), batch_size=32,
                                         num_workers=args.workers)]
    example = calib[0][:1]
    name = f"int8_{args.variant}"
    int8 = quantize_static(fp32, calib, example, keep_float=VARIANTS[args.variant])
    save_torchscript(int8, example, args.run_dir / f"model_{name}.ts")
    models = {name: int8}
    if args.with_fp32:
        save_torchscript(fp32, example, args.run_dir / "model_fp32.ts")
        export_onnx(fp32, example, args.run_dir / "model_fp32.onnx")
        models = {"fp32": fp32, **models}

    scores = {s: score(models, data[s], args.workers) for s in ("val", "test")}
    report = {"variant": args.variant, "keep_float": list(VARIANTS[args.variant]),
              "calibration_images": args.calib, "models": {}}
    for m in models:
        for s in ("val", "test"):
            scores[s][m].to_csv(args.run_dir / f"scores_{s}_{m}.csv", index=False)
        t = operating_thresholds(scores["val"][m])["apcer0.01"]
        h = headline(scores["test"][m], t, n_boot=args.n_boot)
        report["models"][m] = {
            "size_mb": (args.run_dir / f"model_{m}.ts").stat().st_size / 1e6,
            "threshold_from_val": t,
            **{k: h[k] for k in ("apcer_max", "bpcer", "acer", "eer")},
        }
        print(m, {k: round(v["value"], 4) if isinstance(v, dict) else round(v, 4)
                  for k, v in report["models"][m].items()})
    if "fp32" in models:
        a, b = scores["test"]["fp32"].score, scores["test"][name].score
        report["agreement_test"] = {
            "score_corr": float(np.corrcoef(a, b)[0, 1]),
            "max_abs_score_diff": float(np.abs(a - b).max()),
            "decision_flips": float(
                ((a >= report["models"]["fp32"]["threshold_from_val"])
                 != (b >= report["models"][name]["threshold_from_val"])).mean()),
        }
        print("agreement", report["agreement_test"])
    (args.run_dir / f"quant_{args.variant}.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
