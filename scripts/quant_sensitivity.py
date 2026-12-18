"""Which blocks break under INT8? Quantize one block at a time, rest FP32.

Score correlation with FP32 and AUC on a val sample, per block. This is how
MNV3S_KEEP_FLOAT in kyc_liveness/quant/ptq.py was chosen.

    python scripts/quant_sensitivity.py runs/debiased_mnv3s
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from kyc_liveness.data.packed import PackedLivenessDataset
from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.models.backbone import build_model
from kyc_liveness.quant.ptq import quantize_single_block
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--eval", type=int, default=512)
    args = ap.parse_args()

    load_dotenv()
    state = load_checkpoint(args.run_dir / "best.pt")
    cfg = state["config"]
    m = build_model(cfg["model"]["name"], pretrained=False)
    m.load_state_dict(state["model"])
    m.eval()
    manifest = pd.read_csv(cfg["data"]["manifest"], dtype={"subject": str},
                           keep_default_na=False)
    ds = PackedLivenessDataset(manifest, Path(cfg["data"]["packs"]) / "val", "val",
                               eval_transform(cfg["data"]["image_size"]))
    pick = np.random.default_rng(0).choice(len(ds), args.calib + args.eval, replace=False)
    calib = [x for x, _, _ in DataLoader(Subset(ds, pick[: args.calib]), batch_size=32)]
    batches = list(DataLoader(Subset(ds, pick[args.calib:]), batch_size=64))
    y = torch.cat([b[1] for b in batches]).numpy()
    with torch.inference_mode():
        ref = torch.cat([m(b[0]) for b in batches]).numpy()

    blocks = [f"backbone.features.{i}" for i in range(len(m.backbone.features))]
    rows = []
    for block in [*blocks, "backbone.classifier"]:
        q = quantize_single_block(m, block, calib, calib[0][:1])
        with torch.inference_mode():
            out = torch.cat([q(b[0]) for b in batches]).numpy()
        n_params = sum(p.numel() for p in m.get_submodule(block).parameters())
        rows.append({"block": block, "params": n_params,
                     "score_corr": float(np.corrcoef(ref, out)[0, 1]),
                     "auc": float(roc_auc_score(y, out))})
        print(rows[-1])
    print(f"fp32 auc {roc_auc_score(y, ref):.4f}")
    (args.run_dir / "quant_sensitivity.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
