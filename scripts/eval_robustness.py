"""Score the test set under each capture degradation at the frozen val threshold.

Usage:
    python scripts/eval_robustness.py runs/baseline_mnv3s [--subjects 150]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.eval.metrics import eer, pad_metrics
from kyc_liveness.eval.report import SPECIES_COL, operating_thresholds
from kyc_liveness.eval.robustness import CONDITIONS, OriginalImageDataset
from kyc_liveness.models.backbone import build_model
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv
from kyc_liveness.train.loop import predict


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--subjects", type=int, default=150, help="test subjects to use (speed)")
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    args = ap.parse_args()

    load_dotenv()
    state = load_checkpoint(args.run_dir / args.checkpoint)
    cfg = state["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], pretrained=False)
    model.load_state_dict(state["model"])
    model.to(device)

    val = pd.read_csv(args.run_dir / "scores_val.csv", dtype={"subject": str},
                      keep_default_na=False)
    threshold = operating_thresholds(val)["apcer0.01"]
    manifest = pd.read_csv(cfg["data"]["manifest"], dtype={"subject": str},
                           keep_default_na=False)
    test = manifest[manifest.split == "test"]
    keep = sorted(test.subject.unique())[: args.subjects]
    test = test[test.subject.isin(keep)]
    root = Path(cfg["data"]["manifest"]).parent

    rows = []
    for name in args.conditions:
        ds = OriginalImageDataset(test, root, eval_transform(cfg["data"]["image_size"]),
                                  CONDITIONS[name])
        loader = DataLoader(ds, batch_size=128, num_workers=8)
        idx, scores, _ = predict(model, loader, device, amp=device.type == "cuda")
        f = ds.frame.iloc[idx].assign(score=scores)
        m = pad_metrics(f.score, f.is_spoof, f[SPECIES_COL], threshold)
        rows.append({"condition": name, "apcer_max": m.apcer_max, "bpcer": m.bpcer,
                     "acer": m.acer, "eer": eer(f.score, f.is_spoof)[0],
                     "worst_species": max(m.apcer, key=m.apcer.get)})
        print(rows[-1], flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.run_dir / "robustness.csv", index=False)
    (args.run_dir / "robustness.json").write_text(json.dumps(
        {"threshold_from_val": threshold, "test_subjects": len(keep),
         "images": len(test), "results": rows}, indent=2))
    print(out.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
