"""Score val and test with a trained checkpoint and write the evaluation report.

Outputs in the run directory:
    scores_val.csv, scores_test.csv   one row per image with metadata + score
    report.json                       thresholds, headline metrics with CIs, breakdowns

Usage:
    python scripts/evaluate.py runs/baseline_mnv3s [--checkpoint best.pt]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from kyc_liveness.data.packed import PackedLivenessDataset
from kyc_liveness.data.protocols import hold_out_attacks
from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.eval.metrics import eer
from kyc_liveness.eval.report import breakdown, calibration, headline, operating_thresholds
from kyc_liveness.models.backbone import build_model
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv
from kyc_liveness.train.loop import predict

BREAKDOWNS = ["attack_name", "attack_group", "illumination", "environment", "sensor_quality"]


def score_split(model, manifest, packs: Path, split: str, size: int, device) -> pd.DataFrame:
    ds = PackedLivenessDataset(manifest, packs / split, split, eval_transform(size))
    loader = DataLoader(ds, batch_size=256, num_workers=8, persistent_workers=False)
    idx, scores, _ = predict(model, loader, device, amp=device.type == "cuda")
    return ds.frame.iloc[idx].assign(score=scores).reset_index(drop=True)


def unseen_summary(test: pd.DataFrame, threshold: float, groups: list[str]) -> dict:
    """APCER on the held-out attacks at the val threshold, and EER of live vs those attacks."""
    unseen = test[test.attack_group.isin(groups)]
    seen = test[(test.is_spoof == 1) & ~test.attack_group.isin(groups)]
    live = test[test.is_spoof == 0]
    both = pd.concat([live, unseen])
    return {
        "apcer_unseen": float((unseen.score < threshold).mean()),
        "apcer_seen": float((seen.score < threshold).mean()),
        "eer_live_vs_unseen": eer(both.score, both.is_spoof)[0],
        "unseen_images": len(unseen),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    load_dotenv()
    state = load_checkpoint(args.run_dir / args.checkpoint)
    cfg = state["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], pretrained=False)
    model.load_state_dict(state["model"])
    model.to(device)

    manifest = pd.read_csv(cfg["data"]["manifest"], dtype={"subject": str},
                           keep_default_na=False)
    held_out = cfg["data"].get("exclude_attack_groups", [])
    if held_out:  # val must match training: no held-out attacks in threshold choice
        manifest = hold_out_attacks(manifest, held_out)
    packs = Path(cfg["data"]["packs"])
    scores = {}
    size = cfg["data"]["image_size"]
    for split in ("val", "test"):
        scores[split] = score_split(model, manifest, packs, split, size, device)
        scores[split].to_csv(args.run_dir / f"scores_{split}.csv", index=False)

    val, test = scores["val"], scores["test"]
    thresholds = operating_thresholds(val)
    report = {"checkpoint": args.checkpoint, "epoch": state["epoch"],
              "thresholds_from_val": thresholds, "test": {}, "breakdowns": {}}
    for name, t in thresholds.items():
        report["test"][f"at_val_{name}"] = headline(test, t, n_boot=args.n_boot)
    main_t = thresholds["apcer0.01"]
    for col in BREAKDOWNS:
        report["breakdowns"][col] = breakdown(test, main_t, col).to_dict(orient="records")
    ece, _ = calibration(test)
    report["test_ece"] = ece
    if held_out:
        report["unseen"] = unseen_summary(test, main_t, held_out)
        print(f"UNSEEN attacks {held_out}: {report['unseen']}")

    (args.run_dir / "report.json").write_text(json.dumps(report, indent=2))
    h = report["test"]["at_val_apcer0.01"]
    print(f"threshold (val, APCER<=1%): {main_t:.4f}")
    for k in ("apcer_max", "bpcer", "acer", "eer"):
        v = h[k]
        print(f"test {k:9s} {v['value']:.4f}  95% CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
    print(f"test BPCER@APCER1% (threshold tuned on test, upper bound): "
          f"{h['bpcer_at_apcer1_test_tuned']:.4f}")
    print(f"test ECE {ece:.4f}")
    for col in BREAKDOWNS:
        print(f"\n{col}\n" + breakdown(test, main_t, col).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
