"""Context-removal test: how much does each attack type lean on what surrounds the face?

Grad-CAM shows print and replay evidence in the corners of the 1.5x crop
(paper edges, screen bezels). An attacker who holds the medium closer removes
that context. Simulated here by cropping the packed 1.5x test crops tighter
around the face (1.5 -> 1.0 x face box) and scoring at the frozen val
threshold. Live images lose the same context, so BPCER is reported too, and
EER shows whether ranking or only the threshold breaks. Runs on CPU.

    python scripts/eval_framing.py runs/debiased_mnv3s --subjects 150
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from kyc_liveness.data.packed import PackReader
from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.eval.metrics import eer, pad_metrics
from kyc_liveness.eval.report import SPECIES_COL
from kyc_liveness.models.backbone import build_model
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv

PACK_SCALE = 1.5  # packs hold square crops of 1.5x the face box


def tighten(img: Image.Image, scale: float) -> Image.Image:
    """Centre crop a PACK_SCALE crop down to ``scale`` x the face box."""
    side = img.width * scale / PACK_SCALE
    lo = (img.width - side) / 2
    return img.crop((lo, lo, lo + side, lo + side))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.5, 1.3, 1.15, 1.0])
    ap.add_argument("--subjects", type=int, default=150)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    load_dotenv()
    torch.set_num_threads(args.threads)
    state = load_checkpoint(args.run_dir / "best.pt")
    cfg = state["config"]
    model = build_model(cfg["model"]["name"], pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    t = json.loads((args.run_dir / "report.json").read_text())["thresholds_from_val"]["apcer0.01"]

    scores = pd.read_csv(args.run_dir / "scores_test.csv", dtype={"subject": str},
                         keep_default_na=False)
    rng = np.random.default_rng(0)
    subjects = rng.choice(sorted(scores.subject.unique()), args.subjects, replace=False)
    test = scores[scores.subject.isin(subjects)].reset_index(drop=True)
    pack = PackReader(Path(os.path.expandvars(cfg["data"]["packs"])) / "test")
    tf = eval_transform(cfg["data"]["image_size"])

    rows = []
    for scale in args.scales:
        out = []
        with torch.inference_mode():
            for i in range(0, len(test), 64):
                part = test.iloc[i:i + 64]
                x = torch.stack([
                    tf(tighten(Image.open(io.BytesIO(pack.read(int(p)))).convert("RGB"), scale))
                    for p in part.pack_pos])
                out.append(torch.sigmoid(model(x)))
        s = torch.cat(out).numpy()
        m = pad_metrics(s, test.is_spoof, test[SPECIES_COL], t)
        row = {"scale": scale, "bpcer": m.bpcer, "apcer_max": m.apcer_max,
               "eer": eer(s, test.is_spoof)[0]}
        row.update({f"apcer_{k}": v for k, v in m.apcer.items()})
        rows.append(row)
        print(f"scale {scale:.2f}: APCER_max {m.apcer_max:.3f} BPCER {m.bpcer:.3f} "
              f"EER {row['eer']:.4f} | " + " ".join(f"{k} {v:.3f}" for k, v in m.apcer.items()))
    df = pd.DataFrame(rows)
    df.to_csv(args.run_dir / "framing.csv", index=False)
    (args.run_dir / "framing.json").write_text(json.dumps({
        "threshold": t, "test_subjects": int(args.subjects), "images": len(test),
        "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
