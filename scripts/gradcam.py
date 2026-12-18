"""Grad-CAM error analysis on test crops: where does the evidence sit, per attack type?

For each attack type (and genuine), a fixed random sample of test crops is
explained: attacks by the evidence *for attack*, genuine images by the evidence
*for genuine*. Errors at the frozen val threshold get their own groups: genuine
users rejected (what looked like an attack) and attacks accepted (what looked
genuine). Only mean heatmaps are written, so no face can be recovered from the
figure. Runs on CPU.

    python scripts/gradcam.py runs/debiased_mnv3s --compare runs/baseline_mnv3s
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from kyc_liveness.data.packed import PackReader
from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.eval.gradcam import GradCAM, face_mask, face_share
from kyc_liveness.models.backbone import build_model
from kyc_liveness.train.callbacks import load_checkpoint
from kyc_liveness.train.config import load_dotenv

ORDER = ["live", "photo", "poster", "a4", "face_mask", "upper_body_mask", "region_mask",
         "pc", "pad", "phone", "3d_mask"]


def load_model(run_dir: Path):
    state = load_checkpoint(run_dir / "best.pt")
    cfg = state["config"]
    model = build_model(cfg["model"]["name"], pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model, cfg


def groups(scores: pd.DataFrame, t: float, per_type: int, seed: int) -> dict[str, pd.DataFrame]:
    out = {}
    for name in ORDER:
        g = scores[scores.attack_name == name]
        out[name] = g.sample(min(per_type, len(g)), random_state=seed)
    out["error: genuine rejected"] = scores[(scores.is_spoof == 0) & (scores.score >= t)]
    out["error: attack accepted"] = scores[(scores.is_spoof == 1) & (scores.score < t)]
    return out


def explain(model, pack: PackReader, rows: pd.DataFrame, size: int, batch: int = 32):
    cam = GradCAM(model, model.backbone.features[-1])
    tf = eval_transform(size)
    cams = []
    for i in range(0, len(rows), batch):
        part = rows.iloc[i:i + batch]
        x = torch.stack([tf(Image.open(io.BytesIO(pack.read(int(p)))).convert("RGB"))
                         for p in part.pack_pos])
        # explain the evidence for the label the model gave: attack (+1) or genuine (-1)
        sign = torch.tensor(np.where(part.score >= 0.5, 1.0, -1.0), dtype=torch.float32)
        c, _ = cam(x, sign, size=size)
        cams.append(c)
    return torch.cat(cams) if cams else torch.zeros(0, size, size)


def analyse(run_dir: Path, per_type: int, seed: int) -> tuple[dict, dict]:
    model, cfg = load_model(run_dir)
    report = json.loads((run_dir / "report.json").read_text())
    t = report["thresholds_from_val"]["apcer0.01"]
    scores = pd.read_csv(run_dir / "scores_test.csv", keep_default_na=False)
    import os

    pack = PackReader(Path(os.path.expandvars(cfg["data"]["packs"])) / "test")
    size = cfg["data"]["image_size"]
    mask = face_mask(size)
    stats, means = {}, {}
    for name, rows in groups(scores, t, per_type, seed).items():
        if rows.empty:
            continue
        cams = explain(model, pack, rows, size)
        share = face_share(cams, mask).numpy()
        rng = np.random.default_rng(seed)
        boot = [share[rng.integers(0, len(share), len(share))].mean() for _ in range(1000)]
        stats[name] = {"n": len(rows), "face_share": float(share.mean()),
                       "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
        means[name] = cams.mean(0).numpy()
        print(f"{run_dir.name:16s} {name:24s} n={len(rows):4d} face share {share.mean():.2f}")
    return {"threshold": t, "uniform_face_share": float(mask.float().mean()),
            "groups": stats}, means


def figure(means: dict, stats: dict, size: int, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    names = list(means)
    cols = 7
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.45))
    side = size / 1.5
    lo = (size - side) / 2
    for ax, name in zip(axes.flat, names, strict=False):
        ax.imshow(means[name], cmap="Blues", vmin=0, vmax=means[name].max())
        ax.add_patch(Rectangle((lo, lo), side, side, fill=False, ls="--", lw=1, ec="#444"))
        g = stats["groups"][name]
        label = name.replace("error: ", "").replace("_", " ")
        ax.set_title(f"{label}\nface {100 * g['face_share']:.0f}% · n={g['n']}", fontsize=8.5,
                     color="#b00020" if name.startswith("error") else "#222")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Mean Grad-CAM over test crops (no face pixels). Dashed box = face; "
             f"outside it = context. A uniform map puts {100 * stats['uniform_face_share']:.0f}% "
             "inside the box.", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--compare", type=Path, nargs="*", default=[])
    ap.add_argument("--per-type", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()

    load_dotenv()
    torch.set_num_threads(args.threads)
    result = {}
    for run in [args.run_dir, *args.compare]:
        stats, means = analyse(run, args.per_type, args.seed)
        result[run.name] = stats
        figure(means, stats, 224, f"Where the evidence sits: {run.name}",
               args.out / "figures" / f"gradcam_{run.name}.png")
    (args.out / "gradcam.json").write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
