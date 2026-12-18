"""README figures from run artefacts (aggregate numbers only, no images).

    python scripts/plot_figures.py runs/debiased_mnv3s runs/baseline_mnv3s
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"     # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

CONDITIONS = {
    "clean": "clean",
    "jpeg_q90_all": "JPEG q90",
    "jpeg_q70_all": "JPEG q70",
    "jpeg_q50_all": "JPEG q50",
    "downscale_0.5": "downscale 0.5×",
    "blur_r1.5": "blur r 1.5",
    "low_light": "low light + noise",
    "cheap_phone": "cheap phone",
}


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def robustness(debiased: Path, baseline: Path, out: Path) -> None:
    d = pd.read_csv(debiased / "robustness.csv").set_index("condition")
    b = pd.read_csv(baseline / "robustness.csv").set_index("condition")
    keys = [k for k in d.index if k in b.index]
    labels = [CONDITIONS.get(k, k) for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(keys) + 1.2))
    y = range(len(keys))
    h = 0.36
    bars_b = ax.barh([i - h / 2 - 0.01 for i in y], 100 * b.loc[keys, "apcer_max"], h,
                     color=ORANGE, label="baseline")
    bars_d = ax.barh([i + h / 2 + 0.01 for i in y], 100 * d.loc[keys, "apcer_max"], h,
                     color=BLUE, label="debiased (class-blind JPEG/scale aug)")
    for bars in (bars_b, bars_d):
        for r in bars:
            if r.get_width() >= 10:
                ax.text(r.get_width() + 1, r.get_y() + r.get_height() / 2,
                        f"{r.get_width():.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(y), labels, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("attacks accepted, worst attack type (APCER_max, %)", color=INK2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Same degradation applied to every test image, frozen val threshold",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "robustness_apcer.png", dpi=150)
    plt.close(fig)


def framing(debiased: Path, out: Path) -> None:
    f = debiased / "framing.csv"
    if not f.exists():
        return
    df = pd.read_csv(f).sort_values("scale", ascending=False)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for col, colour, name in (("apcer_max", BLUE, "attacks accepted (APCER_max)"),
                              ("bpcer", ORANGE, "genuine rejected (BPCER)")):
        ax.plot(df.scale, 100 * df[col], color=colour, lw=2, marker="o", ms=6)
        last = df.iloc[-1]
        ax.text(last.scale - 0.02, 100 * last[col], name, color=INK, fontsize=8.5, va="center")
    ax.set_xlim(1.55, 0.72)
    ax.set_xticks(df.scale, [f"{s:g}×" for s in df.scale])
    ax.set_xlabel("crop side / face box (training uses 1.5×)", color=INK2, fontsize=9)
    ax.set_ylabel("%", color=INK2, fontsize=9)
    ax.set_ylim(0, None)
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_title("Removing the context around the face (debiased model)", loc="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "framing.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("debiased", type=Path)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    robustness(args.debiased, args.baseline, args.out)
    framing(args.debiased, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
