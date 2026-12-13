"""Choose a stratified subset of CelebA-Spoof train subjects and save their ids.

The id list is committed (it holds subject numbers only, no images), so anyone
with the dataset can rebuild the exact same subset.

Usage:
    python scripts/select_subset.py <train_label.json> <out.txt> --n 2000 --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kyc_liveness.data.subset import image_table, stratified_sample, subject_table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label_json", type=Path)
    ap.add_argument("out_txt", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    images = image_table(json.loads(args.label_json.read_text()))
    subjects = subject_table(images)
    picked = stratified_sample(subjects, args.n, "dominant_attack", args.seed)

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text("\n".join(picked) + "\n")

    sub = images[images.subject.isin(picked)]
    print(f"{len(picked)} of {len(subjects)} subjects, {len(sub):,} images -> {args.out_txt}")
    for col in ["spoof_type", "illumination", "environment"]:
        full = images[col].value_counts(normalize=True).sort_index()
        part = sub[col].value_counts(normalize=True).sort_index()
        worst = (part.reindex(full.index).fillna(0) - full).abs().max()
        print(f"{col:13s} max share difference vs full train: {worst:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
