"""Choose a stratified subset of CelebA-Spoof train subjects and save their ids.

The id list is committed (it holds subject numbers only, no images), so anyone
with the dataset can rebuild the exact same subset.

With --listing, sampling is limited to a few archive parts chosen so their label
mix matches the full set (see ``choose_parts``). That cuts the download from
every train part (~45 GB) to the parts that are actually needed.

Usage:
    python scripts/select_subset.py <train_label.json> <out.txt> --n 2000 --seed 0 \
        [--listing archive_listing.csv --pool 2600]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from kyc_liveness.data.subset import choose_parts, image_table, stratified_sample, subject_table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label_json", type=Path)
    ap.add_argument("out_txt", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--listing", type=Path, help="archive_listing.csv from list_archive.py")
    ap.add_argument("--pool", type=int, default=2600,
                    help="min subjects in the chosen parts (headroom above --n for stratifying)")
    args = ap.parse_args()

    images = image_table(json.loads(args.label_json.read_text()))
    if args.listing:
        lst = pd.read_csv(args.listing)
        # Every file of the subject counts (jpg and bbox txt): a subject whose files
        # straddle two parts would force a whole extra 1 GB download.
        files = lst[lst.name.str.contains("/Data/train/") & ~lst.name.str.endswith("/")]
        span = files.assign(subject=files.name.str.split("/").str[3]).groupby("subject").part
        first, last = span.min(), span.max()
        pool = images.assign(part=images.subject.map(first))
        parts = choose_parts(pool, args.pool)
        print(f"sampling from {len(parts)} parts: {parts}")
        inside = last[last.isin(parts)].index
        candidates = pool[pool.part.isin(parts) & pool.subject.isin(inside)]
    else:
        candidates = images
    subjects = subject_table(candidates)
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
