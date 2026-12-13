"""Write manifest.csv for the chosen subjects (labels only; images not needed).

Usage:
    python scripts/build_manifest.py <CelebA_Spoof dir> <subjects.txt> <out manifest.csv>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kyc_liveness.data.manifest import SENSOR_GROUPS, build_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("celeba_dir", type=Path, help="folder that contains metas/")
    ap.add_argument("subjects_txt", type=Path)
    ap.add_argument("out_csv", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    metas = args.celeba_dir / "metas"
    labels = json.loads((metas / "intra_test" / "train_label.json").read_text())
    p2 = {
        g: set(json.loads(
            (metas / "protocol2" / f"test_on_{g}_quality_device" / "train_label.json").read_text()
        ))
        for g in SENSOR_GROUPS
    }
    subjects = args.subjects_txt.read_text().split()
    m = build_manifest(labels, subjects, p2, seed=args.seed)
    m.to_csv(args.out_csv, index=False)

    print(f"{len(m):,} images, {m.subject.nunique()} subjects -> {args.out_csv}")
    print(m.groupby("split").agg(subjects=("subject", "nunique"), images=("path", "size"),
                                 spoof=("is_spoof", "mean")).round(3).to_string())
    for col in ["attack_group", "sensor_quality"]:
        print(f"\n{col} by split (share of images)")
        print((m.groupby("split")[col].value_counts(normalize=True).unstack(0)).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
