"""Shortcut probe: can live vs spoof be told apart WITHOUT looking at the face?

If file-level metadata alone (original resolution, aspect ratio, bytes per
pixel, JPEG quantisation table, EXIF size) separates the classes, the dataset
carries a capture-pipeline shortcut, and a CNN may be learning "which camera
and encoder made this file" instead of "is this a presentation attack". On a
real KYC app every selfie comes through the same phone pipeline, so such a
shortcut would vanish in production.

Trains a gradient-boosted classifier on train-split metadata and reports
test-split ROC AUC (0.5 = no shortcut, 1.0 = metadata alone is enough).

Usage:
    python scripts/probe_metadata.py <data root> <manifest.csv> [--per-class 2500]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

FEATURES = ["w", "h", "aspect", "bytes_per_px", "jpeg_q_mean", "exif_bytes"]


def file_meta(path: Path) -> dict:
    with Image.open(path) as im:
        w, h = im.size
        q = getattr(im, "quantization", None)
        q_mean = float(np.mean(q[0])) if q else np.nan  # larger = coarser = lower JPEG quality
        exif = len(im.info.get("exif", b""))
    return {"w": w, "h": h, "aspect": w / h, "bytes_per_px": os.path.getsize(path) / (w * h),
            "jpeg_q_mean": q_mean, "exif_bytes": exif}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--per-class", type=int, default=2500)
    args = ap.parse_args()

    m = pd.read_csv(args.manifest, dtype={"subject": str}, keep_default_na=False)
    m = m[m.split.isin(["train", "test"])]
    sample = pd.concat([g.sample(min(len(g), args.per_class), random_state=0)
                        for _, g in m.groupby(["split", "is_spoof"])])
    meta = pd.DataFrame([file_meta(args.root / p) for p in sample.path], index=sample.index)
    s = sample.join(meta)

    print("median per class (0 = live, 1 = spoof)")
    print(s.groupby("is_spoof")[FEATURES].median().round(4).T.to_string())

    train, test = s[s.split == "train"], s[s.split == "test"]
    clf = HistGradientBoostingClassifier(random_state=0).fit(train[FEATURES], train.is_spoof)
    auc = roc_auc_score(test.is_spoof, clf.predict_proba(test[FEATURES])[:, 1])
    print(f"\nmetadata-only ROC AUC on test subjects: {auc:.3f}")
    for f in FEATURES:
        single = HistGradientBoostingClassifier(random_state=0).fit(train[[f]], train.is_spoof)
        auc_f = roc_auc_score(test.is_spoof, single.predict_proba(test[[f]])[:, 1])
        print(f"  {f:13s} alone: AUC {auc_f:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
