"""Crop every available face once and pack the crops into one file per split.

Re-run after more images are extracted: each run rebuilds the packs from
whatever images exist at that moment.

Usage:
    python scripts/pack_crops.py <data root> <manifest.csv> <out dir> [--size 256 --scale 1.5]
"""

from __future__ import annotations

import argparse
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image

from kyc_liveness.data.dataset import available
from kyc_liveness.data.face_crop import crop_face
from kyc_liveness.data.packed import PackWriter, encode_png


def _crop_one(item: tuple[str, str], root: Path, size: int, scale: float) -> bytes:
    path, bbox_path = item
    with Image.open(root / path) as im:
        face = crop_face(im.convert("RGB"), root / bbox_path, scale)
    return encode_png(face.resize((size, size), Image.Resampling.BICUBIC))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    m = available(pd.read_csv(args.manifest), args.root)
    print(f"{len(m):,} images available")
    work = partial(_crop_one, root=args.root, size=args.size, scale=args.scale)
    with Pool(args.workers) as pool:
        for split, rows in m.groupby("split"):
            t = time.perf_counter()
            items = list(zip(rows.path, rows.bbox_path, strict=True))
            with PackWriter(args.out_dir / split) as w:
                for key, data in zip(rows.path, pool.imap(work, items, chunksize=64),
                                     strict=True):
                    w.add(key, data)
            size_gb = (args.out_dir / f"{split}.bin").stat().st_size / 1e9
            print(f"{split}: {len(rows):,} crops, {size_gb:.2f} GB, "
                  f"{len(rows) / (time.perf_counter() - t):.0f} img/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
