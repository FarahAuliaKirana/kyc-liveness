"""Extract the chosen subjects from the split CelebA-Spoof archive, part by part.

Google Drive for desktop downloads a whole 1 GB part as soon as any byte of it
is read, so members are processed in archive order: each part is fetched once,
every wanted file in it is written out, then we move on. Re-running skips files
that already exist with the right size, so an interrupted run can just be
started again. The run stops if free disk space drops below --min-free-gb.

Usage:
    python scripts/extract_subset.py <CelebA_Spoof.zip.001> <archive_listing.csv> \
        <subjects.txt> <out_dir>
"""

from __future__ import annotations

import argparse
import shutil
import time
import zipfile
from pathlib import Path

import pandas as pd

from kyc_liveness.data.multipart import MultiPartFile, find_parts

PREFIX = "CelebA_Spoof/"


def wanted_members(listing: pd.DataFrame, subjects: set[str]) -> pd.DataFrame:
    files = listing[~listing.name.str.endswith("/")]
    files = files[files.name.str.startswith(PREFIX + "Data/train/")]
    subj = files.name.str.split("/").str[3]
    return files[subj.isin(subjects)].sort_values("header_offset")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("first_part", type=Path)
    ap.add_argument("listing_csv", type=Path)
    ap.add_argument("subjects_txt", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    args = ap.parse_args()

    subjects = set(args.subjects_txt.read_text().split())
    todo = wanted_members(pd.read_csv(args.listing_csv), subjects)
    parts_needed = sorted(todo.part.unique())
    print(f"{len(subjects)} subjects -> {len(todo):,} files, "
          f"{todo.file_size.sum() / 1e9:.1f} GB, from {len(parts_needed)} parts")

    t0 = time.perf_counter()
    written = skipped = 0
    with MultiPartFile(find_parts(args.first_part)) as f, zipfile.ZipFile(f) as zf:
        print(f"central directory loaded in {time.perf_counter() - t0:.0f}s")
        for part, rows in todo.groupby("part", sort=True):
            tp = time.perf_counter()
            for name, size in zip(rows.name, rows.file_size, strict=True):
                dest = args.out_dir / name.removeprefix(PREFIX)
                if dest.exists() and dest.stat().st_size == size:
                    skipped += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                with zf.open(name) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                tmp.replace(dest)  # atomic: a crash never leaves a half-written image
                written += 1
            free_gb = shutil.disk_usage(args.out_dir).free / 1e9
            print(f"part {part:3d}: {len(rows):6,} files in {time.perf_counter() - tp:5.0f}s | "
                  f"written {written:,} skipped {skipped:,} | free {free_gb:.0f} GB", flush=True)
            if free_gb < args.min_free_gb:
                print(f"STOP: free space below {args.min_free_gb} GB. Free some space and re-run.")
                return 2
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
