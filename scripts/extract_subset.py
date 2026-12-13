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
RETRIES = 20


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

    parts = find_parts(args.first_part)
    cache_dir = args.out_dir / "_part_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    written = skipped = 0
    with MultiPartFile(parts) as f, zipfile.ZipFile(f) as zf:
        print(f"central directory loaded in {time.perf_counter() - t0:.0f}s")
        for part, rows in todo.groupby("part", sort=True):
            tp = time.perf_counter()
            rows = rows[[not _done(args.out_dir, n, s) for n, s in zip(rows.name, rows.file_size,
                                                                       strict=True)]]
            skipped_here = len(todo[todo.part == part]) - len(rows)
            skipped += skipped_here
            if len(rows):
                # Per-file reads on the Drive mount cost one network round trip each
                # (~4 files/s). One sequential copy of the 1 GB part is ~50x faster.
                # A member can run past the end of its part, so copy the next part too.
                # +1 KB covers each member's local header (fixed 30 bytes + name + extra).
                last = int((rows.header_offset + rows.compress_size).max() + 1024)
                span = range(part - 1, f.part_index(min(last, f.size - 1)) + 1)
                local = [_copy_local(parts[i], cache_dir) for i in span]
                for i, path in zip(span, local, strict=True):
                    f.replace_part(i, path)
                for name in rows.name:
                    dest = args.out_dir / name.removeprefix(PREFIX)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_name(dest.name + ".part")
                    with zf.open(name) as src, tmp.open("wb") as out:
                        shutil.copyfileobj(src, out, length=1024 * 1024)
                    tmp.replace(dest)  # atomic: a crash never leaves a half-written image
                    written += 1
                for i in span:
                    f.replace_part(i, parts[i])
                # Keep the following part on disk if we copied it: it is next in line.
                for path in local[:-1] if len(local) > 1 else local:
                    path.unlink()
            free_gb = shutil.disk_usage(args.out_dir).free / 1e9
            print(f"part {part:3d}: {len(rows):6,} new files in {time.perf_counter() - tp:4.0f}s | "
                  f"written {written:,} skipped {skipped:,} | free {free_gb:.0f} GB", flush=True)
            if free_gb < args.min_free_gb:
                print(f"STOP: free space below {args.min_free_gb} GB. Free some space and re-run.")
                return 2
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")
    return 0


def _done(out_dir: Path, name: str, size: int) -> bool:
    dest = out_dir / name.removeprefix(PREFIX)
    return dest.exists() and dest.stat().st_size == size


def _copy_local(src: Path, cache_dir: Path) -> Path:
    """Copy one archive part to local disk in large sequential chunks.

    Resumable: an unfinished ``.tmp`` copy (laptop slept, Ctrl-C, network drop)
    is continued from where it stopped instead of starting the 1 GB over.
    """
    dest = cache_dir / src.name
    if dest.exists() and dest.stat().st_size == src.stat().st_size:
        return dest
    tmp = dest.with_name(dest.name + ".tmp")
    for attempt in range(1, RETRIES + 1):
        done = tmp.stat().st_size if tmp.exists() else 0
        if done:
            print(f"  {src.name}: continuing at {done / 1e6:.0f} MB", flush=True)
        try:
            with src.open("rb") as fin, tmp.open("ab") as fout:
                fin.seek(done)
                while chunk := fin.read(MultiPartFile.MAX_READ):
                    fout.write(chunk)
            break
        except OSError as err:  # the Drive mount surfaces network drops as EINVAL/EIO
            wait = min(30 * attempt, 300)
            print(f"  {src.name}: read failed ({err}), retry {attempt}/{RETRIES} in {wait}s",
                  flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError(f"giving up on {src.name} after {RETRIES} attempts")
    tmp.replace(dest)
    return dest


if __name__ == "__main__":
    raise SystemExit(main())
