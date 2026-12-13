"""List the contents of the split CelebA-Spoof archive without extracting it.

Reads only the zip's central directory (stored at the end of the archive) and
writes one CSV row per member: name, sizes, and which part its data starts in.
The CSV is what later scripts use to decide which parts a subset needs.

Usage:
    python scripts/list_archive.py <path/to/CelebA_Spoof.zip.001> <out.csv>
"""

from __future__ import annotations

import argparse
import csv
import time
import zipfile
from pathlib import Path

from kyc_liveness.data.multipart import MultiPartFile, find_parts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("first_part", type=Path)
    ap.add_argument("out_csv", type=Path)
    args = ap.parse_args()

    parts = find_parts(args.first_part)
    print(f"{len(parts)} parts found")
    t0 = time.perf_counter()
    with MultiPartFile(parts) as f, zipfile.ZipFile(f) as zf:
        infos = zf.infolist()
        print(f"{len(infos):,} members, central directory read in {time.perf_counter() - t0:.1f}s")
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(
                ["name", "file_size", "compress_size", "compress_type", "header_offset", "part"]
            )
            for i in infos:
                w.writerow([
                    i.filename, i.file_size, i.compress_size, i.compress_type,
                    i.header_offset, f.part_index(i.header_offset) + 1,
                ])
    print(f"wrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
