"""Pre-cropped faces packed into one file per split.

Why: on this Windows laptop the *first* open of each small file costs ~16 ms
(antivirus scan + cold disk), and every sample needs two files (image + bbox).
That caps loading at ~25 images/s per worker, so the GPU would mostly wait.
Cropping once and storing all crops of a split back to back in a single
``.bin`` (with a CSV index of byte offsets) turns 240k file opens per epoch
into one.

Crops are stored as PNG: lossless, so fine print texture and moire patterns,
which are exactly the spoof cues, are not altered by a second JPEG encode.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class PackWriter:
    """Append encoded images to ``<stem>.bin``; ``close()`` writes ``<stem>.csv``."""

    def __init__(self, stem: str | Path):
        self.stem = Path(stem)
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self._bin = open(self.stem.with_suffix(".bin"), "wb")  # noqa: SIM115 (closed in close)
        self._rows: list[tuple[str, int, int]] = []

    def add(self, key: str, data: bytes) -> None:
        offset = self._bin.tell()
        self._bin.write(data)
        self._rows.append((key, offset, len(data)))

    def close(self) -> None:
        self._bin.close()
        pd.DataFrame(self._rows, columns=["path", "offset", "length"]).to_csv(
            self.stem.with_suffix(".csv"), index=False
        )

    def __enter__(self) -> PackWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PackReader:
    """Random access to a pack. The file handle is opened lazily in each process,
    because DataLoader workers on Windows are spawned and an open handle
    cannot be pickled across to them."""

    def __init__(self, stem: str | Path):
        self.stem = Path(stem)
        self.index = pd.read_csv(self.stem.with_suffix(".csv"))
        self._fh = None

    def __len__(self) -> int:
        return len(self.index)

    def read(self, i: int) -> bytes:
        if self._fh is None:
            self._fh = open(self.stem.with_suffix(".bin"), "rb")  # noqa: SIM115
        row = self.index.iloc[i]
        self._fh.seek(int(row.offset))
        return self._fh.read(int(row.length))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fh"] = None  # never ship an open handle to a worker
        return state


def encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)  # fast; size barely differs from level 6
    return buf.getvalue()


class PackedLivenessDataset(Dataset):
    """Same contract as LivenessDataset: yields ``(image, label, index)``.

    ``self.frame`` is the manifest restricted to this split *and* to rows present
    in the pack, in pack order, so ``index`` joins predictions back to metadata.
    """

    def __init__(self, manifest: pd.DataFrame, pack_stem: str | Path, split: str, transform):
        self.reader = PackReader(pack_stem)
        rows = manifest[manifest.split == split]
        pos = self.reader.index.reset_index().rename(columns={"index": "pack_pos"})
        self.frame = pos.merge(rows, on="path", how="inner").reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"pack {pack_stem} has no rows for split={split!r}")
        self.missing = len(rows) - len(self.frame)  # not packed yet (extraction running)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row = self.frame.iloc[i]
        with Image.open(io.BytesIO(self.reader.read(int(row.pack_pos)))) as im:
            image = im.convert("RGB")
        return self.transform(image), int(row.is_spoof), i

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.frame.is_spoof.to_numpy(copy=True), dtype=torch.long)
