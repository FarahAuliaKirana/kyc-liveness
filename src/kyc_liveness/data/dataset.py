"""PyTorch Dataset over the manifest."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from kyc_liveness.data.face_crop import crop_face, read_bbox


class LivenessDataset(Dataset):
    """Yields ``(image_tensor, label, index)`` for one split of the manifest.

    * ``label`` is 1 for an attack, 0 for bona fide, matching the metric code
      (higher score = attack).
    * ``index`` is the row in ``self.frame``. Returning it (instead of all the
      metadata) keeps batches small and lets evaluation join predictions back
      to subject, attack type, illumination and sensor columns afterwards.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        root: str | Path,
        split: str | None,
        transform: Callable[[Image.Image], torch.Tensor],
        crop_scale: float = 1.5,
    ):
        frame = manifest if split is None else manifest[manifest.split == split]
        if frame.empty:
            raise ValueError(f"no rows for split={split!r}")
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.crop_scale = crop_scale

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row = self.frame.iloc[i]
        with Image.open(self.root / row.path) as im:
            image = im.convert("RGB")
        face = crop_face(image, self.root / row.bbox_path, self.crop_scale)
        return self.transform(face), int(row.is_spoof), i

    def labels(self) -> torch.Tensor:
        return torch.tensor(self.frame.is_spoof.to_numpy(copy=True), dtype=torch.long)


def available(manifest: pd.DataFrame, root: str | Path) -> pd.DataFrame:
    """Rows whose image file exists (useful while the extraction is still running)."""
    root = Path(root)
    mask = [(root / p).exists() for p in manifest.path]
    return manifest[mask].reset_index(drop=True)


def bbox_coverage(manifest: pd.DataFrame, root: str | Path) -> float:
    """Share of rows with a usable bounding box (the rest use the centre-crop fallback)."""
    root = Path(root)
    ok = sum(read_bbox(root / p) is not None for p in manifest.bbox_path)
    return ok / len(manifest)
