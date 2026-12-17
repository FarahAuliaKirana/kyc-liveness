"""Capture-pipeline degradations applied to the ORIGINAL image, before face cropping.

Two jobs:
1. Shortcut test. In CelebA-Spoof, live and spoof files come from different
   pipelines (live: smaller, lower-quality JPEG; spoof: larger, near-lossless
   JPEG). Re-encoding *every* test image with the same settings removes that
   difference; if accuracy collapses, the model was reading the file pipeline.
2. Low-end phone suite. Strong compression, low resolution, blur and dim light
   are what selfies from cheap Android phones look like.

Degradations act on the full frame (as a camera/encoder would), then the
normal crop -> 256 -> eval transform runs, exactly like the packed data.

They are small frozen dataclasses, not closures: DataLoader workers on Windows
are spawned, so everything a Dataset holds must be picklable.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from kyc_liveness.data.face_crop import crop_face

Degrade = Callable[[Image.Image], Image.Image]


@dataclass(frozen=True)
class Jpeg:
    quality: int

    def __call__(self, im: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


@dataclass(frozen=True)
class Downscale:
    """Lose resolution: shrink by ``factor`` (the crop is upsampled again later)."""

    factor: float

    def __call__(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        size = (max(1, round(w * self.factor)), max(1, round(h * self.factor)))
        return im.resize(size, Image.Resampling.BILINEAR)


@dataclass(frozen=True)
class Blur:
    radius: float

    def __call__(self, im: Image.Image) -> Image.Image:
        return im.filter(ImageFilter.GaussianBlur(self.radius))


@dataclass(frozen=True)
class LowLight:
    """Darken with a gamma curve and add sensor-like noise (fixed seed: same noise per call)."""

    gamma: float = 2.2
    noise_std: float = 6.0
    seed: int = 0

    def __call__(self, im: Image.Image) -> Image.Image:
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = a**self.gamma * 255.0
        a = a + np.random.default_rng(self.seed).normal(0, self.noise_std, a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


@dataclass(frozen=True)
class Compose:
    steps: tuple

    def __call__(self, im: Image.Image) -> Image.Image:
        for step in self.steps:
            im = step(im)
        return im


CONDITIONS: dict[str, Degrade | None] = {
    "clean": None,
    "jpeg_q90_all": Jpeg(90),
    "jpeg_q70_all": Jpeg(70),
    "jpeg_q50_all": Jpeg(50),
    "downscale_0.5": Downscale(0.5),
    "blur_r1.5": Blur(1.5),
    "low_light": LowLight(),
    "cheap_phone": Compose((Downscale(0.5), Jpeg(60))),
}


class OriginalImageDataset(Dataset):
    """Reads the original JPEG, degrades it, then crops/resizes like the packs."""

    def __init__(self, frame: pd.DataFrame, root: str | Path, transform,
                 degrade: Degrade | None = None, crop_scale: float = 1.5, size: int = 256):
        self.frame = frame.reset_index(drop=True)
        self.root, self.transform, self.degrade = Path(root), transform, degrade
        self.crop_scale, self.size = crop_scale, size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row = self.frame.iloc[i]
        with Image.open(self.root / row.path) as im:
            image = im.convert("RGB")
        if self.degrade is not None:
            image = self.degrade(image)
        face = crop_face(image, self.root / row.bbox_path, self.crop_scale)
        face = face.resize((self.size, self.size), Image.Resampling.BICUBIC)
        return self.transform(face), int(row.is_spoof), i
