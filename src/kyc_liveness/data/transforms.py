"""Train / eval image transforms for face anti-spoofing.

The rule of thumb: augment what varies between genuine capture sessions
(framing, small pose changes, mild exposure differences), but do NOT
augment away the cues that separate live from spoof, and do not invent them.

Kept (mild):
    * RandomResizedCrop with scale 0.8-1.0: framing jitter, keeps the border
      context (paper edges, bezels) mostly in view.
    * Horizontal flip: faces and attacks are left/right symmetric enough.
    * Small rotation (+/-10 deg): hand-held capture.
    * Mild brightness / contrast jitter: exposure varies between phones.

Left out on purpose:
    * Strong colour / hue / saturation jitter: colour distortion and gamut
      loss are real cues for print and replay attacks.
    * Blur and noise: they erase moire patterns and print texture.
    * Cutout / random erasing: could delete the one region (an edge) that
      gives the attack away, teaching the model to ignore it.

Added after the shortcut probe (optional, ``pipeline_aug``):
    * Random down-scaling + JPEG re-encoding, applied to BOTH classes with the
      same distribution. In CelebA-Spoof the file pipeline alone predicts the
      label (JPEG quantisation table AUC = 1.0: live files are smaller and more
      compressed). Re-encoding every training image at a random, class-blind
      quality makes "how compressed is this file" useless as a feature, so the
      model has to use the face/attack content. This deliberately trades a bit
      of texture detail for a cue that survives a real app's single pipeline.
"""

from __future__ import annotations

import io
import random

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2


class RandomCapturePipeline:
    """With probability ``p``: shrink by a random factor, re-encode as JPEG at a
    random quality, and resize back. Class-blind by construction (it never
    sees the label). Uses Python's ``random``, which ``worker_init_fn`` seeds."""

    def __init__(self, p: float = 0.8, scale: tuple[float, float] = (0.4, 1.0),
                 quality: tuple[int, int] = (30, 90)):
        self.p, self.scale, self.quality = p, scale, quality

    def __call__(self, im: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return im
        w, h = im.size
        f = random.uniform(*self.scale)
        small = im.resize((max(8, round(w * f)), max(8, round(h * f))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        return out.resize((w, h), Image.Resampling.BILINEAR)

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # backbones are ImageNet-pretrained
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomLowLight:
    """With probability ``p``: darken with a random gamma and add sensor-like noise.

    Class-blind like :class:`RandomCapturePipeline`. Motivation: in dim light the
    debiased model rejected 6% of genuine val faces and accepted 3% of attacks.
    Brightening dark crops at inference halved the false rejects but doubled the
    accepted attacks (it helps attackers too), so the fix belongs in training.
    """

    def __init__(self, p: float = 0.25, gamma: tuple[float, float] = (1.4, 2.6),
                 noise: tuple[float, float] = (2.0, 8.0)):
        self.p, self.gamma, self.noise = p, gamma, noise

    def __call__(self, im: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return im
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = a ** random.uniform(*self.gamma) * 255.0
        rng = np.random.default_rng(random.getrandbits(32))  # seeded via worker_init_fn
        a = a + rng.normal(0.0, random.uniform(*self.noise), a.shape)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def train_transform(size: int = 224, pipeline_aug: bool = False,
                    lowlight_aug: bool = False) -> v2.Compose:
    return v2.Compose([
        # Light first (a dark scene is dark before the camera encodes it), then the
        # capture pipeline. Both on PIL, before tensors.
        *([RandomLowLight()] if lowlight_aug else []),
        *([RandomCapturePipeline()] if pipeline_aug else []),
        v2.ToImage(),
        v2.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(10),
        v2.ColorJitter(brightness=0.15, contrast=0.15),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int = 224) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((size, size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
