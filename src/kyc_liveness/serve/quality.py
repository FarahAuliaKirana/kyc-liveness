"""Image-quality gate in front of the liveness model.

The robustness suite showed the model rejects 13.8% of genuine users on blurred
images and degrades in low light. Those are capture problems, not attacks, so
the right answer is "retake the photo" with a reason, not a liveness score.
Checks run on the face crop (what the model sees), not the whole frame.

Thresholds come from ``scripts/calibrate_serving.py``, which places them so the
degraded images the model fails on are caught while few clean images are.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class QualityThresholds:
    min_sharpness: float = 2.0       # re-blur ratio, see :func:`sharpness`
    min_brightness: float = 50.0     # mean grey level, 0-255
    max_brightness: float = 220.0
    min_face_px: int = 80            # detected face side in the original image

    def to_dict(self) -> dict:
        return asdict(self)


_LAPLACE = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)


def _laplacian_var(grey: Image.Image) -> float:
    return float((np.asarray(grey.filter(_LAPLACE), dtype=np.float32) - 128.0).var())


def sharpness(crop: Image.Image) -> float:
    """Re-blur ratio: Laplacian energy of the crop / of the crop blurred once more.

    A sharp image loses most of its edge energy when blurred again (high ratio);
    an already blurred one barely changes (ratio near 1). Unlike the plain
    variance of the Laplacian it does not depend on how much texture the scene
    has. On genuine val crops it separates clean from blurred (Gaussian r=1.5)
    with AUC 0.999, versus 0.90-0.95 for the plain variance at any resize.
    Computed at the crop's native resolution: resizing would itself blur or sharpen.
    """
    grey = crop.convert("L")
    return _laplacian_var(grey) / max(_laplacian_var(grey.filter(ImageFilter.GaussianBlur(1.0))),
                                      1e-6)


def brightness(crop: Image.Image) -> float:
    return float(np.asarray(crop.convert("L"), dtype=np.float32).mean())


def check(crop: Image.Image, face_side_px: float, t: QualityThresholds) -> list[str]:
    """Return the reasons this crop should be retaken (empty list = good enough)."""
    reasons = []
    if face_side_px < t.min_face_px:
        reasons.append("face_too_small")
    if sharpness(crop) < t.min_sharpness:
        reasons.append("blurry")
    b = brightness(crop)
    if b < t.min_brightness:
        reasons.append("too_dark")
    elif b > t.max_brightness:
        reasons.append("too_bright")
    return reasons
