"""Face detection at serving time.

Training crops come from the dataset's RetinaFace boxes; at serving time there
is no box, so one has to be detected. A different detector draws a different
box (Haar boxes are tighter and sit higher than RetinaFace's), so reusing the
training crop scale would feed the model a differently framed face: train/serve
skew. :func:`calibrate` measures the box ratio and centre offset on validation
images; the serving crop applies them so it matches the training crop.

Haar is used because it ships inside opencv-python (<5) and needs no model
download. It is weak on profile/rotated faces; a failed detection is returned
as ``None`` and becomes a "retry" in the API, never a guess.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from kyc_liveness.data.face_crop import Box, square_crop_box


@dataclass(frozen=True)
class CropAlignment:
    """Maps a detector box onto the training (RetinaFace) box geometry."""

    side_ratio: float = 1.0  # training box side / detector box side
    dx: float = 0.0          # training centre - detector centre, in detector-side units
    dy: float = 0.0


@dataclass(frozen=True)
class Detection:
    box: Box                       # largest face
    n_faces: int
    second_area_ratio: float = 0.0  # area of the 2nd largest face / largest (0 if none)


class HaarFaceDetector:
    def __init__(self, min_face_frac: float = 0.15):
        import cv2

        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f"could not load {path} (opencv-python-headless<5 bundles it)")
        self.min_face_frac = min_face_frac

    def __call__(self, image: Image.Image) -> Detection | None:
        import cv2

        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        side = int(self.min_face_frac * min(gray.shape))
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                               minSize=(side, side))
        if len(faces) == 0:
            return None
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces[0]
        second = faces[1][2] * faces[1][3] / (w * h) if len(faces) > 1 else 0.0
        return Detection(Box(float(x), float(y), float(w), float(h)), len(faces), float(second))


def aligned_crop(image: Image.Image, box: Box, align: CropAlignment,
                 scale: float = 1.5) -> Image.Image:
    """Crop like training would have, given a detector box and its alignment."""
    side = max(box.width, box.height)
    cx = box.left + box.width / 2 + align.dx * side
    cy = box.top + box.height / 2 + align.dy * side
    s = side * align.side_ratio
    train_like = Box(cx - s / 2, cy - s / 2, s, s)
    w, h = image.size
    return image.crop(square_crop_box(train_like, scale, w, h))


def calibrate(pairs: list[tuple[Box, Box]]) -> CropAlignment:
    """Median alignment from (detector box, training box) pairs on the same images.

    Medians, not means: a few wrong detections (a background face) must not
    move the alignment.
    """
    if not pairs:
        raise ValueError("no pairs to calibrate on")
    ratio, dx, dy = [], [], []
    for det, ref in pairs:
        ds, rs = max(det.width, det.height), max(ref.width, ref.height)
        ratio.append(rs / ds)
        dx.append((ref.left + ref.width / 2 - det.left - det.width / 2) / ds)
        dy.append((ref.top + ref.height / 2 - det.top - det.height / 2) / ds)
    return CropAlignment(float(np.median(ratio)), float(np.median(dx)), float(np.median(dy)))
