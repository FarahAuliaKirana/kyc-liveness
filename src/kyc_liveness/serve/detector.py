"""Face detection at serving time.

Training crops come from the dataset's RetinaFace boxes; at serving time there
is no box, so one has to be detected. A different detector draws a different
box (Haar boxes are ~17% smaller than RetinaFace's), so reusing the training
crop scale would feed the model a differently framed face: train/serve skew.
:func:`calibrate` measures the box ratio and centre offset on validation
images, per detector stage; the serving crop applies them so it matches the
training crop.

Haar is used because it ships inside opencv-python (<5) and needs no model
download. Alone it found the right face in 91% of genuine val images; the
missed faces are not smaller, they are tilted or partly turned. A fallback
chain (second cascade, then +/-20 degree rotations with a stricter vote) finds
94.8% with the wrong-face rate going from 1.6% to 2.0%. A failed detection is
returned as ``None`` and becomes a "retry" in the API, never a guess.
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
    box: Box                        # largest face, in original image coordinates
    n_faces: int
    second_area_ratio: float = 0.0  # area of the 2nd largest face / largest (0 if none)
    stage: str = "default"          # which detector stage fired (alignment differs)


@dataclass(frozen=True)
class Stage:
    name: str           # key used for per-stage alignment
    cascade: str        # haarcascade_frontalface_<cascade>.xml
    min_neighbors: int
    angle: float = 0.0  # rotate the image by this many degrees before detecting


DEFAULT_STAGES = (
    Stage("default", "default", 5),
    Stage("alt2", "alt2", 5),
    Stage("rot", "default", 6, 20.0),   # stricter vote: rotation adds false positives
    Stage("rot", "default", 6, -20.0),
)


class HaarFaceDetector:
    """Runs the stages in order and returns the first hit."""

    def __init__(self, min_face_frac: float = 0.15, stages=DEFAULT_STAGES):
        import cv2

        self._cascades = {}
        for s in stages:
            path = cv2.data.haarcascades + f"haarcascade_frontalface_{s.cascade}.xml"
            c = cv2.CascadeClassifier(path)
            if c.empty():
                raise RuntimeError(f"could not load {path} (opencv-python-headless<5 bundles it)")
            self._cascades[s.cascade] = c
        self.stages, self.min_face_frac = stages, min_face_frac

    def __call__(self, image: Image.Image) -> Detection | None:
        import cv2

        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        side = int(self.min_face_frac * min(h, w))
        for s in self.stages:
            inv = None
            g = gray
            if s.angle:
                m = cv2.getRotationMatrix2D((w / 2, h / 2), s.angle, 1.0)
                g, inv = cv2.warpAffine(gray, m, (w, h)), cv2.invertAffineTransform(m)
            faces = self._cascades[s.cascade].detectMultiScale(
                g, scaleFactor=1.1, minNeighbors=s.min_neighbors, minSize=(side, side))
            if len(faces) == 0:
                continue
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            x, y, bw, bh = (float(v) for v in faces[0])
            cx, cy = x + bw / 2, y + bh / 2
            if inv is not None:  # centre back to the upright image; size is unchanged
                cx, cy = inv @ np.array([cx, cy, 1.0])
            second = faces[1][2] * faces[1][3] / (bw * bh) if len(faces) > 1 else 0.0
            return Detection(Box(cx - bw / 2, cy - bh / 2, bw, bh), len(faces),
                             float(second), s.name)
        return None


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
