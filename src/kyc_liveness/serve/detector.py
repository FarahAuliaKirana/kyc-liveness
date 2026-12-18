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


class YuNetFaceDetector:
    """OpenCV's YuNet CNN face detector (OpenCV Zoo, MIT licence, ~230 KB ONNX).

    Not bundled with opencv-python: the .onnx file is downloaded once and shipped
    next to the serving config (see scripts/build_serving.py).
    """

    def __init__(self, model_path: str, score_threshold: float = 0.7,
                 min_face_frac: float = 0.15, detect_side: int | None = None):
        import cv2

        self._det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320),
                                              score_threshold, 0.3, 50)
        self.min_face_frac = min_face_frac
        # A selfie face covers a large part of the frame, so detecting on a
        # downscaled copy loses nothing and cuts the cost; boxes are scaled back.
        self.detect_side = detect_side

    def __call__(self, image: Image.Image) -> Detection | None:
        import cv2

        rgb = image.convert("RGB")
        scale = 1.0
        if self.detect_side and max(rgb.size) > self.detect_side:
            scale = max(rgb.size) / self.detect_side
            rgb = rgb.resize((round(rgb.width / scale), round(rgb.height / scale)),
                             Image.Resampling.BILINEAR)
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(bgr)
        if faces is None:
            return None
        side = self.min_face_frac * min(h, w)
        # rows: x, y, w, h, 5 landmarks (x, y), score
        faces = [f for f in faces if max(f[2], f[3]) >= side]
        if not faces:
            return None
        faces.sort(key=lambda f: f[2] * f[3], reverse=True)
        x, y, bw, bh = (float(v) * scale for v in faces[0][:4])
        second = faces[1][2] * faces[1][3] / (bw * bh) if len(faces) > 1 else 0.0
        return Detection(Box(x, y, bw, bh), len(faces), float(second), "yunet")


def build_detector(kind: str, model_path: str | None = None, detect_side: int | None = 480):
    """``detect_side`` 480 for YuNet: on 1,000 val images it found the right face in
    99.2% of genuine ones (full resolution: 97.8%) at 23 ms instead of 64 ms."""
    if kind == "haar":
        return HaarFaceDetector()
    if kind == "yunet":
        if not model_path:
            raise ValueError("yunet needs model_path")
        return YuNetFaceDetector(model_path, detect_side=detect_side)
    raise ValueError(f"unknown detector {kind!r}")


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
