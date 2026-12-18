"""Face cropping from the CelebA-Spoof bounding boxes.

Each image ``x.jpg`` has ``x_BB.txt`` with ``x y w h score``, produced by
RetinaFace on the image resized to 224x224. So the box must be rescaled to
the real image size before use (see the dataset README).

Why crop with a margin: for anti-spoofing the useful evidence is often just
*outside* the face: the edge of a printed photo, a phone bezel, the cut line
of a paper mask. A tight face crop throws that away; the full frame wastes
resolution on background. A square box ~1.5x the face is the usual middle
ground, and the scale is a config value so it can be ablated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

BBOX_REF_SIZE = 224  # RetinaFace ran on 224x224 inputs


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    width: float
    height: float


def read_bbox(path: str | Path, min_score: float = 0.5) -> Box | None:
    """Parse a ``*_BB.txt`` file; ``None`` if missing, malformed, empty or low-confidence."""
    try:
        values = [float(v) for v in Path(path).read_text().split()]
    except (OSError, ValueError):
        return None
    if len(values) < 5:
        return None
    x, y, w, h, score = values[:5]
    if w <= 0 or h <= 0 or score < min_score:
        return None
    return Box(x, y, w, h)


def to_image_coords(box: Box, image_w: int, image_h: int) -> Box:
    """Rescale a box from the 224x224 detector frame to the real image size."""
    sx, sy = image_w / BBOX_REF_SIZE, image_h / BBOX_REF_SIZE
    return Box(box.left * sx, box.top * sy, box.width * sx, box.height * sy)


def square_crop_box(
    box: Box, scale: float, image_w: int, image_h: int
) -> tuple[int, int, int, int]:
    """Square (left, top, right, bottom) around the face centre, side = scale * max(w, h).

    The square is shifted (not shrunk) to stay inside the image when possible,
    so faces near the border keep their size; it is only clipped when the
    square is larger than the image itself.
    """
    side = min(scale * max(box.width, box.height), image_w, image_h)
    cx, cy = box.left + box.width / 2, box.top + box.height / 2
    left = min(max(cx - side / 2, 0), image_w - side)
    top = min(max(cy - side / 2, 0), image_h - side)
    return round(left), round(top), round(left + side), round(top + side)


def crop_face(image: Image.Image, bbox_path: str | Path | None, scale: float = 1.5) -> Image.Image:
    """Crop the face with margin; fall back to a centred square if the box is unusable.

    The fallback keeps every sample usable (dropping images would bias the set
    toward easy, well-detected faces); how often it fires is reported by
    :func:`kyc_liveness.data.dataset.bbox_coverage`.
    """
    w, h = image.size
    box = read_bbox(bbox_path) if bbox_path is not None else None
    if box is None:
        side = min(w, h)
        box_img = Box((w - side) / 2, (h - side) / 2, side, side)
        return image.crop(square_crop_box(box_img, 1.0, w, h))
    return image.crop(square_crop_box(to_image_coords(box, w, h), scale, w, h))
