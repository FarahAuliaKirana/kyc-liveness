"""Image in, decision out: detect -> align crop -> quality gate -> score -> policy.

Kept free of FastAPI so it can be tested and reused (batch jobs, an app SDK)
without a web server. Every way of *not* scoring (no face, bad quality, model
unsure) ends in "retry" with machine-readable reasons, never in a silent guess.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from PIL import Image, ImageOps

from kyc_liveness.data.transforms import eval_transform
from kyc_liveness.serve import quality
from kyc_liveness.serve.detector import CropAlignment, Detection, aligned_crop
from kyc_liveness.serve.quality import QualityThresholds

ACCEPT, RETRY, REJECT = "accept", "retry", "reject"


@dataclass(frozen=True)
class ServingConfig:
    model_path: str                       # relative to the config file
    model_version: str
    t_accept: float                       # score < t_accept -> accept
    t_reject: float                       # score >= t_reject -> reject
    image_size: int = 224
    crop_scale: float = 1.5
    max_side: int = 1024                  # downscale big phone photos first
    multi_face_ratio: float = 0.5         # 2nd face area / main face area that triggers retry
    detector: str = "haar"                # haar | yunet
    detector_path: str | None = None      # yunet .onnx, relative to the config file
    detect_side: int = 480                # yunet runs on a copy this size (box scaled back)
    alignment: CropAlignment = field(default_factory=CropAlignment)
    # Per detector stage (e.g. the alt2 cascade draws different boxes); falls back
    # to ``alignment`` for a stage without enough calibration pairs.
    stage_alignment: dict[str, CropAlignment] = field(default_factory=dict)
    quality: QualityThresholds = field(default_factory=QualityThresholds)

    @classmethod
    def load(cls, path: str | Path) -> ServingConfig:
        d = json.loads(Path(path).read_text())
        d["alignment"] = CropAlignment(**d.get("alignment", {}))
        d["stage_alignment"] = {k: CropAlignment(**v)
                                for k, v in d.get("stage_alignment", {}).items()}
        d["quality"] = QualityThresholds(**d.get("quality", {}))
        return cls(**d)

    def alignment_for(self, stage: str) -> CropAlignment:
        return self.stage_alignment.get(stage, self.alignment)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))


@dataclass(frozen=True)
class Assessment:
    decision: str
    score: float | None                   # attack probability; None if never scored
    reasons: list[str]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LivenessService:
    def __init__(self, scorer: Callable[[torch.Tensor], torch.Tensor],
                 detector: Callable[[Image.Image], Detection | None], config: ServingConfig):
        self.scorer, self.detector, self.config = scorer, detector, config
        self.transform = eval_transform(config.image_size)

    @classmethod
    def from_config(cls, path: str | Path) -> LivenessService:
        from kyc_liveness.serve.detector import build_detector

        cfg = ServingConfig.load(path)
        base = Path(path).parent
        model = torch.jit.load(str(base / cfg.model_path), map_location="cpu")
        model.eval()
        det_path = str(base / cfg.detector_path) if cfg.detector_path else None
        return cls(model, build_detector(cfg.detector, det_path, cfg.detect_side), cfg)

    def prepare(self, image: Image.Image) -> Image.Image:
        """Upright (EXIF), RGB, and no bigger than ``max_side``.

        Phone cameras store rotation in EXIF instead of rotating pixels; without
        this a portrait selfie reaches the detector sideways and fails.
        Training images are ~400-600 px, so very large photos are shrunk first.
        """
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((self.config.max_side, self.config.max_side), Image.Resampling.LANCZOS)
        return image

    def assess(self, image: Image.Image) -> Assessment:
        c = self.config
        image = self.prepare(image)
        det = self.detector(image)
        if det is None:
            return Assessment(RETRY, None, ["no_face"])
        # Haar fires on background texture; small extra "faces" were 10% of genuine
        # test selfies. Only a second face of comparable size is a real concern
        # (another person, or a photo held next to the face).
        if det.second_area_ratio >= c.multi_face_ratio:
            return Assessment(RETRY, None, ["multiple_faces"])
        crop = aligned_crop(image, det.box, c.alignment_for(det.stage), c.crop_scale)
        reasons = quality.check(crop, max(det.box.width, det.box.height), c.quality)
        if reasons:
            return Assessment(RETRY, None, reasons)
        x = self.transform(crop.resize((256, 256), Image.Resampling.BICUBIC)).unsqueeze(0)
        with torch.inference_mode():
            score = float(torch.sigmoid(self.scorer(x).reshape(-1)[0]))
        if score < c.t_accept:
            return Assessment(ACCEPT, score, [])
        if score >= c.t_reject:
            return Assessment(REJECT, score, [])
        return Assessment(RETRY, score, ["uncertain"])
