"""Serving: decision logic, quality gate, detector alignment and the HTTP contract.

No real faces and no trained weights: the detector and the scorer are fakes,
so CI can run this. Images are synthetic noise/gradients.
"""

import io

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from kyc_liveness.data.face_crop import Box
from kyc_liveness.serve.detector import CropAlignment, Detection, aligned_crop, calibrate
from kyc_liveness.serve.quality import QualityThresholds, brightness, check, sharpness
from kyc_liveness.serve.service import ACCEPT, REJECT, RETRY, LivenessService, ServingConfig

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from kyc_liveness.serve.app import create_app  # noqa: E402

FACE = Box(100, 100, 200, 200)


def _image(seed=0, size=(480, 600), level=128) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(level, 40, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def _jpeg(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class FixedScorer:
    """Returns the logit of a chosen attack probability."""

    def __init__(self, p: float):
        self.logit = float(np.log(p / (1 - p)))
        self.calls = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape == (1, 3, 224, 224)
        self.calls += 1
        return torch.full((x.shape[0],), self.logit)


def _service(p=0.5, faces=1, box=FACE, **quality) -> LivenessService:
    cfg = ServingConfig(model_path="unused", model_version="test-v1", t_accept=0.2,
                        t_reject=0.8, quality=QualityThresholds(**quality))
    second = 0.8 if faces > 1 else 0.0
    detector = (lambda im: None) if faces == 0 else (lambda im: Detection(box, faces, second))
    return LivenessService(FixedScorer(p), detector, cfg)


# ---- decision policy ----------------------------------------------------------

@pytest.mark.parametrize("p, expected", [(0.05, ACCEPT), (0.5, RETRY), (0.95, REJECT),
                                         (0.8, REJECT)])  # boundary: score >= t_reject rejects
def test_three_way_decision(p, expected):
    r = _service(p, min_sharpness=0).assess(_image())
    assert r.decision == expected
    assert r.score == pytest.approx(p, abs=1e-5)
    assert (r.reasons == ["uncertain"]) == (expected == RETRY)


def test_no_face_and_multiple_faces_retry_without_scoring():
    for faces, reason in [(0, "no_face"), (2, "multiple_faces")]:
        svc = _service(faces=faces)
        r = svc.assess(_image())
        assert (r.decision, r.score, r.reasons) == (RETRY, None, [reason])
        assert svc.scorer.calls == 0


def test_quality_gate_blocks_scoring():
    svc = _service(min_brightness=200)  # noise image has mean ~128
    r = svc.assess(_image())
    assert r.decision == RETRY and "too_dark" in r.reasons and r.score is None
    assert svc.scorer.calls == 0


def test_exif_rotation_and_downscale():
    svc = _service(min_sharpness=0)
    im = _image(size=(3000, 2000))
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 CW to display", how phones store portrait shots
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    prepared = svc.prepare(Image.open(io.BytesIO(buf.getvalue())))
    assert prepared.size[0] < prepared.size[1]          # now portrait
    assert max(prepared.size) == svc.config.max_side


def test_small_background_detection_is_ignored():
    cfg = ServingConfig(model_path="unused", model_version="v", t_accept=0.2, t_reject=0.8,
                        quality=QualityThresholds(min_sharpness=0))
    svc = LivenessService(FixedScorer(0.05), lambda im: Detection(FACE, 2, 0.1), cfg)
    assert svc.assess(_image()).decision == ACCEPT


# ---- quality measures ---------------------------------------------------------

def test_sharpness_drops_with_blur_regardless_of_texture():
    for level in (60, 128):
        sharp = _image(level=level).crop((0, 0, 300, 300))
        blurred = sharp.filter(ImageFilter.GaussianBlur(1.5))
        assert sharpness(blurred) < 0.7 * sharpness(sharp)


def test_check_reasons():
    dark = Image.new("RGB", (256, 256), (10, 10, 10))
    t = QualityThresholds(min_sharpness=0, min_brightness=50, max_brightness=220, min_face_px=80)
    assert check(dark, 200, t) == ["too_dark"]
    assert check(dark, 40, t) == ["face_too_small", "too_dark"]
    assert brightness(Image.new("L", (4, 4), 255)) == 255


# ---- detector alignment -------------------------------------------------------

def test_calibrate_recovers_known_alignment():
    pairs = []
    for s in (80, 120, 160):
        det = Box(50, 60, s, s)
        ref_side = 1.2 * s
        cx, cy = 50 + s / 2 + 0.1 * s, 60 + s / 2 - 0.05 * s
        pairs.append((det, Box(cx - ref_side / 2, cy - ref_side / 2, ref_side, ref_side)))
    a = calibrate(pairs)
    assert (a.side_ratio, a.dx, a.dy) == pytest.approx((1.2, 0.1, -0.05))


def test_aligned_crop_is_square_and_scaled():
    im = _image(size=(800, 800))
    plain = aligned_crop(im, FACE, CropAlignment(), scale=1.5)
    bigger = aligned_crop(im, FACE, CropAlignment(side_ratio=1.2), scale=1.5)
    assert plain.size == (300, 300)
    assert bigger.size == (360, 360)


def test_config_roundtrip_and_stage_alignment(tmp_path):
    cfg = ServingConfig(model_path="m.ts", model_version="v", t_accept=0.1, t_reject=0.9,
                        alignment=CropAlignment(1.1), stage_alignment={"alt2": CropAlignment(1.3)})
    cfg.save(tmp_path / "c.json")
    back = ServingConfig.load(tmp_path / "c.json")
    assert back == cfg
    assert back.alignment_for("alt2").side_ratio == 1.3
    assert back.alignment_for("rot").side_ratio == 1.1  # no stage entry -> global


def test_service_uses_stage_alignment():
    seen = []

    class Scorer(FixedScorer):
        def __call__(self, x):
            seen.append(x)
            return super().__call__(x)

    base = dict(model_path="u", model_version="v", t_accept=0.2, t_reject=0.8,
                quality=QualityThresholds(min_sharpness=0))
    im = _image(size=(800, 800))
    outs = []
    for stage_align in ({}, {"alt2": CropAlignment(side_ratio=1.5)}):
        svc = LivenessService(Scorer(0.05), lambda _: Detection(FACE, 1, 0.0, "alt2"),
                              ServingConfig(**base, stage_alignment=stage_align))
        svc.assess(im)
        outs.append(seen[-1])
    assert not torch.equal(outs[0], outs[1])  # different crop reached the model


# ---- HTTP contract ------------------------------------------------------------

@pytest.fixture
def client():
    with TestClient(create_app(_service(0.05, min_sharpness=0), max_bytes=400_000)) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test-v1"}


def test_liveness_ok(client):
    jpg = _jpeg(_image(size=(320, 400)))
    r = client.post("/liveness", files={"file": ("a.jpg", jpg, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == ACCEPT and body["model_version"] == "test-v1"
    assert set(body) == {"decision", "score", "reasons", "model_version", "request_id",
                         "latency_ms"}


def test_rejects_non_image_and_oversized(client):
    r = client.post("/liveness", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    big = _jpeg(_image(size=(1500, 1500)))
    assert len(big) > 400_000
    r = client.post("/liveness", files={"file": ("b.jpg", big, "image/jpeg")})
    assert r.status_code == 413


def test_missing_file_is_422(client):
    assert client.post("/liveness").status_code == 422


def test_build_detector_validates():
    from kyc_liveness.serve.detector import build_detector

    with pytest.raises(ValueError):
        build_detector("yunet")          # needs the .onnx path
    with pytest.raises(ValueError):
        build_detector("mtcnn")
