"""INT8 quantization mechanics: smaller artefact, kept-float blocks stay float,
outputs track FP32 on a model with a real output spread, ONNX export matches.

Accuracy of the *trained* liveness model is checked by scripts/quantize.py on
real val/test data: a random-init MobileNet gives near-constant logits, so it
cannot say anything about score quality.
"""

import numpy as np
import pytest
import torch
from torch import nn

from kyc_liveness.models.backbone import build_model
from kyc_liveness.quant.ptq import (
    MNV3S_KEEP_FLOAT,
    export_onnx,
    quantize_static,
    serialized_size_mb,
)


def _is_quantized(module: nn.Module) -> bool:
    return type(module).__module__.startswith("torch.ao.nn.quantized")


@pytest.fixture(scope="module")
def mnv3():
    torch.manual_seed(0)
    fp32 = build_model("mobilenet_v3_small", pretrained=False).eval()
    calib = [torch.randn(4, 3, 224, 224) for _ in range(4)]
    return fp32, calib


def test_int8_mobilenet_runs_and_is_smaller(mnv3):
    fp32, calib = mnv3
    int8 = quantize_static(fp32, calib, calib[0], keep_float=MNV3S_KEEP_FLOAT)
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        assert int8(x).shape == (2,)
    ratio = serialized_size_mb(fp32, x[:1]) / serialized_size_mb(int8, x[:1])
    assert ratio > 2.5  # weights 4x smaller; graph metadata and scales add a little back
    assert next(fp32.parameters()).dtype == torch.float32  # original untouched

    mods = dict(int8.named_modules())
    early = [m for n, m in mods.items() if n.startswith("backbone.features.0")]
    late = [m for n, m in mods.items() if n.startswith("backbone.features.8")]
    assert early and not any(_is_quantized(m) for m in early)
    assert any(_is_quantized(m) for m in late)


class _Tiny(nn.Module):
    """Small conv net with a genuine spread of outputs (unlike random MobileNet)."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.f(x).squeeze(1)


def _inputs(n: int) -> torch.Tensor:
    # A per-sample brightness shift so the outputs really differ.
    return torch.randn(n, 3, 32, 32) + torch.linspace(-2, 2, n)[:, None, None, None]


def test_int8_scores_track_fp32_when_outputs_vary():
    torch.manual_seed(0)
    model = _Tiny().eval()
    int8 = quantize_static(model, [_inputs(32) for _ in range(4)], _inputs(1))
    x = _inputs(64)
    with torch.inference_mode():
        a, b = model(x).numpy(), int8(x).numpy()
    assert a.std() > 0.05
    assert np.corrcoef(a, b)[0, 1] > 0.98


def test_onnx_export_matches_pytorch(mnv3, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    fp32, _ = mnv3
    path = tmp_path / "m.onnx"
    export_onnx(fp32, torch.randn(1, 3, 224, 224), path)
    x = torch.randn(4, 3, 224, 224)  # different batch size: dynamic axis works
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x.numpy()})[0]
    with torch.inference_mode():
        want = fp32(x).numpy()
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-4)
