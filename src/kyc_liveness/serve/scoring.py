"""Model input and model runners for serving, without PyTorch.

The serving image ships ONNX Runtime instead of PyTorch: it is a fraction of
the size, and it does not depend on TorchScript, which torch 2.16 stopped
writing. ``to_input`` reproduces the training-time ``eval_transform``
(torchvision) with PIL and numpy; tests/test_serve.py checks the two agree.

A TorchScript runner stays for the INT8 mixed-precision model, which ONNX
cannot express; it imports torch only when used.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

# Same values as kyc_liveness.data.transforms (ImageNet statistics).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PACK_SIZE = 256  # training crops were stored at 256 px, then resized to the input size


def to_input(crop: Image.Image, size: int = 224) -> np.ndarray:
    """Face crop -> (1, 3, size, size) float32, normalised as in training."""
    img = crop.convert("RGB").resize((PACK_SIZE, PACK_SIZE), Image.Resampling.BICUBIC)
    img = img.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _threads() -> int:
    return int(os.environ.get("KYC_NUM_THREADS", "2"))


class OnnxScorer:
    """Runs an ONNX model with one input (images) and one output (logits)."""

    def __init__(self, path: str | Path, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or _threads()
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input: x})[0].reshape(-1)


class TorchScriptScorer:
    """Runs a TorchScript model (needs torch < 2.16; used for the INT8 variant)."""

    def __init__(self, path: str | Path, threads: int | None = None):
        import torch

        torch.set_num_threads(threads or _threads())
        self._torch = torch
        self.model = torch.jit.load(str(path), map_location="cpu").eval()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with self._torch.inference_mode():
            return self.model(self._torch.from_numpy(x)).reshape(-1).numpy()


def load_scorer(path: str | Path):
    suffix = Path(path).suffix
    if suffix == ".onnx":
        return OnnxScorer(path)
    if suffix == ".ts":
        return TorchScriptScorer(path)
    raise ValueError(f"unsupported model file {path}")
