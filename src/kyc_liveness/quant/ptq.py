"""Post-training static quantization (INT8), mixed precision, and ONNX export.

Static PTQ in four steps:
1. ``prepare_fx``: trace the model into a graph, fuse conv+bn(+act), and insert
   observers that record the value range of every activation.
2. Calibrate: run a few hundred representative images (from VAL, never test)
   through the observed model. No gradients, no labels.
3. ``convert_fx``: replace float ops with INT8 kernels, using scale/zero-point
   computed from the observed ranges.
4. Re-evaluate: INT8 changes the scores, so the operating threshold must be
   re-chosen on val scores of the INT8 model, not copied from FP32.

Finding on the trained liveness model: quantizing *everything* collapses it
(val AUC 0.9997 -> 0.61). Quantizing one block at a time shows the damage sits
in the first blocks (``features.0, 1, 3``); every later block is harmless
(score correlation >= 0.998). Spoof evidence is fine, low-amplitude texture
(moire, print dots, screen pixels) that the early layers carry and 256 levels
cannot represent. Keeping ``features.0-3`` in FP32 restores AUC 0.9998 while
those blocks hold only 0.7% of the parameters, so the size saving survives.
See ``scripts/quant_sensitivity.py``.
"""

from __future__ import annotations

import copy
import io
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from torch import nn
from torch.ao.quantization import QConfigMapping, get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

ENGINE = "onednn"  # the quantized CPU backend available in this torch build

# Blocks kept in float for MobileNetV3-Small liveness (from the sensitivity scan).
MNV3S_KEEP_FLOAT = tuple(f"backbone.features.{i}" for i in range(4))


def _convert(model: nn.Module, mapping: QConfigMapping,
             calibration_batches: Iterable[torch.Tensor], example: torch.Tensor) -> nn.Module:
    torch.backends.quantized.engine = ENGINE
    prepared = prepare_fx(copy.deepcopy(model).cpu().eval(), mapping,
                          example_inputs=(example.cpu(),))
    with torch.inference_mode():
        for x in calibration_batches:
            prepared(x.cpu())
    return convert_fx(prepared)


def quantize_static(
    model: nn.Module,
    calibration_batches: Iterable[torch.Tensor],
    example: torch.Tensor,
    keep_float: Sequence[str] = (),
) -> nn.Module:
    """Return an INT8 copy of ``model`` (CPU only); modules named in
    ``keep_float`` (and everything inside them) stay FP32. The original model
    is left untouched.

    Note: several *mixed-precision* conversions in one process have crashed
    natively with the oneDNN backend; scripts do one conversion per process.
    """
    mapping = get_default_qconfig_mapping(ENGINE)
    for name in keep_float:
        mapping = mapping.set_module_name(name, None)
    return _convert(model, mapping, calibration_batches, example)


def quantize_single_block(
    model: nn.Module, block: str,
    calibration_batches: Iterable[torch.Tensor], example: torch.Tensor,
) -> nn.Module:
    """Quantize only ``block``; everything else stays FP32 (for sensitivity scans)."""
    qconfig = get_default_qconfig_mapping(ENGINE).global_qconfig
    mapping = QConfigMapping().set_module_name(block, qconfig)
    return _convert(model, mapping, calibration_batches, example)


def serialized_size_mb(model: nn.Module, example: torch.Tensor) -> float:
    """Size of the deployable TorchScript artefact, which is what ships to a device."""
    buf = io.BytesIO()
    with torch.inference_mode():
        torch.jit.save(torch.jit.trace(model, example), buf)
    return buf.tell() / 1e6


def save_torchscript(model: nn.Module, example: torch.Tensor, path: str | Path) -> None:
    with torch.inference_mode():
        torch.jit.save(torch.jit.trace(model, example), str(path))


def export_onnx(model: nn.Module, example: torch.Tensor, path: str | Path) -> None:
    """FP32 ONNX with a dynamic batch dimension (for ONNX Runtime / further conversion)."""
    torch.onnx.export(
        copy.deepcopy(model).cpu().eval(), (example.cpu(),), str(path),
        input_names=["image"], output_names=["logit"],
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
