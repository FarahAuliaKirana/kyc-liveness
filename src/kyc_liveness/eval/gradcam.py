"""Grad-CAM for the single-logit liveness model, plus where its evidence sits.

Training crops are 1.5x the face box, so the face fills the central 2/3 of the
crop and the outer ring is context: hair, background, and for attacks the
edges of the medium (paper border, screen bezel, fingers holding a photo).
``face_share`` measures how much of the CAM mass falls inside the face box,
which tells whether a decision rests on the face itself or on the context.

Only *averaged* heatmaps leave this module's callers: a mean over many crops
shows no identifiable face, so it can be published without the dataset.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on ``layer``'s output.

    ``sign`` per sample chooses the evidence explained: +1 = evidence for
    *attack* (the logit), -1 = evidence for *genuine* (the negated logit).
    """

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        layer.register_forward_hook(self._save_act)

    def _save_act(self, _module, _inp, out: torch.Tensor) -> None:
        self._acts = out
        if out.requires_grad:  # not under no_grad / inference_mode
            out.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._grads = grad

    def __call__(self, x: torch.Tensor, sign: torch.Tensor | None = None,
                 size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (cams (B, h, w) each scaled to [0, 1], logits (B,))."""
        self.model.zero_grad(set_to_none=True)
        x = x.detach().requires_grad_(False)
        with torch.enable_grad():
            logits = self.model(x)
            s = torch.ones_like(logits) if sign is None else sign.to(logits)
            (logits * s).sum().backward()
        acts, grads = self._acts.detach(), self._grads.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)          # GAP of gradients
        cam = F.relu((weights * acts).sum(dim=1))               # (B, h, w)
        if size is not None:
            cam = F.interpolate(cam[:, None], size=(size, size), mode="bilinear",
                                align_corners=False)[:, 0]
        peak = cam.flatten(1).amax(dim=1).clamp_min(1e-12)
        return cam / peak[:, None, None], logits.detach()


def face_mask(size: int, crop_scale: float = 1.5) -> torch.Tensor:
    """Boolean (size, size) mask of the face box inside a ``crop_scale`` crop."""
    side = size / crop_scale
    lo = round((size - side) / 2)
    hi = lo + round(side)
    m = torch.zeros(size, size, dtype=torch.bool)
    m[lo:hi, lo:hi] = True
    return m


def face_share(cams: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Share of each CAM's mass inside ``mask`` (B,). Uniform CAM -> mask area."""
    total = cams.flatten(1).sum(dim=1).clamp_min(1e-12)
    return (cams * mask).flatten(1).sum(dim=1) / total
