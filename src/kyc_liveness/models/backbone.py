"""Mobile-friendly torchvision backbones with a single-logit attack head.

One logit + BCEWithLogitsLoss instead of two logits + softmax: the task is
binary, and sigmoid(logit) is directly the attack score the metric code
expects (higher = attack).
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class LivenessNet(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(-1)  # (B, 1) -> (B,) logits

    def forward_with_embedding(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits (B,), embedding (B, D)): the input of the last linear layer.

        Same computation as ``forward`` (torchvision's MobileNetV3/EfficientNet:
        features -> avgpool -> flatten -> classifier), split before the head.
        """
        net = self.backbone
        h = torch.flatten(net.avgpool(net.features(x)), 1)
        emb = net.classifier[:-1](h)
        return net.classifier[-1](emb).squeeze(-1), emb


def build_model(name: str = "mobilenet_v3_small", pretrained: bool = True) -> LivenessNet:
    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
    else:
        raise ValueError(f"unknown model {name!r}")
    # Both models end in classifier[-1] = Linear(features, 1000): swap for 1 output.
    last = net.classifier[-1]
    net.classifier[-1] = nn.Linear(last.in_features, 1)
    return LivenessNet(net)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
