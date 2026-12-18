"""Auxiliary loss for generalising to attack types never seen in training.

Leave-one-attack-out showed the weakness: a binary classifier learns "what the
known attacks look like", and a new attack type that looks like none of them
lands on the genuine side. Genuine faces, in contrast, are one class that does
not change when attackers do.

``live_compact_loss`` builds on that asymmetry (the idea behind single-side
domain generalisation, Jia et al., CVPR 2020): pull the embeddings of genuine
faces in a batch together around their mean, and push every attack at least a
margin away from that mean. No attack cluster is formed, so the model is not
rewarded for recognising specific attack types, only for "not like genuine".

Embeddings are L2-normalised, so distances lie in [0, 2] and the margin is on
the same scale whatever the backbone.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def live_compact_loss(emb: torch.Tensor, y: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """``emb`` (B, D) embeddings, ``y`` (B,) labels with 1 = attack.

    compact: mean squared distance of genuine embeddings to their batch mean.
    separate: mean squared hinge on attacks closer than ``margin`` to that mean.
    The mean is detached in the second term, so attacks move away from the
    genuine cluster instead of dragging it along.
    """
    z = F.normalize(emb.float(), dim=1)
    live = z[y < 0.5]
    if len(live) < 2:  # no reference point in this batch
        return z.sum() * 0.0
    centre = live.mean(dim=0)
    compact = (live - centre).pow(2).sum(dim=1).mean()
    attacks = z[y >= 0.5]
    if len(attacks) == 0:
        return compact
    dist = (attacks - centre.detach()).pow(2).sum(dim=1).clamp_min(1e-12).sqrt()
    separate = F.relu(margin - dist).pow(2).mean()
    return compact + separate
