"""Learning-rate schedule, early stopping and checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch


def warmup_cosine(total_steps: int, warmup_steps: int):
    """LambdaLR factor: linear warm-up to 1, then cosine decay to 0.

    Warm-up matters with a pretrained backbone: the new head starts random and
    its large early gradients would otherwise wreck the pretrained features at
    full learning rate. Cosine then lowers the LR smoothly so the last epochs
    fine-tune instead of bouncing around.
    """
    if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
        raise ValueError("need 0 <= warmup_steps < total_steps")

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return factor


@dataclass
class EarlyStopping:
    """Stop when the monitored value has not improved for ``patience`` epochs.

    ``mode="min"`` for errors such as EER. ``min_delta`` ignores improvements
    too small to be more than noise.
    """

    patience: int
    mode: str = "min"
    min_delta: float = 0.0
    best: float | None = None
    bad_epochs: int = 0

    def step(self, value: float) -> bool:
        """Record one epoch; return True if this is a new best."""
        if self.mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        better = (
            self.best is None
            or (self.mode == "min" and value < self.best - self.min_delta)
            or (self.mode == "max" and value > self.best + self.min_delta)
        )
        if better:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return better

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def save_checkpoint(path: str | Path, **state) -> None:
    """Write atomically: a crash mid-save never leaves a corrupt checkpoint behind."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    # weights_only=False: the checkpoint also holds optimizer state, RNG states
    # and the config dict. Only load checkpoints this project wrote itself.
    return torch.load(path, map_location=map_location, weights_only=False)
