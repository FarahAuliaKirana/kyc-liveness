"""Aggregate error-rate curves for the web demo.

Per-image scores fall under the CelebA-Spoof licence and stay local. What the demo gets is
the share of images that score below each threshold on a fixed grid, i.e. the points of an
ordinary error-rate plot: no image names, no subjects, no single scores.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def threshold_grid(extra: Iterable[float] = (), n: int = 241, span: float = 9.2) -> np.ndarray:
    """Thresholds evenly spaced in logit (0.0001 to 0.9999), plus the exact ones in ``extra``."""
    z = np.linspace(-span, span, n)
    return np.unique(np.r_[1 / (1 + np.exp(-z)), np.asarray(list(extra), float)])


def share_below(scores: pd.Series, grid: np.ndarray) -> list[float]:
    """P(score < t) for each t: the share a threshold t would accept."""
    s = np.sort(np.asarray(scores, float))
    if not len(s):
        raise ValueError("no scores")
    return np.round(np.searchsorted(s, grid, side="left") / len(s), 6).tolist()


def acceptance_curves(df: pd.DataFrame, grid: np.ndarray) -> dict:
    attacks = df[df.is_spoof == 1]
    return {
        "genuine": share_below(df[df.is_spoof == 0].score, grid),
        "attack": share_below(attacks.score, grid),
        "groups": {str(g): share_below(d.score, grid) for g, d in attacks.groupby("attack_group")},
    }
