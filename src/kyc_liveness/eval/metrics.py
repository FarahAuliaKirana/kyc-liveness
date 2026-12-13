"""Presentation attack detection metrics following ISO/IEC 30107-3.

Conventions used everywhere in this project:

* ``score`` is the model's attack score: higher means "more likely an attack".
* At threshold ``t`` a presentation is classified as an attack when
  ``score >= t`` and as bona fide (live) otherwise.
* ``attack_type`` names the presentation attack instrument (PAI) species,
  e.g. "print", "replay", "3d_mask". Bona fide samples have ``is_attack = 0``
  and their attack_type is ignored.

Definitions (ISO/IEC 30107-3):

* APCER(PAI) = share of attacks of that species wrongly accepted as bona fide.
  The standard asks for APCER *per species*; the system-level APCER is the
  worst species (``apcer_max``), because an attacker picks the weakest spot.
* BPCER = share of bona fide presentations wrongly rejected as attacks.
* ACER = (APCER_max + BPCER) / 2. Widely reported in papers, so it is kept for
  comparison, but the 2023 edition of the standard advises against averaging
  the two errors (they have very different costs). The project's real decision
  metric is BPCER at a fixed APCER.
* EER = the error rate where pooled APCER equals BPCER (threshold-free summary).
* BPCER@APCER=x: fix the threshold so that APCER_max <= x, then report BPCER.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PadMetrics:
    threshold: float
    apcer: dict[str, float]  # per attack species
    apcer_max: float
    bpcer: float
    acer: float


def _arrays(scores: ArrayLike, is_attack: ArrayLike, attack_type: ArrayLike | None = None):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(is_attack).astype(bool)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and is_attack must be 1-D arrays of equal length")
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    if y.all() or not y.any():
        raise ValueError("need both bona fide and attack samples")
    if attack_type is None:
        return s, y, None
    a = np.asarray(attack_type).astype(str)
    if a.shape != s.shape:
        raise ValueError("attack_type must match scores in length")
    return s, y, a


def pad_metrics(
    scores: ArrayLike, is_attack: ArrayLike, attack_type: ArrayLike, threshold: float
) -> PadMetrics:
    """APCER per species, APCER_max, BPCER and ACER at a fixed threshold."""
    s, y, a = _arrays(scores, is_attack, attack_type)
    accepted = s < threshold  # classified as bona fide
    apcer = {str(sp): float(accepted[y & (a == sp)].mean()) for sp in np.unique(a[y])}
    apcer_max = max(apcer.values())
    bpcer = float((~accepted[~y]).mean())
    return PadMetrics(threshold, apcer, apcer_max, bpcer, (apcer_max + bpcer) / 2)


def eer(scores: ArrayLike, is_attack: ArrayLike) -> tuple[float, float]:
    """Equal error rate with pooled APCER, and the threshold where it occurs.

    Every distinct score is tried as a threshold; the one where |APCER - BPCER|
    is smallest wins and the EER is reported as the mean of the two there.
    On finite data the curves are step functions, so they rarely cross exactly.
    """
    s, y, _ = _arrays(scores, is_attack)
    thresholds = np.unique(s)
    att, bona = np.sort(s[y]), np.sort(s[~y])
    # APCER(t) = #attacks with score < t / n_att ; BPCER(t) = #bona with score >= t / n_bona
    apcer = np.searchsorted(att, thresholds, side="left") / len(att)
    bpcer = 1 - np.searchsorted(bona, thresholds, side="left") / len(bona)
    i = int(np.argmin(np.abs(apcer - bpcer)))
    return float((apcer[i] + bpcer[i]) / 2), float(thresholds[i])


def threshold_at_apcer(
    scores: ArrayLike, is_attack: ArrayLike, attack_type: ArrayLike, target: float
) -> float:
    """Largest threshold that keeps APCER <= ``target`` for *every* attack species.

    Lowering the threshold flags more samples as attacks: APCER falls, BPCER
    rises. So the best threshold for a given APCER budget is the largest one
    that still meets it. For a species with n attacks, at most k = floor(target*n)
    may be accepted; with sorted scores x_0 <= x_1 <= ..., choosing t = x_k
    accepts only scores strictly below x_k, which is at most k of them.
    """
    if not 0 <= target < 1:
        raise ValueError("target must be in [0, 1)")
    s, y, a = _arrays(scores, is_attack, attack_type)
    limits = []
    for sp in np.unique(a[y]):
        x = np.sort(s[y & (a == sp)])
        k = math.floor(target * len(x) + 1e-9)  # guard against 0.01*100 = 0.99999...
        limits.append(x[k])
    return float(min(limits))


def bpcer_at_apcer(
    scores: ArrayLike, is_attack: ArrayLike, attack_type: ArrayLike, target: float = 0.01
) -> tuple[float, float]:
    """BPCER at the threshold from :func:`threshold_at_apcer`; returns (bpcer, threshold)."""
    t = threshold_at_apcer(scores, is_attack, attack_type, target)
    return pad_metrics(scores, is_attack, attack_type, t).bpcer, t
