"""Evaluation protocols that change what the model is allowed to see."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def hold_out_attacks(manifest: pd.DataFrame, groups: Iterable[str]) -> pd.DataFrame:
    """Leave-one-attack-out: drop the given attack groups from train and val only.

    The test split keeps everything, so the held-out attacks are measured as
    genuinely unseen. Removing them from val as well matters: val drives early
    stopping and the operating threshold, and an attack that leaks into val
    leaks into both decisions.
    """
    groups = set(groups)
    unknown = groups - set(manifest.attack_group)
    if unknown:
        raise ValueError(f"unknown attack groups {sorted(unknown)}")
    if "live" in groups:
        raise ValueError("cannot hold out bona fide samples")
    drop = manifest.split.isin(["train", "val"]) & manifest.attack_group.isin(groups)
    return manifest[~drop]
