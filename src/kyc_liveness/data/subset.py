"""Pick a representative subset of CelebA-Spoof subjects from the label file alone.

Why subjects, not images: every later split is subject-disjoint, so the unit we
sample must be the subject. Sampling images would give us fragments of many
people and make the split logic harder, not easier.

Why stratify: the archive is ordered by capture session, so a contiguous slice
misses whole attack types. We stratify on each subject's dominant attack type
so the subset keeps the full set of attacks in roughly the original mix.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

# Positions in the 44-value CelebA-Spoof label vector (see the dataset README).
SPOOF_TYPE_IDX = 40  # 0 = live, 1..10 = attack type
ILLUMINATION_IDX = 41
ENVIRONMENT_IDX = 42
IS_SPOOF_IDX = 43


def image_table(labels: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """One row per image: path, subject, split and the labels we use."""
    paths = list(labels)
    vecs = np.asarray([labels[p] for p in paths], dtype=np.int16)
    parts = pd.Series(paths).str.split("/")  # Data/<split>/<subject>/<live|spoof>/<file>
    return pd.DataFrame({
        "path": paths,
        "split": parts.str[1].to_numpy(),
        "subject": parts.str[2].to_numpy(),
        "spoof_type": vecs[:, SPOOF_TYPE_IDX],
        "illumination": vecs[:, ILLUMINATION_IDX],
        "environment": vecs[:, ENVIRONMENT_IDX],
        "is_spoof": vecs[:, IS_SPOOF_IDX],
    })


def subject_table(images: pd.DataFrame) -> pd.DataFrame:
    """One row per subject with the attributes used for stratification."""
    spoofs = images[images.spoof_type > 0]
    dominant = spoofs.groupby("subject").spoof_type.agg(lambda s: s.mode().iloc[0])
    out = images.groupby("subject").agg(
        n_images=("path", "size"),
        n_live=("is_spoof", lambda s: int((s == 0).sum())),
        n_attack_types=("spoof_type", lambda s: s[s > 0].nunique()),
    )
    out["dominant_attack"] = dominant.reindex(out.index).fillna(0).astype(int)
    return out.reset_index()


def _mix(images: pd.DataFrame, cols: Sequence[str], levels: Mapping[str, Sequence[int]]):
    return np.concatenate([
        images[c].value_counts(normalize=True).reindex(levels[c], fill_value=0).to_numpy()
        for c in cols
    ])


def choose_parts(
    images: pd.DataFrame,
    min_subjects: int,
    cols: Sequence[str] = ("spoof_type", "illumination", "environment"),
) -> list[int]:
    """Greedily pick archive parts whose combined label mix stays closest to the full set.

    Downloading is billed per 1 GB part, so we want few parts; but parts follow
    capture sessions, so a careless pick loses whole attack types. At each step
    add the part that keeps the worst-case share difference (over ``cols``)
    smallest, until the chosen parts hold at least ``min_subjects`` subjects.
    ``images`` needs a ``part`` column.
    """
    levels = {c: sorted(images[c].unique()) for c in cols}
    target = _mix(images, cols, levels)
    by_part = {p: g for p, g in images.groupby("part")}
    chosen: list[int] = []
    n_subj = 0
    while n_subj < min_subjects:
        remaining = [p for p in by_part if p not in chosen]
        if not remaining:
            raise ValueError(f"only {n_subj} subjects available, need {min_subjects}")

        def gap(p: int) -> float:
            cand = pd.concat([by_part[q] for q in [*chosen, p]])
            return float(np.abs(_mix(cand, cols, levels) - target).max())

        chosen.append(min(remaining, key=lambda p: (gap(p), p)))
        n_subj = pd.concat([by_part[q] for q in chosen]).subject.nunique()
    return sorted(chosen)


def stratified_sample(
    subjects: pd.DataFrame, n: int, strata_col: str, seed: int
) -> list[str]:
    """Draw ``n`` subjects with each stratum kept at its original share.

    Allocation uses the largest-remainder method so the stratum sizes add up to
    exactly ``n``. Same inputs and seed always give the same subjects.
    """
    if not 0 < n <= len(subjects):
        raise ValueError(f"n must be in 1..{len(subjects)}, got {n}")
    counts = subjects[strata_col].value_counts().sort_index()
    quota = counts / counts.sum() * n
    alloc = np.floor(quota).astype(int)
    # Hand the leftover slots to the strata with the largest fractional part.
    leftover = n - alloc.sum()
    order = (quota - alloc).sort_values(ascending=False, kind="stable").index
    alloc[order[:leftover]] += 1

    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for stratum, k in alloc.items():
        pool = np.sort(subjects.loc[subjects[strata_col] == stratum, "subject"].to_numpy())
        chosen.extend(rng.choice(pool, size=k, replace=False).tolist())
    return sorted(chosen)
