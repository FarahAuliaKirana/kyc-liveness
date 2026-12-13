"""Subject-level (cluster) bootstrap confidence intervals.

Images of one person are strongly correlated: same face, same session, often
the same attack instrument. Resampling *images* treats 60 near-duplicates as
60 independent pieces of evidence and makes the interval far too narrow.
Resampling *subjects* (with all their images) matches what we actually want
to generalise to: new people.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def subject_bootstrap_ci(
    df: pd.DataFrame,
    metric: Callable[[pd.DataFrame], float],
    subject_col: str = "subject",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile (1 - alpha) CI of ``metric(df)``.

    Each replicate draws as many subjects as there are, with replacement, and
    stacks all rows of the drawn subjects (a subject drawn twice counts twice).
    Replicates where the metric cannot be computed (e.g. no bona fide sample
    drawn) raise ValueError inside ``metric`` and are skipped; if more than 1%
    are skipped the result would be biased, so we fail instead.

    Returns:
        (point, low, high)
    """
    point = float(metric(df))
    codes, uniques = pd.factorize(df[subject_col], sort=True)
    rows_of = [np.flatnonzero(codes == i) for i in range(len(uniques))]
    rng = np.random.default_rng(seed)

    stats = []
    for _ in range(n_boot):
        drawn = rng.integers(0, len(uniques), size=len(uniques))
        idx = np.concatenate([rows_of[i] for i in drawn])
        try:
            stats.append(float(metric(df.iloc[idx])))
        except ValueError:
            continue
    if len(stats) < 0.99 * n_boot:
        raise ValueError(f"metric failed on {n_boot - len(stats)} of {n_boot} replicates")
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)
