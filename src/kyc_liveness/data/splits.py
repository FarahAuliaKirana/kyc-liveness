"""Subject-disjoint train / val / test splits.

Every image of a person must land in exactly one split. If the same face is in
train and test, the model can score well by recognising the person (or the
capture session) instead of learning what a spoof looks like, and the test
metrics stop meaning anything for new users.

The tests in tests/test_splits.py are the acceptance criteria.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def subject_disjoint_split(
    subjects: pd.DataFrame,
    fractions: Sequence[float] = (0.70, 0.15, 0.15),
    strata_col: str = "dominant_attack",
    seed: int = 0,
) -> pd.Series:
    """Assign every subject to exactly one of "train", "val", "test".

    Args:
        subjects: one row per subject, with a ``subject`` column (unique ids)
            and a ``strata_col`` column (e.g. the subject's dominant attack type).
        fractions: share of subjects for train, val, test. Must be 3 positive
            numbers that sum to 1 (allow a float tolerance of 1e-6).
        strata_col: column to stratify on. Inside each stratum, subjects are
            split by ``fractions`` so every split gets a similar attack mix.
        seed: same inputs + same seed -> exactly the same assignment.

    Returns:
        ``pd.Series`` indexed by subject id, values in ``SPLITS``, name "split".

    Raises:
        ValueError: if ``fractions`` is invalid or subject ids are not unique.

    Requirements (checked by the tests):
        * every subject appears exactly once; no subject is lost or added
        * within each stratum, split sizes differ from ``fractions * n`` by
          less than 1 subject (use a rounding rule that keeps the total exact)
        * deterministic for a given seed, and a different seed changes it
        * do not use Python's global ``random`` or ``np.random.seed``;
          create a local generator from ``seed``

    """
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (3,) or np.any(fractions <= 0) or abs(fractions.sum() - 1) > 1e-6:
        raise ValueError(f"fractions must be 3 positive numbers summing to 1, got {fractions}")
    if not subjects["subject"].is_unique:
        raise ValueError("subject ids must be unique: one row per subject")

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    # sort=True + sorting ids inside each stratum: the result depends only on
    # the data and the seed, never on the row order of the input frame.
    for _, group in subjects.groupby(strata_col, sort=True):
        ids = np.sort(group["subject"].to_numpy())
        ids = rng.permutation(ids)
        sizes = _allocate(len(ids), fractions)
        cuts = np.cumsum(sizes)[:-1]
        for name, chunk in zip(SPLITS, np.split(ids, cuts), strict=True):
            assignment.update(dict.fromkeys(chunk, name))

    return pd.Series(assignment, name="split").rename_axis("subject")


def _allocate(n: int, fractions: np.ndarray) -> np.ndarray:
    """Split ``n`` items by ``fractions`` with whole numbers that add up to ``n``.

    Largest-remainder method: take the floor of every share, then give the
    leftover items to the shares with the biggest fractional parts. Each size
    ends up within 1 of its exact share ``fractions * n``.
    """
    exact = fractions * n
    sizes = np.floor(exact).astype(int)
    leftover = n - sizes.sum()
    # stable sort + earlier split wins ties, so the rule is fully deterministic
    order = np.argsort(-(exact - sizes), kind="stable")
    sizes[order[:leftover]] += 1
    return sizes


def assert_subject_disjoint(images: pd.DataFrame) -> None:
    """Fail loudly if any subject's images appear in more than one split.

    Args:
        images: one row per image with ``subject`` and ``split`` columns.

    Raises:
        ValueError: listing (up to 10 of) the leaking subject ids and how many
            there are in total. Return None when there is no leak.

    This is the leakage test the README will point to. It runs on the real
    manifest too, not only on toy data, so it is vectorised (~120k rows).
    """
    splits_per_subject = images.groupby("subject")["split"].nunique()
    leaked = splits_per_subject[splits_per_subject > 1].index.astype(str)
    if len(leaked):
        shown = ", ".join(sorted(leaked)[:10])
        raise ValueError(f"{len(leaked)} subject(s) appear in more than one split: {shown}")
