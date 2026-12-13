"""Acceptance tests for subject-disjoint splitting and the leakage check."""

import numpy as np
import pandas as pd
import pytest

from kyc_liveness.data.splits import SPLITS, assert_subject_disjoint, subject_disjoint_split


def _subjects(sizes: dict[int, int]) -> pd.DataFrame:
    """Toy subject table: {stratum: n_subjects}."""
    rows, i = [], 0
    for stratum, n in sizes.items():
        for _ in range(n):
            rows.append({"subject": f"s{i:04d}", "dominant_attack": stratum})
            i += 1
    return pd.DataFrame(rows)


SUBJECTS = _subjects({0: 7, 1: 200, 2: 130, 3: 41, 7: 20})


# --- subject_disjoint_split -------------------------------------------------

def test_returns_one_label_per_subject():
    split = subject_disjoint_split(SUBJECTS, seed=0)
    assert isinstance(split, pd.Series)
    assert split.name == "split"
    assert split.index.is_unique
    assert set(split.index) == set(SUBJECTS.subject)  # nobody lost, nobody added
    assert set(split.unique()) <= set(SPLITS)


def test_splits_are_disjoint_sets_of_subjects():
    split = subject_disjoint_split(SUBJECTS, seed=0)
    groups = {name: set(split[split == name].index) for name in SPLITS}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]


@pytest.mark.parametrize("fractions", [(0.70, 0.15, 0.15), (0.8, 0.1, 0.1), (0.6, 0.2, 0.2)])
def test_sizes_follow_fractions_within_each_stratum(fractions):
    split = subject_disjoint_split(SUBJECTS, fractions=fractions, seed=0)
    table = SUBJECTS.assign(split=SUBJECTS.subject.map(split))
    for stratum, g in table.groupby("dominant_attack"):
        counts = g.split.value_counts().reindex(SPLITS, fill_value=0)
        expected = np.array(fractions) * len(g)
        assert counts.sum() == len(g)
        assert np.all(np.abs(counts.to_numpy() - expected) < 1), (stratum, counts.to_dict())


def test_same_seed_same_split_other_seed_differs():
    a = subject_disjoint_split(SUBJECTS, seed=123)
    b = subject_disjoint_split(SUBJECTS, seed=123)
    c = subject_disjoint_split(SUBJECTS, seed=124)
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())
    assert not a.sort_index().equals(c.sort_index())


def test_input_row_order_does_not_matter():
    a = subject_disjoint_split(SUBJECTS, seed=5)
    shuffled = SUBJECTS.sample(frac=1, random_state=99)
    b = subject_disjoint_split(shuffled, seed=5)
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


@pytest.mark.parametrize("bad", [(0.7, 0.2), (0.7, 0.2, 0.2), (1.0, 0.0, 0.0), (0.9, 0.2, -0.1)])
def test_rejects_bad_fractions(bad):
    with pytest.raises(ValueError):
        subject_disjoint_split(SUBJECTS, fractions=bad, seed=0)


def test_rejects_duplicate_subjects():
    dup = pd.concat([SUBJECTS, SUBJECTS.head(1)])
    with pytest.raises(ValueError):
        subject_disjoint_split(dup, seed=0)


# --- assert_subject_disjoint (the leakage test) ----------------------------

def _images_from(split: pd.Series, per_subject: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "subject": np.repeat(split.index.to_numpy(), per_subject),
        "split": np.repeat(split.to_numpy(), per_subject),
    })


def test_no_leak_in_a_correct_split():
    images = _images_from(subject_disjoint_split(SUBJECTS, seed=0))
    assert assert_subject_disjoint(images) is None


def test_detects_a_single_leaked_image():
    images = _images_from(subject_disjoint_split(SUBJECTS, seed=0))
    victim = images[images.split == "train"].subject.iloc[0]
    leak = pd.DataFrame({"subject": [victim], "split": ["test"]})
    with pytest.raises(ValueError, match=victim):
        assert_subject_disjoint(pd.concat([images, leak], ignore_index=True))


def test_image_level_random_split_is_caught():
    # The classic mistake: shuffling images instead of subjects.
    images = _images_from(pd.Series(["train"] * len(SUBJECTS), index=SUBJECTS.subject))
    rng = np.random.default_rng(0)
    images["split"] = rng.choice(SPLITS, size=len(images), p=[0.7, 0.15, 0.15])
    with pytest.raises(ValueError):
        assert_subject_disjoint(images)
