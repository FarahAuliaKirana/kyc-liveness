"""Subset selection must be exact, proportional and reproducible."""

import pandas as pd
import pytest

from kyc_liveness.data.subset import (
    choose_parts,
    image_table,
    stratified_sample,
    subject_table,
)


def _label(spoof_type: int, illum: int = 1) -> list[int]:
    vec = [0] * 44
    vec[40], vec[41], vec[42], vec[43] = spoof_type, illum, 1, int(spoof_type > 0)
    return vec


def test_image_and_subject_tables():
    labels = {
        "Data/train/1/live/a.jpg": _label(0),
        "Data/train/1/spoof/b.jpg": _label(3),
        "Data/train/1/spoof/c.jpg": _label(3),
        "Data/train/1/spoof/d.jpg": _label(5),
        "Data/train/2/live/e.jpg": _label(0),
    }
    subj = subject_table(image_table(labels)).set_index("subject")
    assert subj.loc["1", "dominant_attack"] == 3
    assert subj.loc["1", "n_attack_types"] == 2
    assert subj.loc["1", "n_live"] == 1
    assert subj.loc["2", "dominant_attack"] == 0  # live-only subject


def _subjects() -> pd.DataFrame:
    # 60 / 30 / 10 split across three strata.
    strata = [1] * 60 + [2] * 30 + [3] * 10
    return pd.DataFrame({"subject": [str(i) for i in range(100)], "dominant_attack": strata})


def test_sample_is_exact_and_proportional():
    picked = stratified_sample(_subjects(), n=20, strata_col="dominant_attack", seed=0)
    assert len(picked) == len(set(picked)) == 20
    by_stratum = _subjects().set_index("subject").loc[picked].dominant_attack.value_counts()
    assert by_stratum.to_dict() == {1: 12, 2: 6, 3: 2}


def test_sample_is_reproducible_and_seed_dependent():
    a = stratified_sample(_subjects(), 20, "dominant_attack", seed=42)
    b = stratified_sample(_subjects(), 20, "dominant_attack", seed=42)
    c = stratified_sample(_subjects(), 20, "dominant_attack", seed=7)
    assert a == b
    assert a != c


def test_choose_parts_prefers_mixed_parts():
    # Part 1 is attack-type-1 only, part 2 attack-type-2 only, part 3 has both.
    rows = []
    for part, types in {1: [1, 1], 2: [2, 2], 3: [1, 2]}.items():
        for s in range(10):
            for t in types:
                rows.append({"subject": f"{part}-{s}", "part": part, "spoof_type": t})
    images = pd.DataFrame(rows)
    assert choose_parts(images, min_subjects=10, cols=["spoof_type"]) == [3]
    assert len(choose_parts(images, min_subjects=20, cols=["spoof_type"])) == 2
    with pytest.raises(ValueError):
        choose_parts(images, min_subjects=31, cols=["spoof_type"])


def test_sample_rejects_bad_n():
    with pytest.raises(ValueError):
        stratified_sample(_subjects(), 0, "dominant_attack", seed=0)
    with pytest.raises(ValueError):
        stratified_sample(_subjects(), 101, "dominant_attack", seed=0)
