"""Manifest building on a tiny synthetic label set (no real data needed)."""

import pandas as pd
import pytest

from kyc_liveness.data.manifest import build_manifest, sensor_quality


def _vec(spoof_type: int, illum: int = 0, env: int = 0) -> list[int]:
    v = [0] * 44
    v[40], v[41], v[42], v[43] = spoof_type, illum, env, int(spoof_type > 0)
    return v


def _labels(n_subjects: int = 20) -> dict[str, list[int]]:
    labels = {}
    for s in range(n_subjects):
        labels[f"Data/train/{s}/live/{s}_0.jpg"] = _vec(0)
        # Two strata of 10 subjects: big enough that val and test both get someone.
        labels[f"Data/train/{s}/spoof/{s}_1.jpg"] = _vec(4 + s % 2, illum=1 + s % 4, env=1)
    return labels


def test_sensor_quality_is_the_group_left_out():
    p2 = {"low": {"a", "c"}, "middle": {"b", "c"}, "high": {"a", "b", "c"}}
    q = sensor_quality(["a", "b", "c", "d"], p2)
    assert q.to_dict() == {"a": "middle", "b": "low", "c": "unknown", "d": "unknown"}


def test_manifest_columns_and_mapping():
    labels = _labels()
    p2 = {g: set(labels) for g in ("low", "middle", "high")}
    m = build_manifest(labels, [str(s) for s in range(20)], p2, seed=0)

    assert len(m) == 40
    assert set(m.split) == {"train", "val", "test"}
    assert (m.groupby("subject").split.nunique() == 1).all()
    row = m.set_index("path").loc["Data/train/3/spoof/3_1.jpg"]
    assert row.bbox_path == "Data/train/3/spoof/3_1_BB.txt"
    assert row.attack_name == "upper_body_mask" and row.attack_group == "paper_cut"  # 4 + 3 % 2
    assert row.is_spoof == 1
    live = m.set_index("path").loc["Data/train/3/live/3_0.jpg"]
    assert live.attack_group == "live" and live.illumination == "not_applicable"


def test_manifest_survives_csv_roundtrip(tmp_path):
    # Regression: "n/a" labels came back as NaN after to_csv/read_csv.
    labels = _labels()
    p2 = {g: set() for g in ("low", "middle", "high")}
    m = build_manifest(labels, [str(s) for s in range(20)], p2)
    m.to_csv(tmp_path / "m.csv", index=False)
    back = pd.read_csv(tmp_path / "m.csv", dtype={"subject": str})
    assert not back.isna().any().any()


def test_manifest_rejects_subjects_without_labels():
    labels = _labels(5)
    p2 = {g: set() for g in ("low", "middle", "high")}
    with pytest.raises(ValueError, match="no labels"):
        build_manifest(labels, ["0", "1", "999"], p2)


def test_manifest_rejects_unknown_attack_code():
    labels = _labels(5)
    labels["Data/train/0/spoof/bad.jpg"] = _vec(42)
    p2 = {g: set() for g in ("low", "middle", "high")}
    with pytest.raises(ValueError, match="unmapped"):
        build_manifest(labels, [str(s) for s in range(5)], p2)


def test_manifest_is_deterministic():
    labels = _labels()
    p2 = {g: set() for g in ("low", "middle", "high")}
    subjects = [str(s) for s in range(20)]
    pd.testing.assert_frame_equal(
        build_manifest(labels, subjects, p2, seed=1), build_manifest(labels, subjects, p2, seed=1)
    )
