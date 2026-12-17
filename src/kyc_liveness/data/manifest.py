"""Build the manifest: one row per image with everything training and evaluation need.

The manifest is the single source of truth downstream. Datasets read image
paths from it, splits live in it, and every per-attack / per-condition metric
groups by its columns. It is a CSV next to the data (never committed), and it
can be built from the label files alone, before the images are extracted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from kyc_liveness.data.splits import assert_subject_disjoint, subject_disjoint_split
from kyc_liveness.data.subset import image_table, subject_table

# Label meanings from the CelebA-Spoof paper (Zhang et al., ECCV 2020).
ATTACK_NAMES = {
    0: "live", 1: "photo", 2: "poster", 3: "a4",
    4: "face_mask", 5: "upper_body_mask", 6: "region_mask",
    7: "pc", 8: "pad", 9: "phone", 10: "3d_mask",
}
# Coarser groups used in the report. "paper_cut" covers the cut-out paper masks;
# "replay" is a face shown on a screen.
ATTACK_GROUPS = {
    0: "live", 1: "print", 2: "print", 3: "print",
    4: "paper_cut", 5: "paper_cut", 6: "paper_cut",
    7: "replay", 8: "replay", 9: "replay", 10: "3d_mask",
}
# 0 = not applicable: live images carry no capture-condition label. Spelled out on purpose:
# pandas reads "n/a", "NA" and "None" in a CSV as missing values.
ILLUMINATION_NAMES = {0: "not_applicable", 1: "normal", 2: "strong", 3: "back", 4: "dark"}
ENVIRONMENT_NAMES = {0: "not_applicable", 1: "indoor", 2: "outdoor"}

SENSOR_GROUPS = ("low", "middle", "high")


def sensor_quality(paths: Iterable[str], protocol2_train: Mapping[str, set[str]]) -> pd.Series:
    """Recover each image's sensor-quality group from CelebA-Spoof protocol 2.

    Protocol 2 ships, for each group g, a ``train_label.json`` that holds every
    image *not* taken with a g-quality sensor. So an image listed in exactly two
    of the three train files belongs to the third group. Anything else (listed
    in none, or in all three) is left as "unknown".
    """
    out = {}
    for p in paths:
        missing = [g for g in SENSOR_GROUPS if p not in protocol2_train[g]]
        out[p] = missing[0] if len(missing) == 1 else "unknown"
    return pd.Series(out, name="sensor_quality")


def build_manifest(
    labels: Mapping[str, Sequence[int]],
    subjects: Iterable[str],
    protocol2_train: Mapping[str, set[str]],
    fractions: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> pd.DataFrame:
    """Return the manifest for ``subjects``, split subject-disjointly.

    Columns: path, bbox_path, subject, split, is_spoof, spoof_type, attack_name,
    attack_group, illumination, environment, sensor_quality.
    """
    keep = set(subjects)
    images = image_table(labels)
    images = images[images.subject.isin(keep)].reset_index(drop=True)
    missing = keep - set(images.subject)
    if missing:
        raise ValueError(f"{len(missing)} subjects have no labels, e.g. {sorted(missing)[:5]}")

    split = subject_disjoint_split(subject_table(images), fractions=fractions, seed=seed)
    images["split"] = images.subject.map(split)
    assert_subject_disjoint(images)

    stem = images.path.str.rsplit(".", n=1).str[0]
    out = pd.DataFrame({
        "path": images.path,
        "bbox_path": stem + "_BB.txt",
        "subject": images.subject,
        "split": images.split,
        "is_spoof": images.is_spoof.astype(int),
        "spoof_type": images.spoof_type.astype(int),
        "attack_name": images.spoof_type.map(ATTACK_NAMES),
        "attack_group": images.spoof_type.map(ATTACK_GROUPS),
        "illumination": images.illumination.map(ILLUMINATION_NAMES),
        "environment": images.environment.map(ENVIRONMENT_NAMES),
        "sensor_quality": sensor_quality(images.path, protocol2_train).to_numpy(),
    })
    _check(out)
    return out.sort_values(["split", "subject", "path"]).reset_index(drop=True)


def _check(m: pd.DataFrame) -> None:
    """Invariants that would silently corrupt every metric if broken."""
    if m.isna().any().any():
        bad = m.columns[m.isna().any()].tolist()
        raise ValueError(f"unmapped label values in columns {bad}")
    if not m.path.is_unique:
        raise ValueError("duplicate image paths")
    live = m.spoof_type == 0
    if not (m.is_spoof == (~live).astype(int)).all():
        raise ValueError("is_spoof disagrees with spoof_type")
