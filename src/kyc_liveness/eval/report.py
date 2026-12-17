"""Evaluation report: thresholds fixed on val, metrics with CIs on test, breakdowns.

Protocol (the part that is easy to get wrong):
1. Choose operating thresholds on the *validation* scores only.
2. Freeze them and apply to the test scores.
3. A test-optimal number (threshold tuned on test) is reported separately and
   labelled as such: it is an upper bound, not a result.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from kyc_liveness.eval.bootstrap import subject_bootstrap_ci, subject_rate_ci
from kyc_liveness.eval.metrics import bpcer_at_apcer, eer, pad_metrics, threshold_at_apcer

SPECIES_COL = "attack_name"  # ISO 30107-3 APCER is per PAI species


def operating_thresholds(val: pd.DataFrame, apcer_target: float = 0.01) -> dict[str, float]:
    return {
        f"apcer{apcer_target:g}": threshold_at_apcer(
            val.score, val.is_spoof, val[SPECIES_COL], apcer_target
        ),
        "eer": eer(val.score, val.is_spoof)[1],
    }


def headline(test: pd.DataFrame, threshold: float, n_boot: int = 1000, seed: int = 0) -> dict:
    """APCER_max, BPCER, ACER at a frozen threshold, plus EER; each with a subject CI."""

    def at_t(attr):
        return lambda d: getattr(pad_metrics(d.score, d.is_spoof, d[SPECIES_COL], threshold), attr)

    out = {"threshold": threshold}
    for name, fn in [("apcer_max", at_t("apcer_max")), ("bpcer", at_t("bpcer")),
                     ("acer", at_t("acer")), ("eer", lambda d: eer(d.score, d.is_spoof)[0])]:
        point, lo, hi = subject_bootstrap_ci(test, fn, n_boot=n_boot, seed=seed)
        out[name] = {"value": point, "ci95": [lo, hi]}
    oracle, _ = bpcer_at_apcer(test.score, test.is_spoof, test[SPECIES_COL], 0.01)
    out["bpcer_at_apcer1_test_tuned"] = oracle
    return out


def breakdown(df: pd.DataFrame, threshold: float, by: str | Sequence[str]) -> pd.DataFrame:
    """Per-group error rates at a frozen threshold.

    APCER is computed on the group's attacks and BPCER on its bona fide rows,
    so a group with only one kind (e.g. illumination labels exist only for
    attacks in CelebA-Spoof) gets NaN for the other instead of a fake 0.
    """
    rows = []
    for key, g in df.groupby(by, dropna=False):
        att, bona = g[g.is_spoof == 1], g[g.is_spoof == 0]
        apcer = _rate_ci(att, att.score < threshold)
        bpcer = _rate_ci(bona, bona.score >= threshold)
        rows.append({
            **dict(zip([by] if isinstance(by, str) else by,
                       key if isinstance(key, tuple) else (key,), strict=True)),
            "subjects": g.subject.nunique(),
            "attacks": len(att),
            "bona_fide": len(bona),
            "apcer": apcer[0], "apcer_lo": apcer[1], "apcer_hi": apcer[2],
            "bpcer": bpcer[0], "bpcer_lo": bpcer[1], "bpcer_hi": bpcer[2],
        })
    return pd.DataFrame(rows)


def _rate_ci(rows: pd.DataFrame, is_error: pd.Series) -> tuple[float, float, float]:
    """Subject-level 95% CI for an error rate; NaNs when the group has no such rows."""
    if rows.empty:
        return np.nan, np.nan, np.nan
    per = is_error.groupby(rows.subject).agg(["sum", "size"])
    return subject_rate_ci(per["sum"].to_numpy(), per["size"].to_numpy())


def calibration(df: pd.DataFrame, bins: int = 10) -> tuple[float, pd.DataFrame]:
    """Expected calibration error of the attack probability, with the reliability table.

    ECE = sum over bins of (bin share) * |mean predicted - observed attack rate|.
    A well-ranked but overconfident model can have near-zero EER and a large
    ECE; that matters once scores feed a cost-based decision.
    """
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(df.score, edges[1:-1]), 0, bins - 1)
    table = (df.assign(bin=which)
               .groupby("bin")
               .agg(n=("score", "size"), predicted=("score", "mean"), observed=("is_spoof", "mean"))
               .reset_index())
    ece = float((table.n / len(df) * (table.predicted - table.observed).abs()).sum())
    return ece, table
