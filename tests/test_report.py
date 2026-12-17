"""Report helpers: breakdown CIs, calibration, rate bootstrap."""

import numpy as np
import pandas as pd
import pytest

from kyc_liveness.eval.bootstrap import subject_rate_ci
from kyc_liveness.eval.report import breakdown, calibration


def test_subject_rate_ci_point_and_bounds():
    point, lo, hi = subject_rate_ci(np.array([0, 1, 2, 0]), np.array([10, 10, 10, 10]))
    assert point == pytest.approx(3 / 40)
    assert lo <= point <= hi
    assert subject_rate_ci(np.array([]), np.array([]))[0] != subject_rate_ci(
        np.array([]), np.array([]))[0]  # NaN when there is nothing to estimate


def test_breakdown_rates_and_nan_for_missing_class():
    df = pd.DataFrame({
        "subject": ["a", "a", "b", "b", "c", "c"],
        "is_spoof": [1, 1, 1, 0, 0, 0],
        "score": [0.9, 0.2, 0.8, 0.7, 0.1, 0.3],
        "group": ["x", "x", "y", "y", "y", "y"],
    })
    t = breakdown(df, threshold=0.5, by="group").set_index("group")
    assert t.loc["x", "apcer"] == pytest.approx(0.5)      # 0.2 accepted
    assert np.isnan(t.loc["x", "bpcer"])                  # no bona fide in x
    assert t.loc["y", "bpcer"] == pytest.approx(1 / 3)    # 0.7 rejected
    assert t.loc["y", "subjects"] == 2


def test_calibration_perfect_and_overconfident():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    ece_good, _ = calibration(pd.DataFrame({"score": p, "is_spoof": y}))
    ece_bad, _ = calibration(pd.DataFrame({"score": (p > 0.5).astype(float), "is_spoof": y}))
    assert ece_good < 0.02 < ece_bad
