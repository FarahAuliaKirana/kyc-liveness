"""The demo must show the same numbers as the reports, and nothing per image."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kyc_liveness.decision.cost_model import (
    CostAssumptions,
    Policy,
    expected_cost,
    outcome_rates,
)
from kyc_liveness.eval.curves import acceptance_curves, share_below, threshold_grid

DATA_JS = Path(__file__).parents[1] / "docs" / "demo" / "data.js"


@pytest.fixture(scope="module")
def demo():
    text = DATA_JS.read_text(encoding="utf-8")
    return json.loads(re.search(r"window\.DEMO = (.*);", text).group(1))


def test_share_below_excludes_the_threshold_itself():
    assert share_below(pd.Series([0.1, 0.5, 0.9, 0.5]), np.array([0.1, 0.5, 0.95])) == [0, 0.25, 1]


def test_curves_match_outcome_rates():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"score": rng.random(400), "is_spoof": rng.integers(0, 2, 400)})
    df["attack_group"] = np.where(df.is_spoof == 1, "print", "live")
    grid = threshold_grid([0.3, 0.8])
    c, (i, j) = acceptance_curves(df, grid), np.searchsorted(grid, [0.3, 0.8])
    r = outcome_rates(df.score, df.is_spoof, Policy(0.3, 0.8))
    assert c["attack"][i] == pytest.approx(r["attack_accept"], abs=1e-6)
    assert 1 - c["genuine"][j] == pytest.approx(r["genuine_reject"], abs=1e-6)
    assert list(c["groups"]) == ["print"]


@pytest.mark.parametrize("policy, cost", [
    ("iso_apcer1", 1.64), ("cost_binary", 1.04), ("cost_3way", 0.51), ("served", 0.54)])
def test_published_curves_reproduce_the_readme_costs(demo, policy, cost):
    i, j = (demo["grid"].index(t) for t in demo["policies"][policy])
    att, gen = demo["curves"]["attack"], demo["curves"]["genuine"]
    rates = {"attack_accept": att[i], "attack_retry": att[j] - att[i],
             "genuine_reject": 1 - gen[j], "genuine_retry": gen[j] - gen[i]}
    per_1000 = 1000 * expected_cost(rates, CostAssumptions(**demo["assumptions"]))
    assert per_1000 / 1e6 == pytest.approx(cost, abs=0.006)


def test_published_data_is_aggregate_only(demo):
    assert set(demo) == {"test", "robustness", "grid", "curves", "policies", "assumptions",
                         "unseen"}
    assert len(demo["grid"]) < 300  # a fixed grid, not the 18,250 image scores
    assert not re.search(r"\.(jpg|png)|Data/|subject\"", DATA_JS.read_text(encoding="utf-8"))
