"""Cost model checked by hand on a toy set.

    genuine scores: 0.1 0.2 0.6 0.9      attack scores: 0.3 0.7 0.8 0.95
"""

import numpy as np
import pytest

from kyc_liveness.decision.cost_model import (
    CostAssumptions,
    Policy,
    best_policy,
    cap_genuine_accept,
    expected_cost,
    outcome_rates,
)

S = [0.1, 0.2, 0.6, 0.9, 0.3, 0.7, 0.8, 0.95]
Y = [0, 0, 0, 0, 1, 1, 1, 1]
C = CostAssumptions(attack_prevalence=0.1, fraud_loss=1000, false_reject=100,
                    retry_genuine=10, retry_attack_review=20, retry_catch_rate=0.9)


def test_outcome_rates_three_way():
    r = outcome_rates(S, Y, Policy(0.25, 0.75))
    # attacks: 0.3, 0.7 retry; 0.8, 0.95 reject ; genuine: 0.1, 0.2 accept; 0.6 retry; 0.9 reject
    assert r == {"attack_accept": 0.0, "attack_retry": 0.5,
                 "genuine_reject": 0.25, "genuine_retry": 0.25}


def test_expected_cost_by_hand():
    r = outcome_rates(S, Y, Policy(0.25, 0.75))
    # attack side: 0.5 * (20 + 0.1 * 1000) = 60 ; genuine: 0.25*100 + 0.25*10 = 27.5
    # total: 0.1 * 60 + 0.9 * 27.5 = 30.75
    assert expected_cost(r, C) == pytest.approx(30.75)


def test_binary_policy_has_no_retry():
    r = outcome_rates(S, Y, Policy(0.5, 0.5))
    assert r["attack_retry"] == r["genuine_retry"] == 0
    assert r["attack_accept"] == 0.25 and r["genuine_reject"] == 0.5


def test_policy_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        Policy(0.8, 0.2)


def test_best_policy_matches_brute_force():
    rng = np.random.default_rng(0)
    s = np.r_[rng.beta(2, 5, 300), rng.beta(5, 2, 300)]
    y = np.r_[np.zeros(300), np.ones(300)]
    pol, cost = best_policy(s, y, C, grid=60)
    grid = np.unique(np.r_[0, np.quantile(s, np.linspace(0, 1, 60)), 1.0000001])
    brute = min(expected_cost(outcome_rates(s, y, Policy(a, b)), C)
                for a in grid for b in grid if a <= b)
    assert cost == pytest.approx(brute)
    assert cost == pytest.approx(expected_cost(outcome_rates(s, y, pol), C))


def test_three_way_never_costs_more_than_binary():
    rng = np.random.default_rng(1)
    s = np.r_[rng.beta(2, 4, 400), rng.beta(4, 2, 400)]
    y = np.r_[np.zeros(400), np.ones(400)]
    _, binary = best_policy(s, y, C, three_way=False)
    pol, three = best_policy(s, y, C, three_way=True)
    assert three <= binary
    assert pol.t_accept < pol.t_reject  # overlapping classes: a retry band pays off


def test_higher_prevalence_pushes_threshold_down():
    rng = np.random.default_rng(2)
    s = np.r_[rng.beta(2, 4, 400), rng.beta(4, 2, 400)]
    y = np.r_[np.zeros(400), np.ones(400)]
    low, _ = best_policy(s, y, CostAssumptions(attack_prevalence=0.001), three_way=False)
    high, _ = best_policy(s, y, CostAssumptions(attack_prevalence=0.2), three_way=False)
    assert high.t_reject <= low.t_reject  # more attacks -> stricter


def test_genuine_accept_cap_only_tightens():
    # genuine scores: 0.1 0.2 0.6 0.9; half of them lie at or below the median, 0.4
    capped = cap_genuine_accept(Policy(0.7, 0.8), S, Y, 0.5)
    assert (capped.t_accept, capped.t_reject) == (pytest.approx(0.4), 0.8)
    assert outcome_rates(S, Y, capped)["genuine_retry"] == 0.25
    assert cap_genuine_accept(Policy(0.15, 0.8), S, Y, 0.5) == Policy(0.15, 0.8)  # already stricter
    with pytest.raises(ValueError):
        cap_genuine_accept(Policy(0.15, 0.8), S, Y, 0.0)
