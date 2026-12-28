"""Cost-based operating point: accept / retry / reject.

A liveness score is only useful once it becomes a decision, and the right
decision depends on money, not on ACER. Two kinds of mistakes:

* an attack accepted  -> fraud loss (account opened in someone else's name)
* a genuine user rejected -> friction: support cost and users who give up

A middle "retry" band sends uncertain cases to a stronger check (active
liveness challenge, or manual review) instead of forcing a yes/no.

Rates, not counts: test sets are ~66% attacks, production traffic is mostly
genuine. Expected cost is computed per attempt from *rates* (APCER, BPCER,
retry shares) weighted by an assumed attack prevalence, so the dataset's
class balance never leaks into the business number.

All money values are ASSUMPTIONS for illustration, stated in one place
(:class:`CostAssumptions`) and in the README. Change them, rerun, done.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CostAssumptions:
    """Per-attempt costs in IDR. Illustrative, not any company's figures."""

    attack_prevalence: float = 0.01   # share of onboarding attempts that are attacks
    fraud_loss: float = 5_000_000     # accepted attack: average loss per fraudulent account
    false_reject: float = 150_000     # rejected genuine user: lost lifetime value x churn + support
    retry_genuine: float = 10_000     # genuine user asked to retry: drop-off share x value
    retry_attack_review: float = 25_000  # attack routed to the stronger check: its running cost
    retry_catch_rate: float = 0.90    # share of retried attacks the stronger check stops

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Policy:
    """Accept if score < t_accept; reject if score >= t_reject; otherwise retry."""

    t_accept: float
    t_reject: float

    def __post_init__(self):
        if self.t_accept > self.t_reject:
            raise ValueError("t_accept must be <= t_reject")

    @property
    def is_binary(self) -> bool:
        return self.t_accept == self.t_reject


def cap_genuine_accept(policy: Policy, scores: ArrayLike, is_attack: ArrayLike,
                       rate: float) -> Policy:
    """Tighten t_accept so that at most ``rate`` of genuine (val) scores are auto-accepted.

    The cost optimum rests on a handful of accepted val attacks, so its accept
    threshold can end up loose. A cap fixes the share of genuine users sent to
    retry instead, which thousands of genuine scores estimate well. It only
    ever tightens; the reject threshold is untouched.
    """
    if not 0 < rate <= 1:
        raise ValueError("rate must be in (0, 1]")
    s = np.asarray(scores, float)
    genuine = s[~np.asarray(is_attack).astype(bool)]
    return Policy(min(policy.t_accept, float(np.quantile(genuine, rate))), policy.t_reject)


def outcome_rates(scores: ArrayLike, is_attack: ArrayLike, policy: Policy) -> dict[str, float]:
    s = np.asarray(scores, float)
    y = np.asarray(is_attack).astype(bool)
    accept = s < policy.t_accept
    reject = s >= policy.t_reject
    retry = ~accept & ~reject
    return {
        "attack_accept": float(accept[y].mean()),   # APCER of the final decision
        "attack_retry": float(retry[y].mean()),
        "genuine_reject": float(reject[~y].mean()),  # BPCER
        "genuine_retry": float(retry[~y].mean()),
    }


def expected_cost(rates: dict[str, float], c: CostAssumptions) -> float:
    """Expected IDR cost per onboarding attempt."""
    p = c.attack_prevalence
    attack_cost = (rates["attack_accept"] * c.fraud_loss
                   + rates["attack_retry"] * (c.retry_attack_review
                                              + (1 - c.retry_catch_rate) * c.fraud_loss))
    genuine_cost = (rates["genuine_reject"] * c.false_reject
                    + rates["genuine_retry"] * c.retry_genuine)
    return p * attack_cost + (1 - p) * genuine_cost


def _candidates(scores: np.ndarray, n: int) -> np.ndarray:
    # Quantiles of the observed scores plus both ends: thresholds between two
    # adjacent scores give identical decisions, so this loses nothing but speed.
    q = np.quantile(scores, np.linspace(0, 1, n))
    return np.unique(np.r_[0.0, q, np.nextafter(1.0, 2.0)])


def best_policy(
    scores: ArrayLike, is_attack: ArrayLike, c: CostAssumptions,
    three_way: bool = True, grid: int = 300,
) -> tuple[Policy, float]:
    """Search thresholds on (validation) scores for the lowest expected cost.

    Vectorised over the grid: for every threshold t, cumulative counts give
    the share of attacks and of genuine scores below t, so every (t_accept,
    t_reject) pair is evaluated with array arithmetic instead of a double loop.
    """
    s = np.asarray(scores, float)
    y = np.asarray(is_attack).astype(bool)
    t = _candidates(s, grid)
    att, gen = np.sort(s[y]), np.sort(s[~y])
    below_att = np.searchsorted(att, t, side="left") / len(att)  # P(score < t | attack)
    below_gen = np.searchsorted(gen, t, side="left") / len(gen)

    # rows: t_accept index i, cols: t_reject index j, valid where i <= j
    a_acc, a_rej = below_att[:, None], 1 - below_att[None, :]
    g_acc, g_rej = below_gen[:, None], 1 - below_gen[None, :]
    rates = {
        "attack_accept": a_acc, "attack_retry": 1 - a_acc - a_rej,
        "genuine_reject": g_rej, "genuine_retry": 1 - g_acc - g_rej,
    }
    cost = expected_cost(rates, c)
    i_idx, j_idx = np.indices(cost.shape)
    cost = np.where(i_idx <= j_idx if three_way else i_idx == j_idx, cost, np.inf)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return Policy(float(t[i]), float(t[j])), float(cost[i, j])
