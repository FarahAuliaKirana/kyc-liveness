# Cost-based decision (debiased MobileNetV3-Small)

Policies are chosen on validation scores and applied to the test split. Costs are
expected IDR per 1,000 onboarding attempts, computed from error *rates* weighted by an
assumed attack prevalence (the test set is 66% attacks; production is not).

## Assumptions (illustrative, not GoTo figures)

| Item | Value |
|---|---|
| Attack prevalence | 1% of attempts |
| Accepted attack (fraud loss) | Rp 5,000,000 |
| Rejected genuine user (churn + support) | Rp 150,000 |
| Genuine user asked to retry (drop-off) | Rp 10,000 |
| Attack sent to the stronger check (its cost) | Rp 25,000 |
| Share of retried attacks the stronger check stops | 90% |

## Result on test

| Policy | Attacks accepted | Attacks to retry | Genuine rejected | Genuine to retry | Cost / 1,000 attempts |
|---|---|---|---|---|---|
| Binary, APCER <= 1% on val | 0.38% | - | 1.35% | - | Rp 2.19 M |
| Binary, cost-optimal | 1.56% | - | 0.48% | - | Rp 1.50 M |
| **Accept / retry / reject, cost-optimal** | **0.32%** | 4.1% | **0.08%** | 1.5% | **Rp 0.64 M** |

The three-way policy is ~70% cheaper than the "standard" APCER-1% threshold: instead of
forcing a yes/no on uncertain selfies, 1.5% of genuine users are asked to retry and 4% of
attacks are routed to a stronger check, while hard rejections of genuine users drop from
1.35% to 0.08%.

## Blind spot: attack prevalence is unknown

Policy chosen for an *assumed* prevalence, paid at the *true* prevalence (regret = extra
cost per 1,000 attempts versus the best policy for the true value):

| Assumed \ True | 0.1% | 1% | 5% |
|---|---|---|---|
| 0.1% | Rp 0.02 M | Rp 0.42 M | **Rp 3.40 M** |
| 1% | Rp 0.11 M | ~0 | Rp 0.67 M |
| 5% | Rp 0.78 M | Rp 0.45 M | Rp 0.15 M |

Underestimating the attack rate is far more expensive than overestimating it (a fraud
wave against a policy tuned for calm traffic). Operational consequence: monitor the
share of retry/reject outcomes as a proxy for attack pressure and re-tune thresholds when
it moves, rather than fixing them once. (Tiny negative regrets come from the finite
threshold grid.)
