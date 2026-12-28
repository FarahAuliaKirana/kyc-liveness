# Cost-based decision (debiased MobileNetV3-Small, 20 epochs)

Policies are chosen on validation scores and applied to the test split. Costs are
expected IDR per 1,000 onboarding attempts, computed from error *rates* weighted by an
assumed attack prevalence (the test set is 66% attacks; production is not).

## Assumptions (illustrative, not any company's figures)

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
| Binary, APCER <= 1% on val | 0.26% | - | 1.02% | - | Rp 1.64 M |
| Binary, cost-optimal | 0.73% | - | 0.45% | - | Rp 1.04 M |
| Accept / retry / reject, cost-optimal | 0.18% | 2.2% | 0.13% | 1.1% | Rp 0.51 M |
| **Accept / retry / reject, served** | **0.03%** | 3.4% | **0.08%** | 2.3% | **Rp 0.54 M** |

The served policy is ~67% cheaper than the "standard" APCER-1% threshold: instead of
forcing a yes/no on uncertain selfies, 2.3% of genuine users are asked to retry and 3.4% of
attacks are routed to a stronger check, while hard rejections of genuine users drop from
1.02% to 0.08%.

## Why the served accept threshold is stricter than the cheapest one

The first three rows choose thresholds on packed validation crops. The service chooses them on
validation scores taken through the real path (detector, alignment, quality gate). There, the
cost-optimal accept threshold is 0.0108, and it let more attacks through than the previous
model's package did, even though the new model has the lower EER. Attacks accepted on test,
model only (first 150 test subjects per degradation):

| Condition | Previous package | New model, cost-optimal | New model, served |
|---|---|---|---|
| Full test | 0.12% | 0.22% | **0.03%** |
| JPEG q70 | 0.28% | 0.66% | **0.15%** |
| JPEG q50 | 0.50% | 0.86% | **0.18%** |
| Cheap phone | 0.76% | 0.94% | **0.30%** |
| Low light | 1.09% | 1.82% | **0.58%** |

The increase is measurable (paired subject bootstrap, 95% CI above zero) for JPEG q70, JPEG q50
and low light. The optimum depends on 3 accepted attacks among 1,355 in validation, none of them
artificially degraded, so it is a fragile place to put a threshold. `build_serving.py --genuine-accept
0.9763` caps the share of genuine validation selfies accepted without a retry at the previous
package's level, which gives 0.00033. On the full test split genuine users asked to retry still
fall from 3.1% to 2.3%.

The price: in low light more attacks go to the stronger check (15% to 22%), and at the assumed
costs the served policy is Rp 0.03 M per 1,000 attempts dearer than the cheapest one.
**Caveat:** the cap is computed on validation only, but the rule was added after the problem
showed up on test, so this table is weaker evidence than a pre-planned comparison.

## Blind spot: attack prevalence is unknown

Cost-optimal three-way policy chosen for an *assumed* prevalence, paid at the *true* prevalence (regret = extra
cost per 1,000 attempts versus the best policy for the true value):

| Assumed \ True | 0.1% | 1% | 5% |
|---|---|---|---|
| 0.1% | Rp 0.02 M | Rp 0.26 M | **Rp 2.44 M** |
| 1% | Rp 0.19 M | Rp 0.01 M | Rp 0.32 M |
| 5% | Rp 0.58 M | Rp 0.26 M | Rp 0.01 M |

Underestimating the attack rate is far more expensive than overestimating it (a fraud
wave against a policy tuned for calm traffic). Operational consequence: monitor the
share of retry/reject outcomes as a proxy for attack pressure and re-tune thresholds when
it moves, rather than fixing them once.
