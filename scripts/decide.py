"""Pick operating points on val by expected cost, report them on test.

Compares these policies (all chosen on val, applied to test):
  1. iso_apcer1     binary, threshold with APCER <= 1% (the usual "standard" choice)
  2. cost_binary    binary, lowest expected cost
  3. cost_3way      accept / retry / reject, lowest expected cost
  4. served         the thresholds of a serving package (--served), if given: chosen on
                    val scores taken through the real serving path

Then a sensitivity check: attack prevalence is not known in advance. For each
assumed prevalence we choose the policy, then measure its cost when the *true*
prevalence is different (regret = cost minus the best achievable at the true value).

Usage:
    python scripts/decide.py runs/debiased_20ep_mnv3s \
        --served serving/models/debiased_20ep_mnv3s_fp32/config.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from kyc_liveness.decision.cost_model import (
    CostAssumptions,
    Policy,
    best_policy,
    expected_cost,
    outcome_rates,
)
from kyc_liveness.eval.report import operating_thresholds

PREVALENCES = [0.001, 0.01, 0.05]


def row(name: str, pol: Policy, test: pd.DataFrame, c: CostAssumptions) -> dict:
    r = outcome_rates(test.score, test.is_spoof, pol)
    return {"policy": name, "t_accept": pol.t_accept, "t_reject": pol.t_reject, **r,
            "cost_per_1000_idr": 1000 * expected_cost(r, c)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--served", type=Path, help="config.json of a serving package")
    args = ap.parse_args()

    read = dict(dtype={"subject": str}, keep_default_na=False)
    val = pd.read_csv(args.run_dir / "scores_val.csv", **read)
    test = pd.read_csv(args.run_dir / "scores_test.csv", **read)
    c = CostAssumptions()

    t_iso = operating_thresholds(val)["apcer0.01"]
    policies = {
        "iso_apcer1": Policy(t_iso, t_iso),
        "cost_binary": best_policy(val.score, val.is_spoof, c, three_way=False)[0],
        "cost_3way": best_policy(val.score, val.is_spoof, c, three_way=True)[0],
    }
    if args.served:
        cfg = json.loads(args.served.read_text())
        policies["served"] = Policy(cfg["t_accept"], cfg["t_reject"])
    main_table = pd.DataFrame([row(n, p, test, c) for n, p in policies.items()])

    sens = []
    for assumed in PREVALENCES:
        pol, _ = best_policy(val.score, val.is_spoof, replace(c, attack_prevalence=assumed))
        for true in PREVALENCES:
            ct = replace(c, attack_prevalence=true)
            got = expected_cost(outcome_rates(test.score, test.is_spoof, pol), ct)
            oracle_pol, _ = best_policy(test.score, test.is_spoof, ct)
            best = expected_cost(outcome_rates(test.score, test.is_spoof, oracle_pol), ct)
            # "best" searches the same quantile grid on test, so a tiny negative
            # regret can appear from grid resolution; it is not a real gain.
            sens.append({"assumed_prevalence": assumed, "true_prevalence": true,
                         "t_accept": pol.t_accept, "t_reject": pol.t_reject,
                         "cost_per_1000_idr": 1000 * got,
                         "regret_per_1000_idr": 1000 * (got - best)})
    sens_table = pd.DataFrame(sens)

    out = {"assumptions": c.to_dict(), "policies": main_table.to_dict(orient="records"),
           "sensitivity": sens_table.to_dict(orient="records")}
    (args.run_dir / "decision.json").write_text(json.dumps(out, indent=2))
    pd.set_option("display.width", 160)
    print("assumptions:", c.to_dict())
    print(main_table.round(4).to_string(index=False))
    print("\nprevalence sensitivity (policy chosen for 'assumed', paid at 'true')")
    print(sens_table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
