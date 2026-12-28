"""End-to-end check of a serving package on TEST images, through the HTTP API.

Original image bytes -> POST /liveness (in-process TestClient) -> decision.
Counts decisions and retry reasons per class, plus request latency. Nothing is
written to disk except the summary JSON next to the serving config.

    python scripts/e2e_serving.py serving/models/debiased_20ep_mnv3s_fp32 --per-class 100
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from kyc_liveness.serve.app import create_app
from kyc_liveness.serve.service import LivenessService
from kyc_liveness.train.config import load_dotenv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package", type=Path)
    ap.add_argument("--manifest", default="${KYC_DATA_DIR}/manifest.csv")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    load_dotenv()
    import os

    manifest = Path(os.path.expandvars(args.manifest))
    man = pd.read_csv(manifest, dtype={"subject": str}, keep_default_na=False)
    root = manifest.parent
    test = man[man.split == "test"]
    sample = pd.concat([g.sample(args.per_class, random_state=args.seed)
                        for _, g in test.groupby("is_spoof")])

    svc = LivenessService.from_config(args.package / "config.json")
    outcomes = {0: Counter(), 1: Counter()}
    latency = []
    with TestClient(create_app(svc)) as client:
        for r in sample.itertuples():
            body = client.post("/liveness",
                               files={"file": ("x", (root / r.path).read_bytes())}).json()
            key = body["decision"] + (":" + ",".join(body["reasons"]) if body["reasons"] else "")
            outcomes[r.is_spoof][key] += 1
            latency.append(body["latency_ms"])

    summary = {
        "model_version": svc.config.model_version, "detector": svc.config.detector,
        "per_class": args.per_class, "seed": args.seed,
        "live": dict(outcomes[0]), "spoof": dict(outcomes[1]),
        "live_accepted": outcomes[0]["accept"] / args.per_class,
        "live_rejected": outcomes[0]["reject"] / args.per_class,
        "spoof_rejected": outcomes[1]["reject"] / args.per_class,
        "spoof_accepted": outcomes[1]["accept"] / args.per_class,
        "latency_ms_median": float(np.median(latency)),
        "latency_ms_p90": float(np.percentile(latency, 90)),
    }
    (args.package / "e2e_test.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
