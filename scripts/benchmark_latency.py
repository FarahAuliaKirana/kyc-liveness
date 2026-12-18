"""CPU latency of the exported models: batch 1, the way a server handles one selfie.

Run when the machine is otherwise idle (a training job in the background
inflates and destabilises every number). Reports median and p90 over many
runs after a warm-up, for 1 and 4 threads.

    python scripts/benchmark_latency.py runs/debiased_mnv3s
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch


def _time(fn, n: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        t.append((time.perf_counter() - start) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 90))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    args = ap.parse_args()

    x = torch.randn(1, 3, 224, 224)
    rows = []
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for path in sorted(args.run_dir.glob("model_*.ts")):
            m = torch.jit.load(str(path)).eval()
            with torch.inference_mode():
                med, p90 = _time(lambda m=m: m(x), args.n, args.warmup)
            rows.append({"model": path.stem, "runtime": "torch", "threads": threads,
                         "median_ms": med, "p90_ms": p90})
        onnx = args.run_dir / "model_fp32.onnx"
        if onnx.exists():
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
            feed = {"image": x.numpy()}
            med, p90 = _time(lambda s=sess, f=feed: s.run(None, f), args.n, args.warmup)
            rows.append({"model": onnx.stem, "runtime": "onnxruntime", "threads": threads,
                         "median_ms": med, "p90_ms": p90})
    for r in rows:
        print(f"{r['model']:18s} {r['runtime']:12s} threads={r['threads']}  "
              f"median {r['median_ms']:.2f} ms  p90 {r['p90_ms']:.2f} ms")
    out = {"cpu": platform.processor(), "torch": torch.__version__, "rows": rows}
    (args.run_dir / "latency.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
