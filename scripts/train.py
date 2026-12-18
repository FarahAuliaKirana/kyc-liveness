"""Train a liveness model from a YAML config.

Usage:
    python scripts/train.py configs/baseline.yaml [--epochs N] [--limit-train N]
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from kyc_liveness.data.packed import PackedLivenessDataset
from kyc_liveness.data.protocols import hold_out_attacks
from kyc_liveness.data.transforms import eval_transform, train_transform
from kyc_liveness.models.backbone import build_model, count_parameters
from kyc_liveness.train.config import load_config, load_dotenv
from kyc_liveness.train.loop import fit
from kyc_liveness.train.seed import seed_everything, worker_init_fn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--epochs", type=int, help="override train.epochs (quick checks)")
    ap.add_argument("--limit-train", type=int, help="use only the first N train subjects")
    ap.add_argument("--hold-out", help="attack group to leave out of train/val (LOAO)")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    if args.epochs:
        cfg.train.epochs = args.epochs
    gen = seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(cfg.data.manifest, dtype={"subject": str}, keep_default_na=False)
    if args.hold_out:
        cfg.data.exclude_attack_groups = [args.hold_out]
        cfg.run_name = f"{cfg.run_name}_loao_{args.hold_out}"
    if cfg.data.exclude_attack_groups:
        manifest = hold_out_attacks(manifest, cfg.data.exclude_attack_groups)
        print(f"held out from train/val: {cfg.data.exclude_attack_groups}")
    if args.limit_train:
        keep = sorted(manifest[manifest.split == "train"].subject.unique())[: args.limit_train]
        manifest = manifest[(manifest.split != "train") | manifest.subject.isin(keep)]
    packs = Path(cfg.data.packs)
    size = cfg.data.image_size
    train_ds = PackedLivenessDataset(manifest, packs / "train", "train",
                                     train_transform(size, cfg.data.pipeline_aug,
                                                     cfg.data.lowlight_aug))
    val_ds = PackedLivenessDataset(manifest, packs / "val", "val", eval_transform(size))
    print(f"train {len(train_ds):,} images (missing {train_ds.missing:,}), "
          f"val {len(val_ds):,} (missing {val_ds.missing:,})")

    loader_kw = dict(
        num_workers=cfg.data.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=cfg.data.num_workers > 0, worker_init_fn=worker_init_fn,
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                              drop_last=True, generator=gen, **loader_kw)
    # Val only decodes and resizes (no JPEG augmentation), so half the workers keep up.
    # Both loaders are persistent; on Windows every worker maps the CUDA DLLs (~1.5 GB of
    # commit memory), and 16 of them exhausted the page file during LOAO.
    val_kw = {**loader_kw, "num_workers": max(1, cfg.data.num_workers // 2)}
    val_kw["persistent_workers"] = val_kw["num_workers"] > 0 and cfg.data.num_workers > 0
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size * 2, shuffle=False,
                            **val_kw)

    model = build_model(cfg.model.name, cfg.model.pretrained)
    print(f"{cfg.model.name}: {count_parameters(model) / 1e6:.2f} M parameters on {device}")
    run_dir = Path(cfg.output_dir) / cfg.run_name
    result = fit(cfg, model, train_loader, val_loader, val_ds.frame, run_dir, device)
    print(f"best epoch {result.best_epoch}: val EER {result.best_val_eer:.4f} -> {run_dir}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        traceback.print_exc()
        code = 1
    # Hard exit: after a crash (seen: CUDA OOM) persistent DataLoader workers can keep
    # the interpreter alive forever, which silently stalls batch scripts like run_loao.ps1.
    # os._exit alone leaves those workers orphaned on Windows (seen: 5 workers, ~8 GB of
    # commit memory, alive 20 min later), so terminate them first.
    for child in multiprocessing.active_children():
        child.terminate()
    for child in multiprocessing.active_children():
        child.join(timeout=10)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
