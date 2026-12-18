"""Hand-written training loop: no Lightning, no Trainer.

One epoch of training is:
    for each batch: forward under autocast -> loss -> scaled backward ->
    unscale -> clip gradients -> optimizer step -> scaler update -> LR step
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from kyc_liveness.eval.metrics import bpcer_at_apcer, eer
from kyc_liveness.train.callbacks import EarlyStopping, save_checkpoint, warmup_cosine
from kyc_liveness.train.config import Config
from kyc_liveness.train.losses import live_compact_loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    amp: bool,
    grad_clip: float | None,
    aux_weight: float = 0.0,
    aux_margin: float = 1.0,
) -> float:
    """Mean training loss. ``aux_weight`` > 0 adds the live-compactness loss."""
    model.train()  # BatchNorm uses batch statistics, dropout is active
    loss_fn = nn.BCEWithLogitsLoss()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()
        optimizer.zero_grad(set_to_none=True)  # frees grad memory instead of writing zeros
        # fp16 autocast: matmuls/convs run in half precision (faster, half the memory);
        # reductions such as the loss stay in fp32.
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            if aux_weight > 0:
                logits, emb = model.forward_with_embedding(x)
                loss = loss_fn(logits, y) + aux_weight * live_compact_loss(emb, y, aux_margin)
            else:
                logits = model(x)
                loss = loss_fn(logits, y)
        # fp16 gradients can underflow to 0; GradScaler multiplies the loss first,
        # then divides the gradients back before the step (and skips the step if
        # any gradient became inf/nan).
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()  # per batch: the schedule is defined in steps
        total += loss.item() * len(x)
        n += len(x)
    return total / n


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (row indices, attack scores in [0, 1], mean BCE loss)."""
    model.eval()  # BatchNorm uses running statistics, dropout off
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    idx, scores, total = [], [], 0.0
    for x, y, i in loader:
        x, y = x.to(device, non_blocking=True), y.to(device).float()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        logits = logits.float()
        total += loss_fn(logits, y).item()
        scores.append(torch.sigmoid(logits).cpu().numpy())
        idx.append(i.numpy())
    idx_arr, score_arr = np.concatenate(idx), np.concatenate(scores)
    return idx_arr, score_arr, total / len(idx_arr)


def val_metrics(frame: pd.DataFrame, idx: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    rows = frame.iloc[idx]
    value, _ = eer(scores, rows.is_spoof)
    bpcer1, _ = bpcer_at_apcer(scores, rows.is_spoof, rows.attack_name, target=0.01)
    return {"val_eer": value, "val_bpcer_at_apcer1": bpcer1}


@dataclass
class FitResult:
    best_epoch: int
    best_val_eer: float
    epochs_run: int


def fit(
    cfg: Config,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_frame: pd.DataFrame,
    run_dir: Path,
    device: torch.device,
) -> FitResult:
    """Train with early stopping on val EER; keep ``best.pt`` and ``last.pt``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    t = cfg.train
    model.to(device)

    # No weight decay on biases and norm parameters: decaying them only hurts.
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": t.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=t.lr,
    )
    steps = t.epochs * len(train_loader)
    # cap warm-up at half the run so short runs (e.g. a 1-epoch smoke test) still decay
    warmup = min(t.warmup_epochs * len(train_loader), steps // 2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(steps, warmup))
    amp = t.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    stopper = EarlyStopping(patience=t.patience, mode="min", min_delta=1e-4)

    log_path = run_dir / "metrics.csv"
    best_epoch = -1
    epoch = 0
    for epoch in range(1, t.epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, scheduler, device, amp, t.grad_clip,
            t.live_compact_weight, t.live_compact_margin,
        )
        idx, scores, val_loss = predict(model, val_loader, device, amp)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "val_loss": val_loss,
            **val_metrics(val_frame, idx, scores),
            "seconds": time.perf_counter() - start,
        }
        _append_csv(log_path, row)
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in row.items()), flush=True)

        state = dict(
            epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
            stopper=vars(stopper).copy(), config=cfg.to_dict(),
        )
        save_checkpoint(run_dir / "last.pt", **state)
        if stopper.step(row["val_eer"]):
            best_epoch = epoch
            save_checkpoint(run_dir / "best.pt", **state)
            pd.DataFrame({"row": idx, "score": scores}).to_csv(
                run_dir / "val_scores.csv", index=False
            )
        if stopper.should_stop:
            print(f"early stop: no val EER improvement for {t.patience} epochs")
            break
    return FitResult(best_epoch, float(stopper.best), epoch)


def _append_csv(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
