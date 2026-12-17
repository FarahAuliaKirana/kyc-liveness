"""Training-loop tests on CPU with random tensors (no data, no pretrained download)."""

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from kyc_liveness.models.backbone import build_model
from kyc_liveness.train.callbacks import (
    EarlyStopping,
    load_checkpoint,
    save_checkpoint,
    warmup_cosine,
)
from kyc_liveness.train.config import load_config
from kyc_liveness.train.loop import predict, train_one_epoch
from kyc_liveness.train.seed import seed_everything


def _batch(n=8, size=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, size, size, generator=g)
    y = torch.arange(n) % 2
    return TensorDataset(x, y, torch.arange(n))


@pytest.mark.parametrize("name", ["mobilenet_v3_small", "efficientnet_b0"])
def test_model_outputs_one_logit_per_image(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2,)


def test_overfit_one_batch():
    """A correct loop must drive the loss on one fixed batch close to zero.

    If this fails, something basic is broken (labels misaligned, no gradient
    flow, optimizer not stepping, wrong loss), and no amount of tuning on the
    real data would help.
    """
    seed_everything(0, deterministic=False)
    model = build_model("mobilenet_v3_small", pretrained=False)
    loader = DataLoader(_batch(), batch_size=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    first = train_one_epoch(model, loader, opt, scaler, None, torch.device("cpu"), False, 5.0)
    for _ in range(150):
        last = train_one_epoch(model, loader, opt, scaler, None, torch.device("cpu"), False, 5.0)
    assert last < 0.05 < first


def test_same_seed_same_training():
    def run():
        seed_everything(123, deterministic=True)
        model = build_model("mobilenet_v3_small", pretrained=False)
        loader = DataLoader(_batch(16), batch_size=8, shuffle=True,
                            generator=torch.Generator().manual_seed(123))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        return [train_one_epoch(model, loader, opt, scaler, None, torch.device("cpu"), False,
                                None) for _ in range(3)]

    assert run() == run()


def test_predict_returns_aligned_scores():
    model = build_model("mobilenet_v3_small", pretrained=False)
    loader = DataLoader(_batch(10), batch_size=4)
    idx, scores, loss = predict(model, loader, torch.device("cpu"), False)
    assert idx.tolist() == list(range(10))
    assert scores.shape == (10,) and ((scores >= 0) & (scores <= 1)).all()
    assert loss > 0


def test_warmup_cosine_shape():
    f = warmup_cosine(total_steps=100, warmup_steps=10)
    assert f(0) == pytest.approx(0.1)
    assert f(9) == pytest.approx(1.0)
    assert f(10) == pytest.approx(1.0)
    assert f(55) == pytest.approx(0.5)
    assert f(99) < 0.01
    with pytest.raises(ValueError):
        warmup_cosine(10, 10)


def test_early_stopping():
    s = EarlyStopping(patience=2, mode="min", min_delta=0.01)
    assert s.step(0.30) and not s.should_stop
    assert s.step(0.20)
    assert not s.step(0.195)  # within min_delta: not an improvement
    assert not s.should_stop
    assert not s.step(0.25)
    assert s.should_stop and s.best == 0.20


def test_checkpoint_roundtrip_restores_weights(tmp_path):
    model = build_model("mobilenet_v3_small", pretrained=False)
    save_checkpoint(tmp_path / "ck.pt", epoch=3, model=model.state_dict())
    other = build_model("mobilenet_v3_small", pretrained=False)
    state = load_checkpoint(tmp_path / "ck.pt")
    other.load_state_dict(state["model"])
    assert state["epoch"] == 3
    for a, b in zip(model.state_dict().values(), other.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert not (tmp_path / "ck.pt.tmp").exists()


def test_config_loads_and_rejects_typos(tmp_path, monkeypatch):
    monkeypatch.setenv("KYC_DATA_DIR", "D:/data")
    cfg = load_config("configs/baseline.yaml")
    assert cfg.data.manifest == "D:/data/manifest.csv"
    assert cfg.model.name == "mobilenet_v3_small"
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_name: x\ndata: {manifest: a, packs: b}\ntrain: {learning_rate: 1}\n")
    with pytest.raises(TypeError):
        load_config(bad)


def test_config_requires_data_dir(monkeypatch):
    monkeypatch.delenv("KYC_DATA_DIR", raising=False)
    with pytest.raises(ValueError, match="unset"):
        load_config("configs/baseline.yaml")


def test_val_metrics_join_by_index():
    from kyc_liveness.train.loop import val_metrics

    frame = pd.DataFrame({"is_spoof": [0, 0, 1, 1], "attack_name": ["live"] * 2 + ["photo"] * 2})
    # scores arrive in shuffled index order; metrics must join by index
    m = val_metrics(frame, idx=[3, 0, 2, 1], scores=[0.9, 0.1, 0.8, 0.2])
    assert m["val_eer"] == 0.0
