"""Typed experiment config loaded from YAML.

Dataclasses instead of a raw dict: a typo in a key fails at load time
("unexpected keyword 'learning_rate'") instead of silently using a default
halfway through a 2-hour run.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    manifest: str
    packs: str
    image_size: int = 224
    num_workers: int = 8
    pipeline_aug: bool = False  # class-blind JPEG/resolution randomisation (see transforms)
    lowlight_aug: bool = False  # class-blind gamma darkening + noise (see transforms)
    # Leave-one-attack-out: these attack groups are removed from train AND val, so
    # neither training, early stopping nor threshold choice ever sees them.
    exclude_attack_groups: list[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    name: str = "mobilenet_v3_small"
    pretrained: bool = True


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    amp: bool = True
    grad_clip: float | None = 5.0
    patience: int = 4
    # Auxiliary loss for unseen attacks (train/losses.py): weight 0 = off.
    live_compact_weight: float = 0.0
    live_compact_margin: float = 1.0


@dataclass
class Config:
    run_name: str
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    seed: int = 0
    deterministic: bool = True
    output_dir: str = "runs"

    def to_dict(self) -> dict:
        return asdict(self)


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def _expand(value):
    if isinstance(value, str):
        out = os.path.expandvars(value)
        if "${" in out:
            raise ValueError(f"unset environment variable in {value!r} (see .env.example)")
        return out
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def load_config(path: str | Path) -> Config:
    raw = _expand(yaml.safe_load(Path(path).read_text()))
    return Config(
        run_name=raw["run_name"],
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
        **{k: raw[k] for k in ("seed", "deterministic", "output_dir") if k in raw},
    )
