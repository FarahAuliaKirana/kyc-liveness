# kyc-liveness

![CI](https://github.com/OWNER/kyc-liveness/actions/workflows/ci.yml/badge.svg)

Passive face liveness (presentation attack detection) for eKYC selfie checks, built in plain
PyTorch and evaluated the way a KYC team would: ISO/IEC 30107-3 metrics with confidence
intervals, unseen-attack and held-out-condition protocols, low-end-phone robustness, INT8
deployment, and a cost-based accept / retry / reject decision.

> Work in progress. Results tables are added as milestones land.

## Planned layout

```
configs/                 YAML experiment configs
src/kyc_liveness/
  data/                  manifest, subject-disjoint splits, dataset, transforms
  models/                torchvision backbones
  train/                 hand-written training loop, early stopping, checkpoints, seeding
  eval/                  ISO 30107-3 metrics, bootstrap CI, calibration, robustness, Grad-CAM
  decision/              cost model, 3-way decision policy
  quant/                 PTQ / QAT, ONNX and LiteRT export
  serving/               FastAPI app, image quality gate
scripts/                 CLI entry points
tests/                   unit tests (no real data needed)
docs/model_card.md
```

## Setup (Windows, CUDA GPU)

The virtual environment and the dataset live **outside** the repo (and outside OneDrive).

```powershell
py -3.12 -m venv $HOME\.venvs\kyc-liveness
& $HOME\.venvs\kyc-liveness\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
python scripts/check_env.py
pytest
```

## Data

[CelebA-Spoof](https://github.com/Davidzhangyuanhan/CelebA-Spoof) is used under its
non-commercial research license. This repository contains **no images, no face crops and no
trained weights**; point `KYC_DATA_DIR` (see `.env.example`) at your own licensed copy.

## License

Code: MIT. The dataset and any model trained on it are subject to the dataset's own license.
