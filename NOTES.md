# Progress notes

One entry per work session: what got done, what is next. Newest on top.

## M1 Data (in progress)
- Done: split archive reader, stratified 2,000-subject subset from 20 of 45 train parts,
  subject-disjoint split (1398/302/300) + leakage check, manifest with sensor quality,
  face crop (1.5x square, centre fallback; bbox usable for 99.8%), transforms, Dataset,
  packed PNG crops (one file per split).
- Loader: per-file reads were ~24 img/s/worker (first open of each file ~16 ms on Windows);
  packed crops reach ~350 img/s with 8 workers (~4 min/epoch for the full train split).
- Running: extraction (`scripts/extract_subset.py`, resumable). When it finishes, re-run
  `scripts/pack_crops.py` to rebuild the packs from all images.
- Next: M3 training loop (baseline on the partial data first).

## M2 Metrics
- Done: APCER per species, APCER_max, BPCER, ACER, EER, BPCER@APCER, subject bootstrap CI.

## M0 Setup
- Done: repo skeleton, pyproject, CI (ruff + pytest on CPU), `scripts/check_env.py`.
- Environment: venv at `~/.venvs/kyc-liveness` (outside OneDrive), dataset to go in
  `~/datasets/celeba-spoof`.
- Next (M1 Data): register for and download CelebA-Spoof; build the manifest
  (image path, subject id, live/spoof, attack type, illumination, environment).
