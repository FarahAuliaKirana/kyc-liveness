# Progress notes

One entry per work session: what got done, what is next. Newest on top.

## M0 Setup
- Done: repo skeleton, pyproject, CI (ruff + pytest on CPU), `scripts/check_env.py`.
- Environment: venv at `~/.venvs/kyc-liveness` (outside OneDrive), dataset to go in
  `~/datasets/celeba-spoof`.
- Next (M1 Data): register for and download CelebA-Spoof; build the manifest
  (image path, subject id, live/spoof, attack type, illumination, environment).
