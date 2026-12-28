# CPU serving image for the /liveness API.
#
# Weights are NOT baked in: they are derived from CelebA-Spoof (non-commercial,
# no redistribution), so the image stays shareable and the model is mounted:
#
#   docker build -t kyc-liveness .
#   docker run --rm -p 8000:8000 \
#     -v "$PWD/serving/models/debiased_20ep_mnv3s_fp32:/models:ro" kyc-liveness
#
# The mounted folder holds config.json, model.onnx and the YuNet detector
# (scripts/build_serving.py writes it). PyTorch is not installed.
#
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

# OpenCV headless still links against glib.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# No PyTorch: the model is served as ONNX through ONNX Runtime.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[serve]"

RUN useradd --create-home --uid 10001 app
USER app

# One model copy per worker process; keep threads modest so several workers fit.
ENV KYC_SERVING_CONFIG=/models/config.json \
    KYC_NUM_THREADS=2 \
    OMP_NUM_THREADS=2
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "kyc_liveness.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
