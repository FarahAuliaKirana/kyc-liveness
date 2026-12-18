"""FastAPI wrapper around :class:`LivenessService`.

    KYC_SERVING_CONFIG=serving/models/debiased_fp32/config.json \
        uvicorn kyc_liveness.serve.app:app --port 8000

Privacy: the uploaded image is decoded in memory, never written to disk and
never logged; responses and logs carry only the decision, score and reasons.
"""

from __future__ import annotations

import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from kyc_liveness.serve.service import LivenessService

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000  # decompression-bomb guard (PIL raises above 2x this)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class LivenessResponse(BaseModel):
    decision: str                 # accept | retry | reject
    score: float | None           # attack probability, None when not scored
    reasons: list[str]            # why "retry" (no_face, blurry, too_dark, uncertain, ...)
    model_version: str
    request_id: str
    latency_ms: float


def create_app(service: LivenessService | None = None, max_bytes: int = MAX_BYTES) -> FastAPI:
    state: dict[str, LivenessService] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["svc"] = service or LivenessService.from_config(os.environ["KYC_SERVING_CONFIG"])
        yield
        state.clear()

    app = FastAPI(title="kyc-liveness", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": state["svc"].config.model_version}

    @app.post("/liveness", response_model=LivenessResponse)
    def liveness(file: Annotated[UploadFile, File()]) -> LivenessResponse:
        # Sync endpoint on purpose: model inference is CPU-bound, so FastAPI runs it
        # in its threadpool instead of blocking the event loop.
        start = time.perf_counter()
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"image larger than {max_bytes // 2**20} MB")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
            raise HTTPException(415, "not a decodable image") from e
        svc = state["svc"]
        result = svc.assess(image)
        return LivenessResponse(
            decision=result.decision, score=result.score, reasons=result.reasons,
            model_version=svc.config.model_version, request_id=uuid.uuid4().hex,
            latency_ms=(time.perf_counter() - start) * 1e3,
        )

    return app


def __getattr__(name: str):
    # ``uvicorn kyc_liveness.serve.app:app`` builds the real app lazily, so
    # importing this module (tests, tooling) never needs a model on disk.
    if name == "app":
        return create_app()
    raise AttributeError(name)
