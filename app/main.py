"""FastAPI service for the Egyptian Arabic sentiment model.

Run locally (MODEL_ID = a Hugging Face model id or a local model folder):

    MODEL_ID=MidoRamzy06/camelbert-astd-sentiment uvicorn app.main:app --port 7860

Endpoints: GET / (demo page), GET /health, POST /predict, POST /predict/batch, GET /docs.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from src.text import clean_text

DEFAULT_MODEL_ID = "MidoRamzy06/camelbert-astd-sentiment"
MAX_CHARS = 1000  # tweets are <= 280; leaves room for short paragraphs
MAX_BATCH = 32
# Below this top-class probability the answer is flagged as unreliable. On the test set the
# models' accuracy drops sharply under 0.5 (see reports/), so callers may want to treat it as "unsure".
LOW_CONFIDENCE = float(os.environ.get("LOW_CONFIDENCE_THRESHOLD", "0.5"))
STATIC = Path(__file__).parent / "static"

log = logging.getLogger("astd.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpx2", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

Text = Annotated[str, Field(min_length=1, max_length=MAX_CHARS)]


class PredictRequest(BaseModel):
    text: Text = Field(examples=["الأكل كان حلو بس الأسعار غالية أوي"])


class BatchRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    label: str = Field(description="ASTD label: POS, NEG, NEUTRAL (= mixed opinion) or OBJ (= no opinion)")
    label_name: str = Field(description="positive, negative, mixed or objective")
    confidence: float = Field(description="probability of the predicted label")
    low_confidence: bool = Field(description=f"true when confidence < {LOW_CONFIDENCE}")
    probabilities: dict[str, float]
    cleaned_text: str = Field(description="the text after the same cleaning used in training")


class PredictResponse(Prediction):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    latency_ms: float


class BatchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    predictions: list[Prediction]
    model_id: str
    latency_ms: float


def create_app(predictor=None) -> FastAPI:
    """Build the app. Pass a predictor to skip model loading (tests); otherwise the real model
    is loaded once at startup from MODEL_ID."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.predictor is None:
            from app.predictor import BACKENDS  # imported here so tests need no model libraries

            model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
            backend = os.environ.get("BACKEND", "onnx")  # "onnx" (INT8, production) or "torch" (fp32)
            t0 = time.perf_counter()
            app.state.predictor = BACKENDS[backend](model_id, num_threads=int(os.environ.get("NUM_THREADS", "2")))
            log.info("loaded %s (%s) in %.1fs", model_id, backend, time.perf_counter() - t0)
        yield

    app = FastAPI(
        title="Egyptian Arabic Sentiment API",
        version="1.0.0",
        description="Classifies Egyptian Arabic tweets as positive, negative, mixed or objective. "
                    "CAMeLBERT fine-tuned on ASTD. Source: https://github.com/MidoRamzy06/egyptian-arabic-sentiment",
        lifespan=lifespan,
    )
    app.state.predictor = predictor

    def _run(request: Request, texts: list[str]) -> tuple[list[dict], float]:
        for i, t in enumerate(texts):
            if not clean_text(t):
                raise HTTPException(422, f"text {i} is empty after removing links, mentions and symbols")
        t0 = time.perf_counter()
        preds = request.app.state.predictor.predict(texts)
        ms = (time.perf_counter() - t0) * 1000
        log.info("predicted %d text(s) in %.0f ms", len(texts), ms)  # no tweet text in logs
        for p in preds:
            p["low_confidence"] = p["confidence"] < LOW_CONFIDENCE
        return preds, round(ms, 1)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", **request.app.state.predictor.info()}

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        preds, ms = _run(request, [body.text])
        return {**preds[0], "model_id": request.app.state.predictor.model_id, "latency_ms": ms}

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request):
        preds, ms = _run(request, body.texts)
        return {"predictions": preds, "model_id": request.app.state.predictor.model_id, "latency_ms": ms}

    return app


app = create_app()
