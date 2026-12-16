"""HTTP API for the calibrated KKBox churn model."""
from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.model_serving import ChurnModelService

_predictor = ChurnModelService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    _predictor.close()


app = FastAPI(
    title="KKBox Churn Prediction API",
    description="Batch and single-subscriber inference using the saved Spark MLlib model and its validation-selected calibration mapping.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subscriber_id: str | None = Field(default=None, max_length=128)
    features: dict[str, Any]


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[PredictionRequest] = Field(min_length=1, max_length=1000)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("SERVING_API_KEY", "")
    if not expected:
        raise HTTPException(status_code=503, detail="Prediction is disabled until SERVING_API_KEY is configured.")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _predictor.model is not None}


@app.get("/ready", dependencies=[Depends(require_api_key)])
def ready():
    try:
        metadata = _predictor.load()
        return {"status": "ready", "model": metadata["model"]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/metadata", dependencies=[Depends(require_api_key)])
def metadata():
    try:
        return _predictor.load()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(request: PredictionRequest):
    try:
        return _predictor.predict([request.model_dump()])[0]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model inference is unavailable.") from exc


@app.post("/predict/batch", dependencies=[Depends(require_api_key)])
def predict_batch(request: BatchPredictionRequest):
    try:
        return {"predictions": _predictor.predict([record.model_dump() for record in request.records])}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model inference is unavailable.") from exc
