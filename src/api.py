from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

ARTIFACT_PATH = Path(os.getenv("MODEL_ARTIFACT_PATH", "artifacts/model.joblib"))

REQUEST_COUNT = Counter(
    "churn_predict_requests_total",
    "Total number of churn prediction requests",
    ["status"],
)
PREDICTION_LATENCY = Histogram(
    "churn_predict_latency_seconds",
    "Latency of churn prediction requests in seconds",
)
MODEL_RELOAD_COUNT = Counter(
    "churn_model_reloads_total",
    "Total number of model hot-reload events",
)

app = FastAPI(title="Churn MLOps Platform API", version="1.0.0")

_model: Any = None
_model_version: str = "unloaded"


class ChurnFeatures(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float | None = None
    Contract: str = "Month-to-month"
    InternetService: str = "Fiber optic"
    PaymentMethod: str = "Electronic check"
    PaperlessBilling: str = "Yes"


def load_model_from_artifact() -> tuple[Any, str]:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found at {ARTIFACT_PATH}")
    model = joblib.load(ARTIFACT_PATH)
    mtime = str(int(ARTIFACT_PATH.stat().st_mtime))
    return model, mtime


@app.on_event("startup")
def startup_event() -> None:
    global _model, _model_version
    if ARTIFACT_PATH.exists():
        _model, _model_version = load_model_from_artifact()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_version": _model_version,
    }


@app.post("/reload")
def reload_model() -> dict[str, str]:
    global _model, _model_version
    try:
        _model, _model_version = load_model_from_artifact()
        MODEL_RELOAD_COUNT.inc()
        return {"status": "reloaded", "model_version": _model_version}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict")
def predict(payload: ChurnFeatures) -> dict[str, Any]:
    if _model is None:
        REQUEST_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    start = time.perf_counter()
    try:
        df = pd.DataFrame([payload.model_dump()])
        prob = float(_model.predict_proba(df)[0, 1])
        pred = int(prob >= 0.5)
        PREDICTION_LATENCY.observe(time.perf_counter() - start)
        REQUEST_COUNT.labels(status="success").inc()
        return {
            "churn_prediction": pred,
            "churn_probability": round(prob, 4),
            "model_version": _model_version,
        }
    except Exception as exc:
        REQUEST_COUNT.labels(status="error").inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)