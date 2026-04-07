"""FastAPI serving endpoint for delivery-window predictions.

Called synchronously by orders-api at checkout to render the promised
delivery window; p99 budget is 40ms, so the model stays in-process.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from serving.predictor import Predictor

app = FastAPI(title="cargocloud-ml-recommendations", version="0.4.1")

_predictor: Predictor | None = None


class PredictionRequest(BaseModel):
    carrier_id: str
    origin_region: str
    dest_region: str
    service_level: str = "standard"
    distance_km: float = Field(gt=0)
    parcel_weight_kg: float = Field(gt=0, le=70)
    pickup_hour: int = Field(ge=0, le=23)
    pickup_dow: int = Field(ge=0, le=6)
    carrier_otr_30d: float = Field(ge=0, le=1)
    lane_volume_7d: float = Field(ge=0)


class PredictionResponse(BaseModel):
    transit_hours: float
    window_earliest_hours: float
    window_latest_hours: float
    model_version: str


@app.on_event("startup")
def load_model() -> None:
    global _predictor
    artifact = Path(os.environ.get("MODEL_ARTIFACT", "artifacts/delivery_window.joblib"))
    if artifact.exists():
        _predictor = Predictor(artifact)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "model_loaded": _predictor is not None}


@app.post("/v1/predict/delivery-window", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="model artifact not loaded")
    features = request.model_dump()
    point = _predictor.predict_transit_hours(features)
    earliest, latest = _predictor.predict_window(features)
    return PredictionResponse(
        transit_hours=point,
        window_earliest_hours=earliest,
        window_latest_hours=latest,
        model_version=app.version,
    )
