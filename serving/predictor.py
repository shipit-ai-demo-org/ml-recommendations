"""Online predictor wrapping the trained delivery-window model."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

MIN_WINDOW_HOURS = 4.0
MAX_WINDOW_HOURS = 24.0 * 10


class Predictor:
    """Loads the champion model artifact and serves point + window predictions."""

    def __init__(self, artifact_path: Path):
        self._pipeline = joblib.load(artifact_path)
        self._artifact_path = artifact_path
        logger.info("loaded delivery-window model from %s", artifact_path)

    def predict_transit_hours(self, features: dict) -> float:
        frame = pd.DataFrame([features])
        prediction = float(self._pipeline.predict(frame)[0])
        return min(max(prediction, MIN_WINDOW_HOURS), MAX_WINDOW_HOURS)

    def predict_window(self, features: dict, buffer_hours: float = 3.0) -> tuple[float, float]:
        """Return (earliest, latest) transit hours for the customer promise."""
        point = self.predict_transit_hours(features)
        return max(point - buffer_hours, 0.0), point + buffer_hours
