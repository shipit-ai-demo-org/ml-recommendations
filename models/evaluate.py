"""Evaluation harness for the delivery-window model.

Promotion gate: a candidate replaces the champion only if it improves MAE by
at least 3% on the time-based holdout AND keeps p90 absolute error flat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

MAE_IMPROVEMENT_THRESHOLD = 0.03


@dataclass(frozen=True)
class EvalReport:
    mae_hours: float
    p90_abs_error_hours: float
    within_window_rate: float  # fraction of predictions inside the promised window
    n_samples: int


def evaluate(y_true: pd.Series, y_pred: np.ndarray, window_hours: float = 6.0) -> EvalReport:
    abs_err = np.abs(y_true.to_numpy() - y_pred)
    return EvalReport(
        mae_hours=float(mean_absolute_error(y_true, y_pred)),
        p90_abs_error_hours=float(np.percentile(abs_err, 90)),
        within_window_rate=float((abs_err <= window_hours).mean()),
        n_samples=len(y_true),
    )


def should_promote(candidate: EvalReport, champion: EvalReport) -> bool:
    mae_gain = (champion.mae_hours - candidate.mae_hours) / champion.mae_hours
    return mae_gain >= MAE_IMPROVEMENT_THRESHOLD and (
        candidate.p90_abs_error_hours <= champion.p90_abs_error_hours * 1.01
    )
