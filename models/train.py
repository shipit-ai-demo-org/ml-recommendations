"""Train the delivery-window prediction model.

Usage:
    python -m models.train --events data/order_events.parquet --out artifacts/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from models.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_feature_frame


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=400,
        learning_rate=0.06,
        max_depth=8,
        random_state=42,
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def train(events_path: Path, out_dir: Path) -> Path:
    events = pd.read_parquet(events_path)
    df = build_feature_frame(events)
    X, y = df.drop(columns=[TARGET]), df[TARGET]

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / "delivery_window.joblib"
    joblib.dump(pipeline, artifact)
    (out_dir / "training_meta.json").write_text(
        json.dumps({"rows": len(df), "features": list(X.columns)}, indent=2)
    )
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    path = train(args.events, args.out)
    print(f"model written to {path}")
