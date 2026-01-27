"""Feature engineering for delivery-window and carrier models.

Raw shipment events come from the warehouse tables maintained by the
data-pipeline DAGs (fct_order_events, dim_carriers, dim_lanes).
"""

from __future__ import annotations

import pandas as pd

CATEGORICAL_FEATURES = ["carrier_id", "origin_region", "dest_region", "service_level"]
NUMERIC_FEATURES = [
    "distance_km",
    "parcel_weight_kg",
    "pickup_hour",
    "pickup_dow",
    "carrier_otr_30d",  # carrier on-time rate, trailing 30 days
    "lane_volume_7d",
]
TARGET = "transit_hours"


def build_feature_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Transform raw order events into the model feature frame."""
    df = events.copy()
    df["pickup_at"] = pd.to_datetime(df["pickup_at"], utc=True)
    df["pickup_hour"] = df["pickup_at"].dt.hour
    df["pickup_dow"] = df["pickup_at"].dt.dayofweek
    df["carrier_otr_30d"] = df["carrier_otr_30d"].fillna(df["carrier_otr_30d"].median())
    df["lane_volume_7d"] = df["lane_volume_7d"].fillna(0)

    # Drop rows that cannot be labeled (still in transit) or are data glitches.
    df = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] < 24 * 14)]
    return df[CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]].reset_index(drop=True)


def split_by_time(df: pd.DataFrame, pickup_at: pd.Series, holdout_days: int = 14):
    """Time-based split: the last *holdout_days* of pickups become the eval set."""
    cutoff = pickup_at.max() - pd.Timedelta(days=holdout_days)
    train_mask = pickup_at <= cutoff
    return df[train_mask], df[~train_mask]
