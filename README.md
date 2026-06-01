# ml-recommendations

ML-powered delivery-window prediction and carrier recommendation models for
**CargoCloud**, the parcel-logistics platform.

## Models

- **Delivery-window prediction** — gradient-boosting regression over
  historical transit times; serves the promised delivery window shown at
  checkout (point estimate clamped to 4h–10d, ±3h customer window).
- **Carrier recommendation** — ranks carriers per lane by predicted on-time
  rate (feature pipeline shared with the delivery-window model).

## Layout

| Path                  | Purpose                                          |
|-----------------------|--------------------------------------------------|
| `models/features.py`  | Feature engineering + time-based train/eval split |
| `models/train.py`     | Training pipeline (HistGradientBoostingRegressor) |
| `models/evaluate.py`  | Eval metrics + champion/challenger promotion gate |
| `serving/predictor.py`| Artifact loading and clamped inference            |
| `serving/api.py`      | FastAPI endpoint called by orders-api at checkout |

## Training

```bash
python -m models.train --events data/order_events.parquet --out artifacts/
```

## Related repositories

- [data-pipeline](https://github.com/shipit-ai-demo-org/data-pipeline) — builds the warehouse tables this repo trains on (feature source)
- [orders-api](https://github.com/shipit-ai-demo-org/orders-api) — calls the serving endpoint at checkout for delivery promises
