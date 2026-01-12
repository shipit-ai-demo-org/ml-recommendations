"""CargoCloud ML models.

Delivery-window prediction (regression over historical transit times) and
carrier recommendation (ranking carriers per lane by predicted on-time rate).
"""

__version__ = "0.4.1"

MODEL_REGISTRY_BUCKET = "s3://cargocloud-models"
