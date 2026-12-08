"""Single source of truth for the house-price model's features and data loading.

Pure numpy + csv (no pandas), so it imports on hosts where pandas' DLLs are blocked.
"""

import csv
from pathlib import Path

import numpy as np

MLOPS_DIR = Path(__file__).resolve().parent
DATA_PATH = MLOPS_DIR / "data" / "house_prices.csv"
MODEL_DIR = MLOPS_DIR / "model"
CHAMPION_PATH = MODEL_DIR / "champion.joblib"
CHAMPION_META_PATH = MODEL_DIR / "champion.json"
LOG_DIR = MLOPS_DIR / "logs"
PREDICTIONS_LOG = LOG_DIR / "predictions.jsonl"

FEATURES = ["size_marla", "bedrooms", "bathrooms", "location_score"]
TARGET = "price_lakh"


def load_dataset(path: Path = DATA_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Return X (n, 4) in FEATURES order and y (n,)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    X = np.array([[float(r[c]) for c in FEATURES] for r in rows])
    y = np.array([float(r[TARGET]) for r in rows])
    return X, y
