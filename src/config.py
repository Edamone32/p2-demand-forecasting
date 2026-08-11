"""P2 configuration.

The benchmark protocol lives here so that every arm is *forced* to use the same
horizon, the same folds and the same series. An arm that quietly used a
different split would win for the wrong reason, and that is the most common way
forecasting comparisons go wrong.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_MODE = os.environ.get("P2_DATA_MODE", "synthetic")   # "synthetic" | "real"
DATA_DIR = ROOT / "data" / DATA_MODE
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
for _p in (DATA_DIR, REPORTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# ---- benchmark protocol (identical for every arm) --------------------------
HORIZON = 28          # M5's horizon: four weeks
N_FOLDS = 3           # rolling-origin folds
FOLD_STRIDE = 28      # each fold moves the origin forward by one horizon
SEASON = 7            # weekly seasonality in daily retail data

# ---- synthetic data shape ---------------------------------------------------
N_STORES = 3
N_DEPTS = 5
N_ITEMS_PER_DEPT = 20      # -> 300 bottom-level series
N_DAYS = 1200              # ~3.3 years

# ---- quantiles for the prediction-interval arm ------------------------------
QUANTILES = [0.5, 0.67, 0.75, 0.85, 0.90, 0.95, 0.99]
