"""Shared helpers for Lab 6 regression exercises (house + diabetes)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
HOUSE_CSV = DATA_DIR / "house_prices.csv"

FEATURES = ["area_sqft", "bedrooms", "age_years", "distance_km"]
TARGET = "price_mpkr"

TRUE = {
    "intercept": 2.0,
    "area_sqft": 0.011,
    "bedrooms": 0.8,
    "age_years": -0.15,
    "distance_km": -0.30,
}
NOISE_SD = 2.0

# Manual colours: observed = blue, fitted = vermilion, neutral = grey
DATA, FIT, GREY = "#0072B2", "#D55E00", "#6b7a8c"


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def report(y_true, y_pred, n_features=None) -> dict:
    r2 = r2_score(y_true, y_pred)
    out = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "R2": r2,
    }
    if n_features is not None:
        n_ = len(y_true)
        out["adj_R2"] = 1 - (1 - r2) * (n_ - 1) / (n_ - n_features - 1)
    return out


def make_house_df(seed: int = 2024) -> pd.DataFrame:
    """Same generative process as Lab 06 Part A."""
    rng = np.random.default_rng(seed)
    n = 300
    area = rng.normal(1800, 450, n).clip(600, 3500).round(0)
    bedrooms = np.clip(np.round(area / 650 + rng.normal(0, 0.7, n)), 1, 6)
    age = rng.integers(0, 35, n).astype(float)
    distance = rng.uniform(1, 25, n).round(1)
    price = (
        TRUE["intercept"]
        + TRUE["area_sqft"] * area
        + TRUE["bedrooms"] * bedrooms
        + TRUE["age_years"] * age
        + TRUE["distance_km"] * distance
        + rng.normal(0, NOISE_SD, n)
    ).round(2)
    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "age_years": age,
            "distance_km": distance,
            "price_mpkr": price,
        }
    )


def load_house(random_state: int = 42, test_size: float = 0.25):
    """Load (or create) house data and return a fixed train/test split."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if HOUSE_CSV.exists():
        df = pd.read_csv(HOUSE_CSV)
    else:
        df = make_house_df()
        df.to_csv(HOUSE_CSV, index=False)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df[TARGET],
        test_size=test_size,
        random_state=random_state,
    )
    return df, X_train, X_test, y_train, y_test
