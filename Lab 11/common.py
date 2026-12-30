"""Shared Lab 11 data, pipeline and cost helpers (same seeds as the manual)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT_DIR = Path(__file__).resolve().parent / "outputs"
COST_MISS = 200_000
COST_INSPECT = 10_000
NUMERIC = ["age_years", "hours_since_service", "load_pct", "temperature_c", "vibration_mm_s"]
KNOWN_TYPES = ("Pump", "Motor", "Compressor")

_CACHE = {}


def make_plant_data(n, seed, temp_shift=0.0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "machine_type": r.choice(["Pump", "Motor", "Compressor"], n, p=[0.5, 0.3, 0.2]),
            "age_years": r.uniform(0, 15, n).round(1),
            "hours_since_service": r.uniform(0, 2000, n).round(0),
            "load_pct": r.normal(70, 12, n).clip(20, 100).round(1),
        }
    )
    d["temperature_c"] = (45 + 0.3 * d.load_pct + r.normal(0, 5, n) + temp_shift).round(1)
    d["vibration_mm_s"] = (
        1.5 + 0.12 * d.age_years + 0.0008 * d.hours_since_service + r.normal(0, 0.6, n)
    ).clip(0.2).round(2)
    risk = (
        -7.2
        + 1.3 * (d.vibration_mm_s - 3)
        + 0.10 * (d.temperature_c - temp_shift - 66)
        + 0.0015 * d.hours_since_service
        + 0.8 * (d.machine_type == "Compressor")
        + 2.0 * ((d.load_pct > 80) & (d.hours_since_service > 1200))
    )
    d["failure"] = (r.random(n) < 1 / (1 + np.exp(-risk - 1.5))).astype(int)
    return d


def load_clean():
    raw = make_plant_data(4000, seed=7)
    r = np.random.default_rng(1)
    raw.loc[r.choice(4000, 160, replace=False), "vibration_mm_s"] = np.nan
    raw.loc[r.choice(4000, 25, replace=False), "temperature_c"] = -999
    raw = pd.concat([raw, raw.sample(40, random_state=1)], ignore_index=True)
    df = raw.drop_duplicates().reset_index(drop=True)
    df["temperature_c"] = df["temperature_c"].replace(-999, np.nan)
    return df


def split_xy(df=None):
    if df is None:
        df = load_clean()
    X, y = df.drop(columns="failure"), df["failure"]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


def make_prepare(numeric=None):
    numeric = list(NUMERIC if numeric is None else numeric)
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["machine_type"]),
        ]
    )


def build(clf, numeric=None):
    return Pipeline([("prepare", make_prepare(numeric)), ("model", clf)])


def tuned_gb():
    if "best" not in _CACHE:
        X_train, _, y_train, _ = split_xy()
        grid = {
            "model__n_estimators": [50, 100, 200],
            "model__max_depth": [1, 2, 3],
            "model__learning_rate": [0.05, 0.1],
        }
        search = GridSearchCV(
            build(GradientBoostingClassifier(random_state=42)),
            grid,
            cv=5,
            scoring="average_precision",
        ).fit(X_train, y_train)
        _CACHE["best"] = search.best_estimator_
        _CACHE["cv_pr"] = search.best_score_
        _CACHE["p_cv"] = cross_val_predict(
            search.best_estimator_, X_train, y_train, cv=5, method="predict_proba"
        )[:, 1]
    return _CACHE["best"]


def cv_probs():
    tuned_gb()
    return _CACHE["p_cv"]


def total_cost(y_true, prob, threshold, miss=COST_MISS, inspect=COST_INSPECT):
    tn, fp, fn, tp = confusion_matrix(y_true, prob >= threshold).ravel()
    return int(fn * miss + (tp + fp) * inspect)


def best_threshold(y_true, prob, miss=COST_MISS, inspect=COST_INSPECT):
    grid_t = np.arange(0.01, 0.96, 0.01)
    costs = [total_cost(y_true, prob, t, miss, inspect) for t in grid_t]
    return round(float(grid_t[int(np.argmin(costs))]), 2), int(min(costs))
