"""Shared helpers for Lab 5 (Breast Cancer Wisconsin EDA exercises)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

OUT_DIR = Path(__file__).resolve().parent / "outputs"

# Colour-blind-safe class colours from the lab manual (used in every figure).
BENIGN, MALIGNANT = "#0072B2", "#D55E00"
PALETTE = {"benign": BENIGN, "malignant": MALIGNANT}
ORDER = ["benign", "malignant"]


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


def load_breast_df() -> tuple[pd.DataFrame, list[str]]:
    """Return the framed dataset plus the 30 feature column names."""
    bc = load_breast_cancer(as_frame=True)
    df = bc.frame.copy()
    # sklearn: target 0 = malignant, 1 = benign
    df["diagnosis"] = np.where(df["target"] == 0, "malignant", "benign")
    df["malignant"] = (df["target"] == 0).astype(int)
    features = list(bc.feature_names)
    return df, features
