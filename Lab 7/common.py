"""Shared helpers for Lab 7 classification exercises."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"

BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#6b7a8c"


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def load_cancer(random_state: int = 42, test_size: float = 0.25):
    """Breast cancer data with malignant as positive class (1)."""
    bc = load_breast_cancer(as_frame=True)
    X = bc.data
    y = (bc.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X, y, X_train, X_test, y_train, y_test


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
