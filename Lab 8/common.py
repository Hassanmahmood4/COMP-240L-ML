"""Shared helpers for Lab 8 model-evaluation exercises."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
    """Breast cancer with malignant as positive class (1)."""
    bc = load_breast_cancer(as_frame=True)
    X = bc.data
    y = (bc.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X, y, X_train, X_test, y_train, y_test


def default_models():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "k-NN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "Decision tree (depth 3)": DecisionTreeClassifier(
            max_depth=3, random_state=0
        ),
    }
