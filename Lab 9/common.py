"""Shared helpers for Lab 9 clustering exercises."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"

BLUE, VERM, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6b7a8c"
COLORS = [BLUE, VERM, GREEN, PURPLE, "#E69F00", "#56B4E9", GREY, "#000000"]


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


def load_iris_data():
    iris = load_iris(as_frame=True)
    X = iris.data
    true = iris.target.to_numpy()
    Xs = StandardScaler().fit_transform(X)
    return iris, X, Xs, true


def load_wine_data():
    wine = load_wine(as_frame=True)
    Xw, yw = wine.data, wine.target
    Xws = StandardScaler().fit_transform(Xw)
    return wine, Xw, Xws, yw
