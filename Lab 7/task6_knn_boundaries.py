"""
Lab 7 Task 6:
On Iris, plot the boundary of k-NN with k=1 and k=25 and describe the difference.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BLUE, GREEN, OUT_DIR, VERM, configure_plots


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    two = ["petal length (cm)", "petal width (cm)"]
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        iris.data, iris.target, test_size=0.3, stratify=iris.target, random_state=42
    )

    xx, yy = np.meshgrid(np.linspace(0.5, 7.2, 300), np.linspace(-0.1, 2.7, 300))
    grid = pd.DataFrame({two[0]: xx.ravel(), two[1]: yy.ravel()})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, k in zip(axes, [1, 25]):
        model = make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=k)
        ).fit(Xi_tr[two], yi_tr)
        acc = model.score(Xi_te[two], yi_te)
        zz = model.predict(grid).reshape(xx.shape)
        ax.contourf(
            xx,
            yy,
            zz,
            levels=[-0.5, 0.5, 1.5, 2.5],
            colors=["#a6cee3", "#fdbf9f", "#a8ddb5"],
        )
        ax.scatter(
            Xi_te[two[0]],
            Xi_te[two[1]],
            c=yi_te,
            cmap=ListedColormap([BLUE, VERM, GREEN]),
            edgecolors="white",
            s=40,
        )
        ax.set_title(f"k-NN (k={k})\ntest accuracy {acc:.2f}", fontsize=10)
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.grid(False)
        print(f"k={k:2d}  test accuracy (2 features) = {acc:.3f}")

    fig.suptitle("Task 6: Iris decision boundaries — k=1 vs k=25", y=1.02)
    fig.tight_layout()
    path = OUT_DIR / "task6_knn_boundaries.png"
    fig.savefig(path)
    plt.close(fig)

    print("\n=== Task 6: k=1 vs k=25 boundaries ===")
    print(
        "Difference: k=1 draws a highly irregular boundary that hugs every training "
        "point (high variance, can over-fit islands of noise). k=25 averages over many "
        "neighbours, so the regions become smooth and rounded (higher bias, more "
        "stable). The plot shows jagged class patches for k=1 versus softer, simpler "
        "regions for k=25."
    )
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
