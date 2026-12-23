"""
Lab 8 Task 6:
Plot the ROC curve for each Iris class (one-vs-rest) and report the three AUC values.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from common import BLUE, GREEN, GREY, OUT_DIR, VERM, configure_plots


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        iris.data,
        iris.target,
        test_size=0.3,
        stratify=iris.target,
        random_state=1,
    )
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(C=1, max_iter=1000)
    ).fit(Xi_tr, yi_tr)
    proba = clf.predict_proba(Xi_te)
    y_bin = label_binarize(yi_te, classes=[0, 1, 2])
    names = list(iris.target_names)
    colors = [BLUE, VERM, GREEN]

    print("=== Task 6: Iris one-vs-rest ROC AUC ===")
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    for i, (name, col) in enumerate(zip(names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        auc = roc_auc_score(y_bin[:, i], proba[:, i])
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC={auc:.3f})")
        print(f"  {name:12s}  one-vs-rest AUC = {auc:.3f}")

    macro = roc_auc_score(yi_te, proba, multi_class="ovr", average="macro")
    print(f"\nMacro-average OvR AUC = {macro:.3f}")

    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Task 6: Iris ROC curves (one-vs-rest)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    path = OUT_DIR / "task6_iris_ovr_roc.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
