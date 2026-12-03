"""
Lab 7 Task 3:
Find the decision threshold that gives recall of at least 0.98 and report precision.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BLUE, OUT_DIR, VERM, configure_plots, load_cancer


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    # Scan many thresholds; pick the highest threshold with recall >= 0.98
    # (highest threshold → best precision among those that meet the recall goal)
    thresholds = np.linspace(0.01, 0.99, 99)
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append(
            {
                "threshold": t,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred),
            }
        )
    tab = pd.DataFrame(rows)
    ok = tab[tab["recall"] >= 0.98]
    if ok.empty:
        chosen = tab.iloc[tab["recall"].idxmax()]
        note = "No threshold reached recall 0.98; reporting the max-recall row."
    else:
        chosen = ok.loc[ok["threshold"].idxmax()]
        note = "Highest threshold that still keeps recall ≥ 0.98 (best precision among them)."

    print("=== Task 3: Threshold for recall ≥ 0.98 ===")
    print(note)
    print(f"threshold = {chosen['threshold']:.3f}")
    print(f"recall    = {chosen['recall']:.3f}")
    print(f"precision = {chosen['precision']:.3f}")

    # Also show the manual's discrete table for context
    print("\nReference grid (Step 6 style):")
    grid = []
    for t in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]:
        pred = (proba >= t).astype(int)
        grid.append(
            [
                t,
                precision_score(y_true, pred, zero_division=0),
                recall_score(y_true, pred),
            ]
        )
    print(
        pd.DataFrame(grid, columns=["threshold", "precision", "recall"])
        .round(3)
        .to_string(index=False)
    )

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(tab["threshold"], tab["precision"], color=BLUE, lw=2, label="precision")
    ax.plot(tab["threshold"], tab["recall"], color=VERM, lw=2, label="recall")
    ax.axhline(0.98, color="#333333", ls=":", lw=1, label="recall = 0.98")
    ax.axvline(chosen["threshold"], color="#333333", ls="--", lw=1)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Task 3: Precision / recall vs threshold")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task3_recall_threshold.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
