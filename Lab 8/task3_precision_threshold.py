"""
Lab 8 Task 3:
In Step 10, find the lowest threshold at which precision is at least 0.99,
and report the recall there.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, precision_score, recall_score

from common import BLUE, OUT_DIR, VERM, configure_plots, default_models, load_cancer


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)
    lr = default_models()["Logistic regression"].fit(X_train, y_train)
    y_score = lr.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    # Dense threshold scan; pick the *lowest* threshold with precision >= 0.99
    ts = np.linspace(0.01, 0.99, 99)
    rows = []
    for t in ts:
        pred = (y_score >= t).astype(int)
        rows.append(
            {
                "threshold": t,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred),
            }
        )
    tab = pd.DataFrame(rows)
    ok = tab[tab["precision"] >= 0.99]
    if ok.empty:
        chosen = tab.iloc[tab["precision"].idxmax()]
        note = "No threshold reached precision 0.99; reporting max-precision row."
    else:
        chosen = ok.loc[ok["threshold"].idxmin()]
        note = "Lowest threshold with precision ≥ 0.99 (keeps the most recall)."

    print("=== Task 3: Lowest threshold with precision ≥ 0.99 ===")
    print(note)
    print(f"threshold = {chosen['threshold']:.3f}")
    print(f"precision = {chosen['precision']:.3f}")
    print(f"recall    = {chosen['recall']:.3f}")

    prec, rec, thr = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.plot(rec, prec, color=BLUE, lw=2)
    ax.scatter(
        [chosen["recall"]],
        [chosen["precision"]],
        color=VERM,
        zorder=3,
        s=50,
        label=f"chosen t={chosen['threshold']:.2f}",
    )
    ax.axhline(0.99, color="#333333", ls=":", lw=1, label="precision = 0.99")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Task 3: Precision–recall curve")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task3_precision_threshold.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
