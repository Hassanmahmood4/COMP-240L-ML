"""
Lab 6 Task 4 — Learning curve:
Train on 20, 40, 80, 160, 225 houses; plot train/test RMSE vs size.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from common import DATA, FEATURES, FIT, OUT_DIR, TARGET, configure_plots, load_house, rmse


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, *_ = load_house()

    # Fixed test set from the usual split; vary how much of the remaining train pool we use
    X_pool, X_test, y_pool, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.25, random_state=42
    )
    sizes = [20, 40, 80, 160, 225]
    rows = []
    for n in sizes:
        X_tr = X_pool.iloc[:n]
        y_tr = y_pool.iloc[:n]
        m = LinearRegression().fit(X_tr, y_tr)
        rows.append(
            {
                "n_train": n,
                "train_RMSE": rmse(y_tr, m.predict(X_tr)),
                "test_RMSE": rmse(y_test, m.predict(X_test)),
            }
        )

    tab = pd.DataFrame(rows)
    print("=== Task 4: Learning curve ===")
    print(tab.round(3).to_string(index=False))

    # Flatten: first size where test RMSE drop vs previous is small
    diffs = tab["test_RMSE"].diff().abs()
    flat_at = None
    for i in range(1, len(tab)):
        if diffs.iloc[i] < 0.15:
            flat_at = int(tab.loc[i, "n_train"])
            break
    print(
        f"\nTest RMSE flattens around n ≈ {flat_at or sizes[-1]} "
        "(further data helps only a little once the linear signal is well estimated)."
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(tab["n_train"], tab["train_RMSE"], marker="o", color=FIT, label="train RMSE")
    ax.plot(tab["n_train"], tab["test_RMSE"], marker="o", color=DATA, label="test RMSE")
    ax.set_xlabel("Training-set size")
    ax.set_ylabel("RMSE (million PKR)")
    ax.set_title("Task 4: Learning curve — multiple linear regression")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task4_learning_curve.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
