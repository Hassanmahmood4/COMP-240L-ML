"""
Lab 6 Task 3 — Split variation:
30 different random_state values; mean/std of test R² and RMSE; histogram;
how often is test R² above training R²?
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from common import DATA, FEATURES, OUT_DIR, TARGET, configure_plots, load_house, rmse


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, *_ = load_house()

    rows = []
    for seed in range(30):
        X_tr, X_te, y_tr, y_te = train_test_split(
            df[FEATURES], df[TARGET], test_size=0.25, random_state=seed
        )
        m = LinearRegression().fit(X_tr, y_tr)
        tr_r2 = r2_score(y_tr, m.predict(X_tr))
        te_r2 = r2_score(y_te, m.predict(X_te))
        te_rmse = rmse(y_te, m.predict(X_te))
        rows.append(
            {
                "random_state": seed,
                "train_R2": tr_r2,
                "test_R2": te_r2,
                "test_RMSE": te_rmse,
                "test_gt_train": te_r2 > tr_r2,
            }
        )

    tab = pd.DataFrame(rows)
    print("=== Task 3: Split variation (30 random_state values) ===")
    print(f"Test R²   : mean = {tab['test_R2'].mean():.3f}, std = {tab['test_R2'].std():.3f}")
    print(f"Test RMSE : mean = {tab['test_RMSE'].mean():.3f}, std = {tab['test_RMSE'].std():.3f}")
    n_above = int(tab["test_gt_train"].sum())
    print(f"Test R² > train R²: {n_above} of 30 ({100 * n_above / 30:.0f}%)")
    print(
        "\nComment: With only ~75 test rows, sampling noise can make test R² exceed "
        "train R² fairly often — that is not evidence against over-fitting; prefer CV."
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(tab["test_R2"], bins=10, color=DATA, edgecolor="white")
    axes[0].axvline(tab["test_R2"].mean(), color="#222222", ls="--", lw=1.2, label="mean")
    axes[0].set_xlabel("Test R²")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution of test R² over 30 splits")
    axes[0].legend(frameon=False)

    axes[1].hist(tab["test_RMSE"], bins=10, color=DATA, edgecolor="white")
    axes[1].axvline(tab["test_RMSE"].mean(), color="#222222", ls="--", lw=1.2, label="mean")
    axes[1].set_xlabel("Test RMSE")
    axes[1].set_title("Distribution of test RMSE over 30 splits")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task3_split_variation.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
