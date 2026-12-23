"""
Lab 6 Task 2 — Other single features:
Simple regression of price on each feature alone; rank by test R²/RMSE;
compare with standardized effects from the multiple model.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

from common import FEATURES, TARGET, load_house, report, rmse


def main() -> None:
    df, X_train, X_test, y_train, y_test = load_house()

    rows = []
    for feat in FEATURES:
        m = LinearRegression().fit(X_train[[feat]], y_train)
        pred = m.predict(X_test[[feat]])
        metrics = report(y_test, pred, 1)
        rows.append(
            {
                "feature": feat,
                "slope": m.coef_[0],
                "intercept": m.intercept_,
                "test_R2": metrics["R2"],
                "test_RMSE": metrics["RMSE"],
            }
        )

    tab = pd.DataFrame(rows).sort_values("test_R2", ascending=False).reset_index(drop=True)
    tab["rank_by_R2"] = range(1, len(tab) + 1)

    mlr = LinearRegression().fit(X_train, y_train)
    std_effect = pd.Series(mlr.coef_ * X_train.std().to_numpy(), index=FEATURES)
    std_rank = std_effect.abs().sort_values(ascending=False)

    print("=== Task 2: Simple regression per feature ===")
    print(tab[["feature", "test_R2", "test_RMSE", "rank_by_R2"]].round(3).to_string(index=False))
    print("\nStandardized effects from multiple model (|Δprice| for +1 SD):")
    print(std_effect.round(3).to_string())
    print("\nRank by |standardized effect|:")
    for i, (name, val) in enumerate(std_rank.items(), start=1):
        print(f"  {i}. {name:12s}  {val:+.3f}")

    simple_order = list(tab["feature"])
    std_order = list(std_rank.index)
    print("\nSimple-regression R² ranking:", simple_order)
    print("Standardized-effect ranking: ", std_order)
    print(
        "Do they agree?",
        "Yes — same order." if simple_order == std_order else "Not exactly — orders differ.",
    )
    print(
        "\nComment: Area dominates both rankings because it drives most of the price "
        "variation. Standardized effects are fairer for comparing units; single-feature "
        "R² also reflects how much variance that feature alone explains on the test set."
    )


if __name__ == "__main__":
    main()
