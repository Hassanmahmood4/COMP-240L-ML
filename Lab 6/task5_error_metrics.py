"""
Lab 6 Task 5 — Error metrics:
Add one absurd test price (200 million); recompute MAE, RMSE, R².
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

from common import load_house, report


def main() -> None:
    _, X_train, X_test, y_train, y_test = load_house()
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)

    clean = report(y_test, pred, 4)

    # Inject one absurd price on the first test row (prediction stays the same)
    y_corrupt = y_test.copy()
    y_corrupt.iloc[0] = 200.0
    pred_corrupt = pred.copy()  # model not refit; only evaluation labels change
    dirty = report(y_corrupt, pred_corrupt, 4)

    tab = pd.DataFrame(
        {
            "clean_test": clean,
            "with_200_mpkr_outlier": dirty,
            "absolute_change": {k: dirty[k] - clean[k] for k in clean},
            "relative_change_%": {
                k: 100 * (dirty[k] - clean[k]) / abs(clean[k]) if clean[k] != 0 else float("nan")
                for k in clean
            },
        }
    )

    print("=== Task 5: Error metrics with an absurd test price ===")
    print("Injected price_mpkr = 200 on one test house (model unchanged).")
    print(tab.round(3).to_string())

    # Which metric reacts most (by relative change of MAE/RMSE/R2)
    focus = ["MAE", "RMSE", "R2"]
    rel = {k: abs(tab.loc[k, "relative_change_%"]) for k in focus}
    winner = max(rel, key=rel.get)
    print(f"\nLargest relative reaction: {winner}")
    print(
        "Why: RMSE squares residuals, so one huge miss (≈200 − predicted ≈ 20) "
        "dominates the average of squares. MAE grows only linearly with that miss. "
        "R² also collapses because SSE jumps while SST is inflated by the outlier — "
        "but RMSE is the classic 'outlier-sensitive' error metric among the three."
    )


if __name__ == "__main__":
    main()
