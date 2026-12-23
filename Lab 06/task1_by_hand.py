"""
Lab 6 Task 1 — By hand:
For (1,2), (2,3), (3,5), (4,4), (5,6) compute slope, intercept, SSE, R².
Check with LinearRegression and r2_score.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def main() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 3.0, 5.0, 4.0, 6.0])

    # Closed-form simple regression (population/sample cov with ddof=1 matches sklearn)
    slope = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    intercept = y.mean() - slope * x.mean()
    y_hat = intercept + slope * x
    sse = float(np.sum((y - y_hat) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2_hand = 1 - sse / sst

    print("=== Task 1: By-hand simple regression ===")
    print("Points: (1,2), (2,3), (3,5), (4,4), (5,6)")
    print(f"\nBy hand:")
    print(f"  slope     = {slope:.6f}")
    print(f"  intercept = {intercept:.6f}")
    print(f"  SSE       = {sse:.6f}")
    print(f"  R²        = {r2_hand:.6f}")

    model = LinearRegression().fit(x.reshape(-1, 1), y)
    pred = model.predict(x.reshape(-1, 1))
    print(f"\nsklearn LinearRegression:")
    print(f"  slope     = {model.coef_[0]:.6f}")
    print(f"  intercept = {model.intercept_:.6f}")
    print(f"  SSE       = {np.sum((y - pred) ** 2):.6f}")
    print(f"  r2_score  = {r2_score(y, pred):.6f}")
    print(
        "\nMatch:",
        bool(
            np.isclose(slope, model.coef_[0])
            and np.isclose(intercept, model.intercept_)
            and np.isclose(r2_hand, r2_score(y, pred))
        ),
    )


if __name__ == "__main__":
    main()
