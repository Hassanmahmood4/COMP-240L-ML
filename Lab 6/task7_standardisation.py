"""
Lab 6 Task 7 — Standardisation:
Standardize features, refit OLS (what changes / stays). Then Ridge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from common import FEATURES, load_house, rmse


def main() -> None:
    _, X_train, X_test, y_train, y_test = load_house()

    # Raw OLS
    raw = LinearRegression().fit(X_train, y_train)
    pred_raw = raw.predict(X_test)

    # Standardized features (fit scaler on train only)
    scaler = StandardScaler().fit(X_train)
    Z_tr = scaler.transform(X_train)
    Z_te = scaler.transform(X_test)
    std = LinearRegression().fit(Z_tr, y_train)
    pred_std = std.predict(Z_te)

    print("=== Task 7: Standardisation (OLS) ===")
    coef_cmp = pd.DataFrame(
        {
            "raw_coef": raw.coef_,
            "std_coef": std.coef_,
        },
        index=FEATURES,
    )
    print(coef_cmp.round(4).to_string())
    print(f"\nIntercept raw = {raw.intercept_:.4f} | standardized = {std.intercept_:.4f}")
    print(f"Predictions equal? {np.allclose(pred_raw, pred_std)}")
    print(f"Test R² raw = {r2_score(y_test, pred_raw):.4f} | std = {r2_score(y_test, pred_std):.4f}")
    print(
        "\nWhat changes: coefficients and intercept (they are in SD units after scaling).\n"
        "What stays the same: predictions and R² (OLS is equivariant to feature scaling)."
    )

    # Ridge: scaling matters
    print("\n=== Ridge (α=10): scaling matters ===")
    ridge_raw = Ridge(alpha=10.0).fit(X_train, y_train)
    ridge_std = Ridge(alpha=10.0).fit(Z_tr, y_train)
    # For fair prediction compare, map std-model preds back is already on y scale
    print(
        pd.DataFrame(
            {
                "Ridge_raw_coef": ridge_raw.coef_,
                "Ridge_std_coef": ridge_std.coef_,
            },
            index=FEATURES,
        ).round(4).to_string()
    )
    print(
        f"Test RMSE raw features = {rmse(y_test, ridge_raw.predict(X_test)):.3f} | "
        f"standardized = {rmse(y_test, ridge_std.predict(Z_te)):.3f}"
    )
    print(
        "Ridge shrinks coefficients toward 0 with a shared penalty, so large-scale "
        "features (area_sqft) would dominate without StandardScaler. After scaling, "
        "the penalty treats features fairly — coefficients and often test error change."
    )


if __name__ == "__main__":
    main()
