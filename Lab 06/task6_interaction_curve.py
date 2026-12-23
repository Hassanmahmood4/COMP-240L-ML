"""
Lab 6 Task 6 — Interaction and curve:
Add area² and area × bedrooms; check test RMSE and adjusted R².
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

from common import FEATURES, NOISE_SD, TRUE, load_house, report


def enrich(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    out["area_sq"] = out["area_sqft"] ** 2
    out["area_x_bedrooms"] = out["area_sqft"] * out["bedrooms"]
    return out


def main() -> None:
    _, X_train, X_test, y_train, y_test = load_house()

    base = LinearRegression().fit(X_train, y_train)
    base_te = report(y_test, base.predict(X_test), n_features=4)

    Xtr_e, Xte_e = enrich(X_train), enrich(X_test)
    enriched = LinearRegression().fit(Xtr_e, y_train)
    enr_te = report(y_test, enriched.predict(Xte_e), n_features=Xtr_e.shape[1])

    tab = pd.DataFrame(
        {
            "linear (4 features)": base_te,
            "with area² + area×bedrooms": enr_te,
        }
    ).T

    print("=== Task 6: Interaction and curve terms ===")
    print(tab.round(3).to_string())
    print(f"\nTrue data-generating process is LINEAR (noise sd = {NOISE_SD}).")
    print("True coefficients:", TRUE)
    print(
        "\nDo test RMSE / adj_R² improve?",
        "Slightly or not at all — extras are unnecessary."
        if enr_te["RMSE"] >= base_te["RMSE"] - 0.05
        else "They moved a little; check adj_R² for a fairer verdict.",
    )
    print(
        "Explanation: houses were generated as a linear function of area, bedrooms, "
        "age and distance plus Gaussian noise. Quadratic/interaction terms cannot "
        "recover a missing non-linear truth that is not there; they mostly fit noise. "
        "Adjusted R² / test RMSE should stay similar or worsen."
    )


if __name__ == "__main__":
    main()
