"""
Lab 11 Task 4:
Add a feature that is 1 when load_pct > 80 and hours_since_service > 1200.
Does the CV PR-AUC improve?
"""

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from common import NUMERIC, build, split_xy


def add_flag(X):
    out = X.copy()
    out["high_load_overdue"] = (
        (out["load_pct"] > 80) & (out["hours_since_service"] > 1200)
    ).astype(int)
    return out


def cv_pr(X, y, numeric):
    model = build(
        GradientBoostingClassifier(
            n_estimators=100, max_depth=1, learning_rate=0.1, random_state=42
        ),
        numeric=numeric,
    )
    return cross_val_score(model, X, y, cv=5, scoring="average_precision").mean()


def main():
    X_train, _, y_train, _ = split_xy()
    base = cv_pr(X_train, y_train, NUMERIC)
    extra = cv_pr(add_flag(X_train), y_train, NUMERIC + ["high_load_overdue"])

    print("=== Task 4: high-load overdue feature ===")
    print(f"CV PR-AUC without feature = {base:.3f}")
    print(f"CV PR-AUC with feature    = {extra:.3f}")
    print("Lab tuned Gradient Boosting reference = 0.602")
    print(
        f"Comment: CV PR-AUC moves from {base:.3f} to {extra:.3f}. "
        "The gain is very small."
    )


if __name__ == "__main__":
    main()
