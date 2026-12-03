"""
Lab 7 Task 5:
Fit logistic regression using only the five features chosen by the depth-3 tree.
How does the test F1 change?
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import load_cancer


def main() -> None:
    X, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)

    tree3 = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
    imp = pd.Series(tree3.feature_importances_, index=X.columns)
    chosen = list(imp[imp > 0].sort_values(ascending=False).index)
    # Depth-3 tree typically uses ≤5 features; take up to five non-zero importances
    chosen = chosen[:5]
    print("=== Task 5: Logistic regression on tree-selected features ===")
    print("Features chosen by the depth-3 tree (non-zero importances):")
    print(imp[imp > 0].sort_values(ascending=False).round(3).to_string())
    print(f"\nUsing {len(chosen)} features: {chosen}")

    full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    full.fit(X_train, y_train)
    f1_full = f1_score(y_test, full.predict(X_test))

    reduced = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    reduced.fit(X_train[chosen], y_train)
    f1_red = f1_score(y_test, reduced.predict(X_test[chosen]))

    tab = pd.DataFrame(
        [
            {"model": "LogReg — all 30 features", "n_features": 30, "test_F1": f1_full},
            {
                "model": "LogReg — tree's 5 features",
                "n_features": len(chosen),
                "test_F1": f1_red,
            },
        ]
    )
    print("\n", tab.round(3).to_string(index=False))
    print(f"\nΔ F1 (reduced − full) = {f1_red - f1_full:+.3f}")
    print(
        "Comment: The shallow tree already picked the strongest signals (e.g. worst "
        "perimeter / concave points). Logistic regression on those few features often "
        "keeps most of the F1, showing redundancy among the 30 measurements — but the "
        "full model can still edge ahead when extra weak features help at the margin."
    )


if __name__ == "__main__":
    main()
