"""
Lab 7 Task 4:
Train a decision tree with min_samples_leaf=5 instead of limiting depth;
compare CV accuracy with the best depth-limited tree.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from common import cv_splitter, load_cancer


def main() -> None:
    _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)
    cv = cv_splitter()

    # Best depth-limited tree (same search as Step 11)
    depths = list(range(1, 11))
    depth_cv = []
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, random_state=0)
        depth_cv.append(cross_val_score(m, X_train, y_train, cv=cv).mean())
    best_d = depths[int(pd.Series(depth_cv).idxmax())]
    best_depth_cv = max(depth_cv)
    depth_model = DecisionTreeClassifier(max_depth=best_d, random_state=0).fit(
        X_train, y_train
    )

    leaf_model = DecisionTreeClassifier(min_samples_leaf=5, random_state=0)
    leaf_cv = cross_val_score(leaf_model, X_train, y_train, cv=cv).mean()
    leaf_model.fit(X_train, y_train)

    tab = pd.DataFrame(
        [
            {
                "model": f"max_depth={best_d} (best by CV)",
                "CV_acc": best_depth_cv,
                "test_acc": depth_model.score(X_test, y_test),
                "depth": depth_model.get_depth(),
                "leaves": depth_model.get_n_leaves(),
            },
            {
                "model": "min_samples_leaf=5 (no max_depth)",
                "CV_acc": leaf_cv,
                "test_acc": leaf_model.score(X_test, y_test),
                "depth": leaf_model.get_depth(),
                "leaves": leaf_model.get_n_leaves(),
            },
        ]
    )

    print("=== Task 4: min_samples_leaf=5 vs best depth-limited tree ===")
    print(tab.round(3).to_string(index=False))
    print(
        f"\nCV comparison: leaf-limited {leaf_cv:.3f} vs depth-limited {best_depth_cv:.3f} "
        f"(Δ = {leaf_cv - best_depth_cv:+.3f})."
    )
    print(
        "Comment: min_samples_leaf=5 stops tiny pure leaves and often matches or nearly "
        "matches a carefully chosen max_depth, with a simpler complexity control. Small "
        "CV gaps on ~426 rows are within noise."
    )


if __name__ == "__main__":
    main()
