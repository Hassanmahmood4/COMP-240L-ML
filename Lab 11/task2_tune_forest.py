"""
Lab 11 Task 2:
Tune the Random Forest (max_depth and min_samples_leaf) and compare
its CV PR-AUC with 0.602.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from common import build, split_xy, tuned_gb


def main():
    X_train, _, y_train, _ = split_xy()
    tuned_gb()  # keep the same lab baseline available
    grid = {
        "model__max_depth": [4, 8, 12, None],
        "model__min_samples_leaf": [1, 5, 10],
    }
    search = GridSearchCV(
        build(RandomForestClassifier(200, random_state=42)),
        grid,
        cv=5,
        scoring="average_precision",
    ).fit(X_train, y_train)

    print("=== Task 2: tune Random Forest ===")
    print("Best settings:", search.best_params_)
    print(f"Best forest CV PR-AUC = {search.best_score_:.3f}")
    print("Tuned Gradient Boosting CV PR-AUC = 0.602")
    if search.best_score_ > 0.602:
        print("Comment: the tuned forest beats 0.602.")
    elif abs(search.best_score_ - 0.602) < 0.005:
        print("Comment: the tuned forest is about the same as 0.602.")
    else:
        print("Comment: the tuned forest stays below 0.602.")


if __name__ == "__main__":
    main()
