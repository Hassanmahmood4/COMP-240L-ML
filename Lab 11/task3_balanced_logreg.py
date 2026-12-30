"""
Lab 11 Task 3:
Add class_weight='balanced' to logistic regression.
How do recall and PR-AUC change?
"""

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

from common import build, split_xy


def scores(clf, X, y):
    s = cross_validate(
        build(clf),
        X,
        y,
        cv=5,
        scoring=["recall", "average_precision"],
    )
    return s["test_recall"].mean(), s["test_average_precision"].mean()


def main():
    X_train, _, y_train, _ = split_xy()
    rec0, pr0 = scores(LogisticRegression(max_iter=1000), X_train, y_train)
    rec1, pr1 = scores(
        LogisticRegression(max_iter=1000, class_weight="balanced"), X_train, y_train
    )

    print("=== Task 3: balanced logistic regression ===")
    print(f"{'model':28s}  {'recall':>8}  {'PR-AUC':>8}")
    print(f"{'Logistic Regression':28s}  {rec0:8.3f}  {pr0:8.3f}")
    print(f"{'Balanced logistic':28s}  {rec1:8.3f}  {pr1:8.3f}")
    print(
        f"Comment: recall changes by {rec1 - rec0:+.3f} and PR-AUC by {pr1 - pr0:+.3f}."
    )


if __name__ == "__main__":
    main()
