"""
Lab 7 Task 1:
Change random_state of the train/test split to 0, 1 and 2 and record the test
accuracy of logistic regression, k-NN and decision tree. How much does it vary?
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import load_cancer


def main() -> None:
    rows = []
    for seed in [0, 1, 2]:
        _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=seed)
        models = {
            "LogisticRegression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000)
            ),
            "k-NN (k=5)": make_pipeline(
                StandardScaler(), KNeighborsClassifier(n_neighbors=5)
            ),
            "DecisionTree (depth=3)": DecisionTreeClassifier(
                max_depth=3, random_state=0
            ),
        }
        row = {"random_state": seed}
        for name, model in models.items():
            row[name] = model.fit(X_train, y_train).score(X_test, y_test)
        rows.append(row)

    tab = pd.DataFrame(rows).set_index("random_state")
    print("=== Task 1: Test accuracy across split seeds ===")
    print(tab.round(3).to_string())
    print("\nVariation (max − min) across seeds:")
    for col in tab.columns:
        spread = tab[col].max() - tab[col].min()
        print(f"  {col:24s}  range = {spread:.3f}  (min {tab[col].min():.3f}, max {tab[col].max():.3f})")
    print(
        "\nComment: With ~143 test rows, accuracy can move by a few percentage "
        "points just from changing the split. Rankings can swap for close models; "
        "prefer cross-validation for more stable comparisons."
    )


if __name__ == "__main__":
    main()
