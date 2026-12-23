"""
Lab 7 Task 2:
Repeat k-NN with weights='distance' and with metric='manhattan'. Does either help?
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import cv_splitter, load_cancer


def main() -> None:
    _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)
    cv = cv_splitter()

    configs = [
        ("uniform + euclidean (Step 8 baseline)", dict(n_neighbors=5, weights="uniform", metric="euclidean")),
        ("distance + euclidean", dict(n_neighbors=5, weights="distance", metric="euclidean")),
        ("uniform + manhattan", dict(n_neighbors=5, weights="uniform", metric="manhattan")),
        ("distance + manhattan", dict(n_neighbors=5, weights="distance", metric="manhattan")),
    ]

    rows = []
    for name, params in configs:
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(**params))
        cv_acc = cross_val_score(model, X_train, y_train, cv=cv).mean()
        test_acc = model.fit(X_train, y_train).score(X_test, y_test)
        rows.append({"config": name, "CV_acc": cv_acc, "test_acc": test_acc})

    tab = pd.DataFrame(rows)
    print("=== Task 2: k-NN weight / metric variants ===")
    print(tab.round(3).to_string(index=False))

    base = tab.iloc[0]["test_acc"]
    best = tab.loc[tab["test_acc"].idxmax()]
    print(f"\nBaseline test accuracy: {base:.3f}")
    print(f"Best among variants: {best['config']} (test {best['test_acc']:.3f})")
    print(
        "\nDoes either help? Distance weighting and Manhattan distance give at most "
        "a small change here (often within one or two test errors). Neither is a clear "
        "win over the Step-8 scaled uniform Euclidean k-NN on this dataset."
    )


if __name__ == "__main__":
    main()
