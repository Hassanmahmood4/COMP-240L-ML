"""
Lab 8 Task 2:
Change the split random_state to 0, 1 and 2; record logistic regression recall.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load_cancer


def main() -> None:
    rows = []
    for seed in [0, 1, 2]:
        _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=seed)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rec = recall_score(y_test, pred)
        rows.append(
            {
                "random_state": seed,
                "malignant_in_test": int(y_test.sum()),
                "recall": rec,
                "FN": int(((pred == 0) & (y_test == 1)).sum()),
            }
        )

    tab = pd.DataFrame(rows)
    print("=== Task 2: Logistic regression recall across split seeds ===")
    print(tab.round(3).to_string(index=False))
    print(
        f"\nRecall range: {tab['recall'].min():.3f} to {tab['recall'].max():.3f} "
        f"(spread {tab['recall'].max() - tab['recall'].min():.3f})"
    )
    print(
        "Comment: A single test-set recall moves with the split. Prefer cross-"
        "validated recall (mean ± std) when comparing models."
    )


if __name__ == "__main__":
    main()
