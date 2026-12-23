"""
Lab 8 Task 1:
Repeat Steps 4–8 for k-NN and the decision tree; table of TP, FP, FN, TN,
precision, recall and F1 (include logistic for comparison).
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from common import default_models, load_cancer


def main() -> None:
    _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)
    models = default_models()
    for m in models.values():
        m.fit(X_train, y_train)

    rows = []
    for name, m in models.items():
        pred = m.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        rows.append(
            {
                "model": name,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "F1": f1_score(y_test, pred),
            }
        )

    tab = pd.DataFrame(rows)
    print("=== Task 1: Confusion counts + precision / recall / F1 ===")
    print(tab.round(3).to_string(index=False))
    print(
        "\nComment: Logistic regression has the fewest misses (FN) and the highest "
        "F1. k-NN is close. The shallow tree trades more FN for a still-high "
        "precision, so its recall and F1 drop."
    )


if __name__ == "__main__":
    main()
