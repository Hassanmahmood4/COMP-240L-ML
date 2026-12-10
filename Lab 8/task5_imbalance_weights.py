"""
Lab 8 Task 5:
Change the weights in Step 6 to [0.99, 0.01]. How do accuracy, recall, ROC-AUC
and average precision change?
"""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(weights, label: str) -> dict:
    Xr, yr = make_classification(
        n_samples=4000,
        n_features=10,
        n_informative=4,
        n_clusters_per_class=1,
        weights=weights,
        class_sep=0.4,
        flip_y=0.03,
        random_state=0,
    )
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        Xr, yr, test_size=0.25, stratify=yr, random_state=0
    )
    never = DummyClassifier(strategy="most_frequent").fit(Xr_tr, yr_tr)
    real = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        Xr_tr, yr_tr
    )
    p_never = never.predict(Xr_te)
    p_real = real.predict(Xr_te)
    s_real = real.predict_proba(Xr_te)[:, 1]
    return {
        "setting": label,
        "weights": str(weights),
        "positive_share": float(yr_te.mean()),
        "always_neg_acc": accuracy_score(yr_te, p_never),
        "always_neg_recall": recall_score(yr_te, p_never, zero_division=0),
        "logreg_acc": accuracy_score(yr_te, p_real),
        "logreg_recall": recall_score(yr_te, p_real, zero_division=0),
        "logreg_ROC_AUC": roc_auc_score(yr_te, s_real),
        "logreg_AP": average_precision_score(yr_te, s_real),
    }


def main() -> None:
    # Step 6 baseline weights=[0.95, 0.05] vs exercise weights=[0.99, 0.01]
    rows = [
        evaluate([0.95, 0.05], "Step 6 (≈5% positive)"),
        evaluate([0.99, 0.01], "Exercise (≈1% positive)"),
    ]
    tab = pd.DataFrame(rows)
    print("=== Task 5: Imbalance weights [0.95,0.05] vs [0.99,0.01] ===")
    print(tab.round(3).to_string(index=False))

    a, b = rows[0], rows[1]
    print("\nChanges when positives become rarer (~1%):")
    print(
        f"  positive share     {a['positive_share']:.3f} -> {b['positive_share']:.3f}"
    )
    print(f"  always-neg accuracy {a['always_neg_acc']:.3f} -> {b['always_neg_acc']:.3f}")
    print(f"  logreg accuracy     {a['logreg_acc']:.3f} -> {b['logreg_acc']:.3f}")
    print(f"  logreg recall       {a['logreg_recall']:.3f} -> {b['logreg_recall']:.3f}")
    print(f"  logreg ROC-AUC      {a['logreg_ROC_AUC']:.3f} -> {b['logreg_ROC_AUC']:.3f}")
    print(f"  logreg avg precision {a['logreg_AP']:.3f} -> {b['logreg_AP']:.3f}")
    print(
        "\nComment: Accuracy of the always-negative baseline rises (easier to look "
        "good). Logistic accuracy can stay high while recall and especially average "
        "precision fall — the accuracy paradox gets worse. ROC-AUC often stays "
        "optimistic; average precision shows the ranking pain of rare positives."
    )


if __name__ == "__main__":
    main()
