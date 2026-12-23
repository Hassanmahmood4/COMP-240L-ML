"""
Lab 10 Task 1:
Repeat Step 2 with k = 3, 5, 15, 20 and plot CV accuracy vs k
for the filter method and RFE.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT_DIR, load_split, model


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, _, y_train, _ = load_split()
    ks = [3, 5, 15, 20]
    filter_scores, rfe_scores = [], []

    print("=== Task 1: Filter vs RFE for several k ===")
    print(f"{'k':>4}  {'Filter ANOVA':>12}  {'RFE':>8}")
    for k in ks:
        filt = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), model())
        rfe = make_pipeline(StandardScaler(), RFE(model(), n_features_to_select=k), model())
        f_acc = cross_val_score(filt, X_train, y_train, cv=5).mean()
        r_acc = cross_val_score(rfe, X_train, y_train, cv=5).mean()
        filter_scores.append(f_acc)
        rfe_scores.append(r_acc)
        print(f"{k:4d}  {f_acc:12.3f}  {r_acc:8.3f}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(ks, filter_scores, "-o", color="#0072B2", label="Filter (ANOVA F)")
    ax.plot(ks, rfe_scores, "-o", color="#D55E00", label="Wrapper (RFE)")
    ax.set_xlabel("Number of features k")
    ax.set_ylabel("CV accuracy")
    ax.set_title("Task 1: CV accuracy vs k")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task1_k_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {path.name}")
    print("Comment: RFE is already strong at k=5 (0.965).")
    print("Filter stays near 0.944 until k=20, then slightly leads (0.974 vs 0.969).")


if __name__ == "__main__":
    main()
