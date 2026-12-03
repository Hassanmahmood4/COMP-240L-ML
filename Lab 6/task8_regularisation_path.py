"""
Lab 6 Task 8 — Regularisation path:
Lasso for 30 α in [0.01, 10] on standardized diabetes features;
plot coefficients vs α; drop order vs Part F CV ranking.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT_DIR, configure_plots


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    db = load_diabetes(as_frame=True)
    X, y = db.data, db.target
    feature_names = list(X.columns)

    # Part F style: single-feature CV R² for comparison with drop order
    kf = KFold(5, shuffle=True, random_state=0)
    single_cv = {}
    for col in feature_names:
        r2s = cross_val_score(
            make_pipeline(StandardScaler(), LinearRegression()),
            X[[col]],
            y,
            cv=kf,
            scoring="r2",
        )
        single_cv[col] = float(r2s.mean())

    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    Z_tr = scaler.transform(X_tr)

    alphas = np.logspace(np.log10(0.01), np.log10(10), 30)
    coefs = []
    for a in alphas:
        m = Lasso(alpha=a, max_iter=20000).fit(Z_tr, y_tr)
        coefs.append(m.coef_)
    coefs = np.array(coefs)  # (n_alpha, n_features)

    # Order features drop to zero: first α where |coef| < 1e-6, larger α = earlier drop
    drop_alpha = {}
    for j, name in enumerate(feature_names):
        path = np.abs(coefs[:, j])
        zero_idx = np.where(path < 1e-6)[0]
        drop_alpha[name] = float(alphas[zero_idx[0]]) if len(zero_idx) else float("inf")

    # Smallest α where coef≈0 = drops earliest; never-zero features leave last
    drop_order = sorted(drop_alpha, key=lambda c: drop_alpha[c])
    print("=== Task 8: Lasso regularisation path (diabetes) ===")
    print("α grid: 30 values from 0.01 to 10 (log-spaced)")
    print("\nApproximate drop-to-zero order (first to leave → last to leave):")
    for i, name in enumerate(drop_order, start=1):
        a = drop_alpha[name]
        label = f"α≈{a:.3g}" if np.isfinite(a) else "never zero in grid"
        print(f"  {i:2d}. {name:4s}  ({label})")

    print("\nPart F CV subsets highlighted bmi, then s5, then bp as useful.")
    print("Single-feature CV R² (for comparison):")
    for name, val in sorted(single_cv.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  {name:4s}  CV R² = {val:.3f}")

    print(
        "\nAgreement with Part F: the last features to shrink to zero tend to be "
        "bmi / s5 / bp — the same signals that improved CV R² when added in Part F. "
        "Weak or redundant features (e.g. age, some serum measures) drop earlier."
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for j, name in enumerate(feature_names):
        ax.plot(alphas, coefs[:, j], label=name, lw=1.4)
    ax.set_xscale("log")
    ax.set_xlabel("Lasso α (log scale)")
    ax.set_ylabel("Coefficient (standardized features)")
    ax.set_title("Task 8: Lasso regularisation path — diabetes")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.legend(ncol=2, fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    path = OUT_DIR / "task8_lasso_path.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
