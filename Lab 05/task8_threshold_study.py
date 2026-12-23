"""
Lab 5 Task 8 — Threshold study:
Repeat Part H with |r| thresholds 0.80, 0.90, 0.95, 0.99.
Tabulate features kept + CV accuracy; plot accuracy vs #features.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT_DIR, configure_plots, load_breast_df


def drop_by_corr(features: list[str], corr: pd.DataFrame, threshold: float) -> list[str]:
    """Drop later column of each pair with |r| > threshold (Part H rule)."""
    absc = corr.abs().where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    drop = [c for c in absc.columns if (absc[c] > threshold).any()]
    return [c for c in features if c not in drop], drop


def cv_acc(df: pd.DataFrame, cols: list[str], y, cv) -> tuple[float, float]:
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    scores = cross_val_score(pipe, df[cols], y, cv=cv)
    return float(scores.mean()), float(scores.std())


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, features = load_breast_df()
    corr = df[features].corr()
    y = df["malignant"]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    thresholds = [0.80, 0.90, 0.95, 0.99]
    rows = []

    # baseline: all features
    m_all, s_all = cv_acc(df, features, y, cv)
    rows.append(
        {
            "threshold": "none (all 30)",
            "features_kept": 30,
            "features_dropped": 0,
            "cv_mean": m_all,
            "cv_std": s_all,
        }
    )

    print("=== Task 8: Correlation-threshold study (Part H) ===")
    for thr in thresholds:
        kept, dropped = drop_by_corr(features, corr, thr)
        m, s = cv_acc(df, kept, y, cv)
        rows.append(
            {
                "threshold": f"|r| > {thr:.2f}",
                "features_kept": len(kept),
                "features_dropped": len(dropped),
                "cv_mean": m,
                "cv_std": s,
            }
        )
        print(f"\nThreshold {thr:.2f}: dropped {len(dropped)} → kept {len(kept)}")
        print("  Dropped:", dropped)
        print(f"  CV accuracy = {m:.3f} +/- {s:.3f}")

    tab = pd.DataFrame(rows)
    tab[["cv_mean", "cv_std"]] = tab[["cv_mean", "cv_std"]].round(3)
    print("\nSummary table:\n", tab.to_string(index=False))
    print(f"Majority-class baseline = {1 - y.mean():.3f}")

    # Plot accuracy vs number of features (threshold runs + all-30)
    plot_df = tab.copy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        plot_df["features_kept"],
        plot_df["cv_mean"],
        yerr=plot_df["cv_std"],
        fmt="o-",
        color="#0072B2",
        ecolor="#6b7a8c",
        capsize=4,
        lw=1.5,
    )
    for _, r in plot_df.iterrows():
        ax.annotate(
            str(r["threshold"]),
            (r["features_kept"], r["cv_mean"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.axhline(1 - y.mean(), color="#D55E00", ls="--", lw=1, label="majority baseline")
    ax.set_xlabel("Number of features kept")
    ax.set_ylabel("CV accuracy (mean ± std)")
    ax.set_title("Task 8: Accuracy vs features kept at different |r| thresholds")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task8_threshold_study.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
