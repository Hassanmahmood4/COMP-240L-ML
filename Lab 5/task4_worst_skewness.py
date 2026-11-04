"""
Lab 5 Task 4 — Other features:
Skewness analysis for “worst” features only. Apply np.log1p and
PowerTransformer to the three most skewed; compare skewness after each.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from common import OUT_DIR, configure_plots, load_breast_df


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, features = load_breast_df()

    worst = [c for c in features if c.startswith("worst ")]
    skew = df[worst].skew().sort_values(ascending=False)

    print("=== Task 4: Skewness of 'worst' features ===")
    print(f"Features: {len(worst)}")
    print(f"With |skew| > 1: {int((skew.abs() > 1).sum())} of {len(worst)}")
    print("\nSkewness (descending):\n", skew.round(3).to_string())

    top3 = list(skew.head(3).index)
    print("\nThree most skewed:", top3)

    rows = []
    for col in top3:
        raw = df[col].astype(float)
        logv = np.log1p(raw)
        # Yeo–Johnson handles any real values; all worst features are positive here.
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        ptv = pt.fit_transform(raw.to_frame()).ravel()
        rows.append(
            {
                "feature": col,
                "skew_raw": raw.skew(),
                "skew_log1p": pd.Series(logv).skew(),
                "skew_power": pd.Series(ptv).skew(),
            }
        )
    tab = pd.DataFrame(rows).round(3)
    print("\nSkewness after transforms:\n", tab.to_string(index=False))
    print(
        "\nComment: log1p cuts right-skew for positive size-like features; "
        "PowerTransformer (Yeo–Johnson) usually reduces skew further by "
        "estimating an optimal power. Prefer the transform that brings |skew| "
        "closest to 0 before linear / distance-based models."
    )

    fig, axes = plt.subplots(len(top3), 3, figsize=(11, 3.2 * len(top3)))
    for i, col in enumerate(top3):
        raw = df[col].astype(float)
        logv = np.log1p(raw)
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        ptv = pt.fit_transform(raw.to_frame()).ravel()
        for ax, data, title in [
            (axes[i, 0], raw, f"{col}\nraw (skew={raw.skew():.2f})"),
            (axes[i, 1], logv, f"log1p (skew={pd.Series(logv).skew():.2f})"),
            (axes[i, 2], ptv, f"PowerTransformer (skew={pd.Series(ptv).skew():.2f})"),
        ]:
            ax.hist(data, bins=30, color="#6b7a8c", edgecolor="white")
            ax.set_title(title, fontsize=9)
    fig.suptitle("Task 4: Worst-feature skewness — raw vs transforms", y=1.01)
    fig.tight_layout()
    path = OUT_DIR / "task4_worst_skewness.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
