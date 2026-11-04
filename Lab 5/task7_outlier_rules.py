"""
Lab 5 Task 7 — Outlier rules:
IQR 1.5 / 3.0, z-score, robust z (median/MAD); then 1.5×IQR after log1p.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import OUT_DIR, configure_plots, load_breast_df


def iqr_flags(frame: pd.DataFrame, k: float) -> pd.DataFrame:
    q1, q3 = frame.quantile(0.25), frame.quantile(0.75)
    iqr = q3 - q1
    return (frame < q1 - k * iqr) | (frame > q3 + k * iqr)


def z_flags(frame: pd.DataFrame, thresh: float = 3.0) -> pd.DataFrame:
    z = frame.apply(lambda s: np.abs(stats.zscore(s, nan_policy="omit")))
    return z > thresh


def robust_z_flags(frame: pd.DataFrame, thresh: float = 3.5) -> pd.DataFrame:
    """Modified z-score using median and MAD (Iglewicz & Hoaglin)."""
    med = frame.median()
    mad = (frame - med).abs().median()
    # avoid division by zero on constant columns
    mad = mad.replace(0, np.nan)
    mz = 0.6745 * (frame - med) / mad
    return mz.abs() > thresh


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, features = load_breast_df()
    X = df[features]

    rules = {
        "IQR 1.5": iqr_flags(X, 1.5),
        "IQR 3.0": iqr_flags(X, 3.0),
        "|z| > 3": z_flags(X, 3.0),
        "robust |z| > 3.5": robust_z_flags(X, 3.5),
        "IQR 1.5 after log1p": iqr_flags(np.log1p(X), 1.5),
    }

    per_feature = pd.DataFrame({name: flag.sum() for name, flag in rules.items()})
    totals = per_feature.sum().rename("total_flags").to_frame()
    totals["rows_flagged"] = [int(flag.any(axis=1).sum()) for flag in rules.values()]
    totals["features_with_any"] = [(flag.sum() > 0).sum() for flag in rules.values()]

    print("=== Task 7: Outlier rule comparison ===")
    print("\nTotals across all 30 features:\n", totals.to_string())
    print("\nPer-feature counts (top 8 by IQR 1.5):\n")
    top = per_feature.sort_values("IQR 1.5", ascending=False).head(8)
    print(top.to_string())
    print(
        "\nComment: 1.5×IQR flags many points on right-skewed features; 3.0×IQR is "
        "stricter. Classical |z|>3 assumes near-normality and under-counts on skewed "
        "columns. The MAD-based robust z resists the outliers it seeks. After log1p, "
        "1.5×IQR counts usually drop because the long right tail is compressed — "
        "another reason to transform before outlier screening on size/error features."
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    totals["total_flags"].plot(kind="bar", ax=axes[0], color="#6b7a8c", rot=25)
    axes[0].set_ylabel("Total outlier flags (cell-level)")
    axes[0].set_title("Total flags by rule")
    axes[0].grid(axis="x", visible=False)

    show = per_feature.sort_values("IQR 1.5", ascending=False).head(10)
    show.plot(kind="barh", ax=axes[1], width=0.8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Outlier count")
    axes[1].set_title("Top features — counts by rule")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = OUT_DIR / "task7_outlier_rules.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
