"""
Lab 5 Task 6 — Spearman matrix:
Pairs where |Spearman − Pearson| > 0.1; reason the three largest gaps.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from common import BENIGN, MALIGNANT, OUT_DIR, configure_plots, load_breast_df


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, features = load_breast_df()

    pearson = df[features].corr(method="pearson")
    spearman = df[features].corr(method="spearman")

    # Upper triangle pairs only
    mask = np.triu(np.ones(pearson.shape, dtype=bool), k=1)
    rows = []
    for i, j in zip(*np.where(mask)):
        f1, f2 = features[i], features[j]
        r = float(pearson.iloc[i, j])
        rho = float(spearman.iloc[i, j])
        diff = abs(rho - r)
        if diff > 0.1:
            rows.append(
                {
                    "feature_1": f1,
                    "feature_2": f2,
                    "pearson": r,
                    "spearman": rho,
                    "abs_diff": diff,
                }
            )

    tab = pd.DataFrame(rows).sort_values("abs_diff", ascending=False).reset_index(drop=True)
    print("=== Task 6: Spearman vs Pearson gaps ===")
    print(f"Pairs with |Spearman − Pearson| > 0.1: {len(tab)} of 435")
    print("\nAll such pairs:\n", tab.round(3).to_string(index=False))

    top3 = tab.head(3)
    print("\nThree largest differences:")
    for _, row in top3.iterrows():
        print(
            f"  {row['feature_1']} vs {row['feature_2']}: "
            f"Pearson={row['pearson']:.3f}, Spearman={row['spearman']:.3f}, "
            f"|Δ|={row['abs_diff']:.3f}"
        )
    print(
        "\nSuggested reasons for the largest gaps:\n"
        "1) Non-linear but monotonic links (curve / saturation) raise Spearman "
        "relative to Pearson.\n"
        "2) A few extreme outliers inflate (or deflate) Pearson while ranks stay stable.\n"
        "3) Right-skewed size/error features stretch linear association; ranks "
        "down-weight the long tail."
    )

    # Heatmap of Spearman for the 10 mean features (readable panel)
    mean_cols = [c for c in features if c.startswith("mean ")]
    div = LinearSegmentedColormap.from_list("div", [BENIGN, "#f2f2f2", MALIGNANT])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    cm = spearman.loc[mean_cols, mean_cols]
    tri = np.triu(np.ones_like(cm, dtype=bool), k=1)
    sns.heatmap(
        cm,
        mask=tri,
        cmap=div,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.5,
        linecolor="white",
        ax=axes[0],
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
    )
    axes[0].set_title("Spearman: 10 'mean' features")
    axes[0].set_xticklabels([c.replace("mean ", "") for c in mean_cols], rotation=45, ha="right")
    axes[0].set_yticklabels([c.replace("mean ", "") for c in mean_cols], rotation=0)
    axes[0].grid(False)

    show = tab.head(12).iloc[::-1]
    axes[1].barh(
        show["feature_1"] + " / " + show["feature_2"],
        show["abs_diff"],
        color="#6b7a8c",
        height=0.6,
    )
    axes[1].axvline(0.1, color="#D55E00", ls="--", lw=1)
    axes[1].set_xlabel("|Spearman − Pearson|")
    axes[1].set_title("Largest correlation gaps")
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    path = OUT_DIR / "task6_spearman_gaps.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
