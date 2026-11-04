"""
Lab 5 Task 2 — Matplotlib layout:
2×3 grid with sharey=True, six features, titles/labels, save PNG (300 dpi) and PDF.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import (
    BENIGN,
    MALIGNANT,
    ORDER,
    OUT_DIR,
    PALETTE,
    configure_plots,
    load_breast_df,
)


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, _ = load_breast_df()

    features = [
        "mean radius",
        "mean texture",
        "mean smoothness",
        "mean concave points",
        "worst area",
        "area error",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    for ax, feat in zip(axes.ravel(), features):
        for cls in ORDER:
            vals = df.loc[df["diagnosis"] == cls, feat]
            ax.hist(vals, bins=20, density=True, alpha=0.55, color=PALETTE[cls], label=cls)
        ax.set_title(feat)
        ax.set_xlabel(feat)
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    fig.legend(
        handles=[
            Patch(color=BENIGN, label="benign"),
            Patch(color=MALIGNANT, label="malignant"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle("Task 2: Six features by diagnosis (shared y-scale)", y=1.04)
    fig.tight_layout()

    png = OUT_DIR / "task2_feature_grid.png"
    pdf = OUT_DIR / "task2_feature_grid.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)

    print("=== Task 2: Matplotlib 2×3 layout ===")
    print("Features:", ", ".join(features))
    print(f"Saved {png.name} (300 dpi) and {pdf.name}")


if __name__ == "__main__":
    main()
