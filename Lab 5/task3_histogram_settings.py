"""
Lab 5 Task 3 — Histogram settings:
mean texture with 5 / 20 / 60 bins, and KDE bw_adjust=0.5 and 2.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from common import OUT_DIR, configure_plots, load_breast_df


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, _ = load_breast_df()
    col = "mean texture"

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for ax, bins in zip(axes[0], [5, 20, 60]):
        sns.histplot(df[col], bins=bins, ax=ax, color="#6b7a8c", edgecolor="white")
        ax.set_title(f"bins = {bins}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for ax, bw in zip(axes[1], [0.5, 1.0, 2.0]):
        sns.histplot(
            df[col],
            bins=30,
            kde=True,
            kde_kws={"bw_adjust": bw},
            ax=ax,
            color="#6b7a8c",
            edgecolor="white",
            alpha=0.45,
        )
        ax.set_title(f"KDE bw_adjust = {bw}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    fig.suptitle("Task 3: Histogram / KDE settings for mean texture", y=1.02)
    fig.tight_layout()
    path = OUT_DIR / "task3_histogram_settings.png"
    fig.savefig(path)
    plt.close(fig)

    print("=== Task 3: Histogram settings (mean texture) ===")
    print(
        "Bins: 5 is too coarse (hides shape); 60 is noisy (random spikes); "
        "20 is a sensible middle ground for reporting."
    )
    print(
        "KDE: bw_adjust=0.5 is wiggly/overfit; bw_adjust=2 is oversmoothed; "
        "bw_adjust≈1 (default) is what I would report alongside ~20 bins."
    )
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
