"""
Lab 5 Task 5 — Show the points:
Box, violin, and strip plot of mean texture by diagnosis side by side.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from common import ORDER, OUT_DIR, PALETTE, configure_plots, load_breast_df


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, _ = load_breast_df()
    col = "mean texture"

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)

    sns.boxplot(
        data=df,
        x="diagnosis",
        y=col,
        order=ORDER,
        hue="diagnosis",
        palette=PALETTE,
        legend=False,
        ax=axes[0],
        width=0.55,
        fliersize=3,
    )
    axes[0].set_title("Box plot")

    sns.violinplot(
        data=df,
        x="diagnosis",
        y=col,
        order=ORDER,
        hue="diagnosis",
        palette=PALETTE,
        legend=False,
        ax=axes[1],
        inner="quart",
        cut=0,
    )
    axes[1].set_title("Violin plot")

    sns.stripplot(
        data=df,
        x="diagnosis",
        y=col,
        order=ORDER,
        hue="diagnosis",
        palette=PALETTE,
        legend=False,
        ax=axes[2],
        size=3,
        alpha=0.55,
        jitter=0.25,
    )
    axes[2].set_title("Strip plot")

    for ax in axes:
        ax.set_xlabel("")
        ax.set_ylabel(col if ax is axes[0] else "")

    fig.suptitle("Task 5: mean texture by diagnosis — box / violin / strip", y=1.02)
    fig.tight_layout()
    path = OUT_DIR / "task5_box_violin_strip.png"
    fig.savefig(path)
    plt.close(fig)

    print("=== Task 5: Box / violin / strip for mean texture ===")
    print(
        "Box plot: shows median, IQR and flagged outliers; hides the sample size "
        "and any multimodality inside the box."
    )
    print(
        "Violin plot: reveals the full density shape (peaks, shoulders) but can "
        "smooth away individual extremes and suggest mass where few points sit."
    )
    print(
        "Strip plot: shows every point (jittered), so you see clustering, gaps and "
        "overlap between classes; denser regions overplot and summaries are harder "
        "to read at a glance."
    )
    print(
        "Together: box for quick quartiles, violin for shape, strip to verify the "
        "raw points behind the summaries."
    )
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
