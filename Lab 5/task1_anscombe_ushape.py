"""
Lab 5 Task 1 — Anscombe by yourself:
Invent 11 (x, y) points whose Pearson correlation is about 0.8 but whose
scatter plot shows a clear U-shape. Report Pearson and Spearman and explain.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import OUT_DIR, configure_plots


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Asymmetric U: short descending left arm, long rising right arm → Pearson ≈ 0.8
    # while the scatter still shows a clear valley (non-linear).
    x = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    y = np.array([6.0, 3.5, 2.0, 1.0, 1.5, 3.0, 5.5, 9.0, 14.0, 20.0, 28.0])

    pearson = float(np.corrcoef(x, y)[0, 1])
    spearman = float(stats.spearmanr(x, y).statistic)

    print("=== Task 1: Invented U-shaped points (n=11) ===")
    print("x:", x.tolist())
    print("y:", y.tolist())
    print(f"Pearson  r = {pearson:.3f}")
    print(f"Spearman ρ = {spearman:.3f}")
    print(
        "\nExplanation: Pearson only measures linear association. The points form a "
        "U (high → low → high), so a straight line is a poor summary of the shape, "
        "yet the long rising right arm still yields Pearson ≈ 0.8. Spearman uses "
        "ranks and is hurt by the descending left arm (not monotonic overall), so "
        "ρ is lower here. A high Pearson with a curved / U-shaped scatter is a "
        "warning that the relationship is not linear — always plot."
    )

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(x, y, s=60, color="#4d4d4d", zorder=3)
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 0.5, x.max() + 0.5, 100)
    ax.plot(xs, m * xs + b, color="#222222", lw=1.5, label=f"OLS fit (r={pearson:.2f})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Task 1: U-shaped scatter with Pearson ≈ 0.8")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task1_ushape.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
