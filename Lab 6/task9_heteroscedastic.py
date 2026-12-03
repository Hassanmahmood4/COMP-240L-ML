"""
Lab 6 Task 9 — Heteroscedastic data:
Noise SD grows with x; fit a line; show funnel residual plot; suggest remedies.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

from common import DATA, FIT, GREY, OUT_DIR, configure_plots


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    n = 250
    x = np.sort(rng.uniform(1, 10, n))
    # True mean line + noise whose SD grows with x (heteroscedasticity)
    y = 2.0 + 1.5 * x + rng.normal(0, 0.4 * x, n)

    model = LinearRegression().fit(x.reshape(-1, 1), y)
    fitted = model.predict(x.reshape(-1, 1))
    resid = y - fitted

    print("=== Task 9: Heteroscedastic noise ===")
    print(f"Fitted line: intercept = {model.intercept_:.3f}, slope = {model.coef_[0]:.3f}")
    print("Noise model: ε ~ N(0, (0.4·x)²)  → spread grows with x (funnel).")
    print(
        "\nRemedies:\n"
        "1) Transform y (e.g. log(y) if y > 0) so relative errors become closer to "
        "constant variance, then back-transform predictions carefully.\n"
        "2) Weighted least squares: give less weight to high-variance points "
        "(weights ∝ 1/x² or estimated variances), or use a model that explicitly "
        "allows variance to depend on x."
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(x, y, s=16, color=DATA, alpha=0.7, zorder=3)
    xs = np.linspace(x.min(), x.max(), 100)
    axes[0].plot(xs, model.predict(xs.reshape(-1, 1)), color=FIT, lw=2)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Data + OLS fit (noise grows with x)")

    axes[1].scatter(fitted, resid, s=16, color=DATA, alpha=0.7)
    axes[1].axhline(0, color=FIT, lw=1.5)
    axes[1].set_xlabel("Fitted value")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Funnel-shaped residual plot")
    fig.tight_layout()
    path = OUT_DIR / "task9_heteroscedastic.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
