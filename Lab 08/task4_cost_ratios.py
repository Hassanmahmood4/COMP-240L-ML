"""
Lab 8 Task 4:
Change the FN:FP cost ratio in Step 10 to 2:1 and 50:1. How does the best threshold move?
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BLUE, GREY, OUT_DIR, VERM, configure_plots, default_models, load_cancer


def best_threshold(y_true, y_score, fn_cost: float, fp_cost: float = 1.0):
    ts = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in ts:
        fn = int(((y_score < t) & (y_true == 1)).sum())
        fp = int(((y_score >= t) & (y_true == 0)).sum())
        costs.append(fn_cost * fn + fp_cost * fp)
    i = int(np.argmin(costs))
    return float(ts[i]), int(costs[i]), costs


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, X_train, X_test, y_train, y_test = load_cancer(random_state=42)
    lr = default_models()["Logistic regression"].fit(X_train, y_train)
    y_score = lr.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    ratios = [2, 10, 50]  # include Step-10's 10:1 as reference
    rows = []
    cost_curves = {}
    ts = np.linspace(0.01, 0.99, 99)
    for r in ratios:
        t_best, total, costs = best_threshold(y_true, y_score, fn_cost=r)
        pred = (y_score >= t_best).astype(int)
        rows.append(
            {
                "FN:FP cost": f"{r}:1",
                "best_threshold": t_best,
                "total_cost": total,
                "FP": int(((pred == 1) & (y_true == 0)).sum()),
                "FN": int(((pred == 0) & (y_true == 1)).sum()),
            }
        )
        cost_curves[r] = costs

    tab = pd.DataFrame(rows)
    print("=== Task 4: Cost ratio vs cheapest threshold ===")
    print(tab.round(3).to_string(index=False))
    print(
        "\nHow the threshold moves: as missed cancers (FN) become more expensive "
        "relative to false alarms (FP), the optimal threshold falls — the model "
        "flags more patients (higher recall). At 2:1 the threshold is higher; at "
        "50:1 it drops toward near-zero so almost no FN remain."
    )

    fig, ax = plt.subplots(figsize=(6, 3.8))
    colors = {2: GREY, 10: BLUE, 50: VERM}
    for r, costs in cost_curves.items():
        ax.plot(ts, costs, color=colors[r], lw=1.8, label=f"FN cost ×{r}")
        t_best = tab.loc[tab["FN:FP cost"] == f"{r}:1", "best_threshold"].iloc[0]
        ax.axvline(t_best, color=colors[r], ls="--", lw=1)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Total cost")
    ax.set_title("Task 4: Cost curves for different FN:FP ratios")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task4_cost_ratios.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
