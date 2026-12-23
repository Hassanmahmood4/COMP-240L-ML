"""
Lab 9 Task 5:
In Step 14 change the standard deviation of the generated groups from 7 to 15.
How do the best k and the silhouette change?
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import COLORS, OUT_DIR, configure_plots


SEG = [
    ("budget", 25, 25, 60),
    ("saver", 85, 20, 50),
    ("spender", 25, 80, 50),
    ("premium", 85, 82, 60),
    ("average", 55, 50, 80),
]


def generate_customers(sd: float, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "income_k": rng.normal(i, sd, n),
                    "spending_score": rng.normal(s, sd, n),
                }
            )
            for _, i, s, n in SEG
        ],
        ignore_index=True,
    ).clip(lower=1)


def choose_k(cust: pd.DataFrame):
    Xc = StandardScaler().fit_transform(cust[["income_k", "spending_score"]])
    scores = {
        k: silhouette_score(Xc, KMeans(k, n_init=10, random_state=0).fit_predict(Xc))
        for k in range(2, 9)
    }
    best_k = max(scores, key=scores.get)
    return Xc, scores, best_k


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    results = {}
    for ax, sd in zip(axes, [7, 15]):
        cust = generate_customers(sd)
        Xc, scores, best_k = choose_k(cust)
        results[sd] = (scores, best_k)
        labels = KMeans(best_k, n_init=10, random_state=0).fit_predict(Xc)
        cust = cust.copy()
        cust["cluster"] = labels
        for k in range(best_k):
            s_ = cust[cust.cluster == k]
            ax.scatter(
                s_.income_k, s_.spending_score, s=16, color=COLORS[k], label=f"c{k}"
            )
        ax.set_title(f"sd = {sd}  →  best k = {best_k}", fontsize=10)
        ax.set_xlabel("Income (k)")
        ax.set_ylabel("Spending score")
        ax.legend(fontsize=7, ncol=2, frameon=False)

    scores7, k7 = results[7]
    scores15, k15 = results[15]
    print("=== Task 5: Customer groups with sd=7 vs sd=15 ===")
    print("Silhouette by k (sd=7):")
    print({k: round(v, 3) for k, v in scores7.items()})
    print("Silhouette by k (sd=15):")
    print({k: round(v, 3) for k, v in scores15.items()})
    print(f"\nBest k: {k7} (sd=7)  →  {k15} (sd=15)")
    print(
        f"Best silhouette: {scores7[k7]:.3f} (sd=7)  →  {scores15[k15]:.3f} (sd=15)"
    )
    print(
        "\nComment: Wider spread (sd=15) makes the five constructed groups overlap. "
        "The best k stayed 5, but the silhouette fell from 0.690 to 0.430, so "
        "the segments are still found yet much less compact and separated."
    )

    fig.tight_layout()
    path = OUT_DIR / "task5_customer_spread.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
