"""
Lab 9 Task 6:
Try DBSCAN on scaled Iris with eps between 0.3 and 1.0 and report how many
clusters and noise points appear.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

from common import OUT_DIR, configure_plots, load_iris_data


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, Xs, true = load_iris_data()

    rows = []
    for eps in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        labels = DBSCAN(eps=eps, min_samples=5).fit_predict(Xs)
        n_noise = int((labels == -1).sum())
        n_clusters = len(set(labels) - {-1})
        ari = adjusted_rand_score(true, labels)
        rows.append(
            {
                "eps": eps,
                "n_clusters": n_clusters,
                "noise_points": n_noise,
                "ARI": ari,
            }
        )

    tab = pd.DataFrame(rows)
    print("=== Task 6: DBSCAN on scaled Iris (min_samples=5) ===")
    print(tab.round(3).to_string(index=False))
    print(
        "\nComment: Small eps treats many flowers as noise and can split Iris "
        "into more than three dense pockets. As eps grows, noise shrinks and "
        "clusters merge — often ending as one or two large groups. DBSCAN does "
        "not take k, so the count of clusters and noise points is the main output."
    )

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(tab.eps, tab.n_clusters, "-o", color="#0072B2", label="clusters")
    ax.plot(tab.eps, tab.noise_points, "-o", color="#D55E00", label="noise points")
    ax.set_xlabel("eps")
    ax.set_ylabel("Count")
    ax.set_title("Task 6: DBSCAN clusters and noise vs eps")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "task6_dbscan_iris.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
