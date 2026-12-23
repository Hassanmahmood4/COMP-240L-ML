"""
Lab 9 Task 1:
Run K-Means on the unscaled Iris data and compare the ARI and silhouette
with the scaled run.
"""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import load_iris_data


def main() -> None:
    _, X, Xs, true = load_iris_data()

    raw_labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(X.values)
    scaled_labels = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xs)

    tab = pd.DataFrame(
        [
            {
                "run": "unscaled Iris",
                "ARI": adjusted_rand_score(true, raw_labels),
                "silhouette": silhouette_score(X.values, raw_labels),
            },
            {
                "run": "scaled Iris",
                "ARI": adjusted_rand_score(true, scaled_labels),
                "silhouette": silhouette_score(Xs, scaled_labels),
            },
        ]
    )

    print("=== Task 1: K-Means k=3 on unscaled vs scaled Iris ===")
    print(tab.round(3).to_string(index=False))
    print(
        "\nComment: Scaling changes the partition because Iris features have "
        "different spreads (petal length ~1.8 vs sepal width ~0.4). ARI against "
        "species is the fair comparison with the true labels. Silhouette values "
        "from scaled and unscaled spaces are measured in different metrics, so "
        "they should not be compared directly with each other."
    )


if __name__ == "__main__":
    main()
