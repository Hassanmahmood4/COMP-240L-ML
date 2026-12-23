"""
Lab 9 Task 3:
Cut the Ward dendrogram into 2 and into 4 clusters and compute the silhouette
and ARI of each.
"""

from __future__ import annotations

import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import load_iris_data


def main() -> None:
    _, _, Xs, true = load_iris_data()
    Z = linkage(Xs, method="ward")

    rows = []
    for n in [2, 3, 4]:
        labels = fcluster(Z, t=n, criterion="maxclust") - 1
        rows.append(
            {
                "n_clusters": n,
                "sizes": str(pd.Series(labels).value_counts().sort_index().tolist()),
                "silhouette": silhouette_score(Xs, labels),
                "ARI": adjusted_rand_score(true, labels),
            }
        )

    tab = pd.DataFrame(rows)
    print("=== Task 3: Ward dendrogram cuts (2, 3 reference, 4) ===")
    print(tab.round(3).to_string(index=False))
    print(
        "\nComment: Cutting into 2 clusters often raises the silhouette because "
        "setosa is cleanly split from the rest. Cutting into 4 over-splits the "
        "overlapping versicolor/virginica cloud and usually lowers ARI against "
        "the three species."
    )


if __name__ == "__main__":
    main()
