"""
Lab 9 Task 4:
Use AgglomerativeClustering with linkage='ward' on scaled Wine data and
compare its ARI with K-Means.
"""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import load_wine_data


def main() -> None:
    _, _, Xws, yw = load_wine_data()

    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Xws)
    ward = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xws)

    tab = pd.DataFrame(
        [
            {
                "method": "K-Means (scaled Wine)",
                "ARI": adjusted_rand_score(yw, km),
                "silhouette": silhouette_score(Xws, km),
            },
            {
                "method": "Ward agglomerative (scaled Wine)",
                "ARI": adjusted_rand_score(yw, ward),
                "silhouette": silhouette_score(Xws, ward),
            },
        ]
    )

    print("=== Task 4: Ward vs K-Means on scaled Wine ===")
    print(tab.round(3).to_string(index=False))
    winner = tab.loc[tab["ARI"].idxmax(), "method"]
    print(f"\nHigher ARI: {winner}")
    print(
        "Comment: After scaling, both methods recover the three wine cultivars "
        "well. Ward and K-Means often agree closely on compact, similar-sized "
        "clusters; a small ARI gap is typical."
    )


if __name__ == "__main__":
    main()
