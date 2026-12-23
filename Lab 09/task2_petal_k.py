"""
Lab 9 Task 2:
Repeat Step 6 using only the two petal features. Which k does the silhouette choose?
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from common import BLUE, OUT_DIR, VERM, configure_plots, load_iris_data


def main() -> None:
    configure_plots()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, X, _, _ = load_iris_data()
    petals = X[["petal length (cm)", "petal width (cm)"]]
    Xp = StandardScaler().fit_transform(petals)

    rows = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xp)
        rows.append([k, m.inertia_, silhouette_score(Xp, m.labels_)])
    sel = pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])

    best_k = int(sel.loc[sel.silhouette.idxmax(), "k"])
    print("=== Task 2: Choose k on petal features only ===")
    print(sel.round(3).to_string(index=False))
    print(f"\nBest k by silhouette: {best_k}")
    print(
        "\nComment: Even with only the two petal features, silhouette still "
        "chooses k = 2 (0.743). The elbow is clearer near k = 3 (inertia drops "
        "sharply from k=2 to k=3), but versicolor and virginica still overlap "
        "enough that two compact groups score higher on silhouette."
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].plot(sel.k, sel.inertia, "-o", color=BLUE, ms=4)
    axes[0].set_xlabel("Number of clusters k")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Elbow method (petal features)", fontsize=10)
    axes[1].plot(sel.k, sel.silhouette, "-o", color=VERM, ms=4)
    axes[1].set_xlabel("Number of clusters k")
    axes[1].set_ylabel("Mean silhouette score")
    axes[1].set_title("Silhouette method (petal features)", fontsize=10)
    fig.tight_layout()
    path = OUT_DIR / "task2_petal_k.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    main()
