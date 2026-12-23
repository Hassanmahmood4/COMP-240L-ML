"""
Lab 10 Task 2:
Remove StandardScaler before PCA in Step 3.
How much variance does PC1 explain now, and why?
"""

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from common import load_split


def main():
    X_train, _, _, _ = load_split()
    X_scaled = StandardScaler().fit_transform(X_train)
    scaled_pc1 = PCA().fit(X_scaled).explained_variance_ratio_[0]
    pca = PCA().fit(X_train)  # no scaling
    pc1 = pca.explained_variance_ratio_[0]
    top = X_train.var().sort_values(ascending=False).head(3)

    print("=== Task 2: PCA without scaling ===")
    print(f"PC1 explained variance (scaled, Step 3): {scaled_pc1:.3f}")
    print(f"PC1 explained variance (unscaled): {pc1:.3f}")
    print("Largest feature variances:")
    print(top.round(1).to_string())
    print("\nWhy: without scaling, huge-variance features (especially area)")
    print("dominate PCA, so PC1 is almost that one column. After scaling,")
    print("every feature has variance 1 and PC1 mixes correlated measurements.")


if __name__ == "__main__":
    main()
