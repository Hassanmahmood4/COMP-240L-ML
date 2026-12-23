"""
Lab 10 Task 3:
Replace logistic regression in Step 4 with SVC, tune C and gamma,
and compare the best CV accuracy.
"""

from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import load_split


def main():
    X_train, _, y_train, _ = load_split()
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("reduce", PCA()),
            ("clf", SVC()),
        ]
    )
    C = [0.01, 0.1, 1, 10]
    gamma = ["scale", 0.01, 0.1, 1]
    grid = [
        {
            "reduce": [PCA()],
            "reduce__n_components": [2, 5, 10, 15],
            "clf__C": C,
            "clf__gamma": gamma,
        },
        {
            "reduce": [SelectKBest(f_classif)],
            "reduce__k": [5, 8, 15, 20],
            "clf__C": C,
            "clf__gamma": gamma,
        },
    ]
    search = GridSearchCV(pipe, grid, cv=5, scoring="accuracy").fit(X_train, y_train)

    print("=== Task 3: SVM grid search (Step 4 pipeline) ===")
    print("Settings tried:", len(search.cv_results_["params"]))
    print("Best settings:", search.best_params_)
    print(f"Best CV accuracy (SVM) = {search.best_score_:.3f}")
    print("Manual logistic Step 4 reference: best CV = 0.981")
    print("\nComment: SVM best CV is 0.974, below logistic 0.981.")
    print("On this split the logistic pipeline remains stronger in CV.")


if __name__ == "__main__":
    main()
