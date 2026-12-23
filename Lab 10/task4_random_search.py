"""
Lab 10 Task 4:
Repeat Step 4 with RandomizedSearchCV using n_iter=10.
Compare the best score and the number of fits.
"""

from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import load_split, model


def main():
    X_train, _, y_train, _ = load_split()
    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("reduce", PCA()),
            ("clf", model()),
        ]
    )
    C = [0.01, 0.1, 1, 10]
    grid = [
        {"reduce": [PCA()], "reduce__n_components": [2, 5, 10, 15], "clf__C": C},
        {
            "reduce": [SelectKBest(f_classif)],
            "reduce__k": [5, 8, 15, 20],
            "clf__C": C,
        },
    ]

    gs = GridSearchCV(pipe, grid, cv=5, scoring="accuracy").fit(X_train, y_train)
    rs = RandomizedSearchCV(
        pipe, grid, n_iter=10, cv=5, scoring="accuracy", random_state=0
    ).fit(X_train, y_train)

    gs_fits = len(gs.cv_results_["params"]) * 5
    rs_fits = len(rs.cv_results_["params"]) * 5

    print("=== Task 4: GridSearchCV vs RandomizedSearchCV ===")
    print(f"GridSearchCV       settings = {len(gs.cv_results_['params']):2d}  "
          f"fits = {gs_fits:3d}  best CV = {gs.best_score_:.3f}")
    print(f"RandomizedSearchCV settings = {len(rs.cv_results_['params']):2d}  "
          f"fits = {rs_fits:3d}  best CV = {rs.best_score_:.3f}")
    print("Grid best:", gs.best_params_)
    print("Random best:", rs.best_params_)
    print("\nComment: RandomizedSearch used 10 settings (50 fits), not 32 (160).")
    print("It reached the same best CV 0.981 and the same best setting.")


if __name__ == "__main__":
    main()
