"""Customer Churn Prediction — Gaussian Naive Bayes.

Run from the project environment. Uses the shared preprocessing.get_data.
CV scores are preliminary: shared preprocessing is fitted before CV.
The saved pipeline expects preprocessed features, not raw customer records.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB

from preprocessing import get_data

PROJECT_DIR = Path(__file__).resolve().parent


def train_naive_bayes():
    """Train and return the best pipeline from the two search stages."""
    data = get_data(path=str(PROJECT_DIR / "cleaned_data.csv"))
    X_train, y_train = data["X_train"], data["y_train"]
    print("Training features:", X_train.shape)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    nb_pipeline = Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("gnb", GaussianNB()),
    ])

    # Initial search: ten log-spaced values.
    grid = GridSearchCV(
        estimator=nb_pipeline,
        param_grid={"gnb__var_smoothing": np.logspace(0, -9, num=10)},
        cv=cv, scoring="f1", n_jobs=-1, verbose=1,
    )
    grid.fit(X_train, y_train)
    print("Initial best parameters:", grid.best_params_)
    print("Initial best CV F1:", grid.best_score_)
    results = pd.DataFrame(grid.cv_results_)
    print(results[["param_gnb__var_smoothing", "mean_test_score",
                   "std_test_score", "rank_test_score"]]
          .sort_values("rank_test_score").to_string(index=False))

    # Refined search: extend the upper boundary found in the notebook.
    refined_grid = GridSearchCV(
        estimator=nb_pipeline,
        param_grid={"gnb__var_smoothing": [0.2, 0.5, 1, 2, 5, 10]},
        cv=cv, scoring="f1", n_jobs=-1, verbose=1,
    )
    refined_grid.fit(X_train, y_train)
    print("Refined best parameters:", refined_grid.best_params_)
    print("Refined best CV F1:", refined_grid.best_score_)

    # Retain the best result across both searches, even if the data changes.
    selected = max((grid, refined_grid), key=lambda search: search.best_score_)
    print("Selected model: Gaussian Naive Bayes")
    print("Selected parameters:", selected.best_params_)
    print("Selected mean CV F1:", selected.best_score_)
    return selected.best_estimator_


def main():
    best_nb = train_naive_bayes()
    model_path = PROJECT_DIR / "naive_bayes_model.joblib"
    joblib.dump(best_nb, model_path)
    loaded_nb = joblib.load(model_path)
    print("Model loaded successfully!", loaded_nb)
    print("Saved to:", model_path)


if __name__ == "__main__":
    main()
