"""Decision Tree contribution for the Customer Churn project.

Place this file beside preprocessing.py and cleaned_data.csv before running it.
The evaluation role can use the returned model and test split to compare it
with the other project models.

Note: the shared get_data() function fits preprocessing before cross-validation,
so these CV scores are preliminary. The test split remains separate.
"""

from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from preprocessing import get_data


SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent


def train_decision_tree(data_path=None, seed=SEED):
    """Train a baseline and tune a class-weighted Decision Tree.

    Returns the fitted baseline, GridSearchCV object, selected estimator, and
    the untouched test split for the project's evaluation step.
    """
    csv_path = Path(data_path) if data_path else PROJECT_DIR / "cleaned_data.csv"
    data = get_data(path=str(csv_path), seed=seed)

    X_train = data["X_train"]
    y_train = data["y_train"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    baseline = DecisionTreeClassifier(random_state=seed)
    baseline_cv = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    baseline.fit(X_train, y_train)

    # A compact grid keeps training practical on the full dataset.
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [5, 10, 20],
        "min_samples_split": [20, 100],
        "min_samples_leaf": [10, 50],
        "ccp_alpha": [0.0, 0.001],
    }

    search = GridSearchCV(
        estimator=DecisionTreeClassifier(
            class_weight="balanced",
            random_state=seed,
        ),
        param_grid=param_grid,
        scoring="f1",
        refit=True,
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)

    print(f"Baseline mean CV F1: {baseline_cv['test_score'].mean():.4f}")
    print(f"Best tuned CV F1: {search.best_score_:.4f}")
    print("Best parameters:", search.best_params_)

    return {
        "baseline_model": baseline,
        "baseline_cv_f1": baseline_cv["test_score"].mean(),
        "search": search,
        "best_model": search.best_estimator_,
        "data": data,
    }


if __name__ == "__main__":
    results = train_decision_tree()
    print("Decision Tree model is ready for the shared evaluation step.")
