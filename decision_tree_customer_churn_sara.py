"""Customer Churn Prediction — Decision Tree.

Uses the shared preprocessing.get_data() function.
The saved model expects preprocessed features from get_data(), not raw customer records.

CV scores are preliminary because shared preprocessing is fitted 
before the cross-validation folds. The test set remains separate
for the project's evaluation step.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from preprocessing import get_data


SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent


def train_decision_tree():
    """Train a baseline and tune a class-weighted Decision Tree."""
    data = get_data(
        path=str(PROJECT_DIR / "cleaned_data.csv"),
        seed=SEED,
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    print("Training features:", X_train.shape)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    scoring = {
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "roc_auc": "roc_auc",
    }

    # Baseline model without class balancing.
    baseline_model = DecisionTreeClassifier(random_state=SEED)

    baseline_cv = cross_validate(
        baseline_model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    baseline_model.fit(X_train, y_train)

    print(
        "Baseline CV F1:",
        round(baseline_cv["test_f1"].mean(), 4),
    )

    # Compact grid to keep training time manageable.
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
            random_state=SEED,
        ),
        param_grid=param_grid,
        scoring=scoring,
        refit="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )

    search.fit(X_train, y_train)

    print("\nBest parameters:", search.best_params_)
    print("Best CV F1:", round(search.best_score_, 4))

    results = pd.DataFrame(search.cv_results_)
    print("\nTop parameter combinations:")
    print(
        results[
            [
                "param_criterion",
                "param_max_depth",
                "param_min_samples_split",
                "param_min_samples_leaf",
                "mean_test_f1",
                "mean_test_recall",
                "mean_test_precision",
            ]
        ]
        .sort_values("mean_test_f1", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    return {
        "baseline_model": baseline_model,
        "baseline_cv": baseline_cv,
        "search": search,
        "best_model": search.best_estimator_,
        "data": data,
    }


def main():
    results = train_decision_tree()

    model_path = PROJECT_DIR / "decision_tree_customer_churn_sara.joblib"
    joblib.dump(results["best_model"], model_path)

    loaded_model = joblib.load(model_path)
    print("\nModel saved and loaded successfully.")
    print("Saved to:", model_path)
    print("Final estimator:", loaded_model)


if __name__ == "__main__":
    main()