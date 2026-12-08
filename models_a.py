"""Models A: K-Nearest Neighbours for customer churn prediction.

Run:  python models_a.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (accuracy_score, classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from preprocessing import get_data

SEED = 42
CV_FOLDS = 5
SUB_N = 15000
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "cleaned_data.csv"
OUT_DIR = PROJECT_DIR / "knn_outputs"
MODEL_FILENAME = "best_knn_model.joblib"        # expects preprocessed features
PIPELINE_FILENAME = "best_knn_pipeline.joblib"  # expects cleaned rows
PARAM_GRID = {
    "knn__n_neighbors": [5, 11, 21, 31, 51],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2],
}
MODEL_TAGS = {"KNN baseline + SMOTE": "baseline_smote",
              "KNN baseline (no SMOTE)": "baseline_plain",
              "KNN tuned": "tuned"}


def load_data(path=DATA_PATH, seed=SEED):
    return get_data(path=path, seed=seed)


def check_data(data, verbose=True):
    """Check shapes, missing values and class balance."""
    X_tr, X_res, X_te = data["X_train"], data["X_train_res"], data["X_test"]
    if not X_tr.shape[1] == X_res.shape[1] == X_te.shape[1]:
        raise ValueError("Train and test sets have different numbers of columns")
    for name in ("X_train", "X_train_res", "X_test"):
        if np.isnan(np.asarray(data[name], dtype=float)).any():
            raise ValueError(f"{name} contains NaN values")

    rates = {"train (before SMOTE)": float(np.mean(data["y_train"])),
             "train (after SMOTE)": float(np.mean(data["y_train_res"])),
             "test": float(np.mean(data["y_test"]))}
    if abs(rates["train (after SMOTE)"] - 0.5) > 0.02:
        raise ValueError("X_train_res is not balanced")

    summary = {"n_features": int(X_tr.shape[1]), "n_train": len(X_tr), "n_train_res": len(X_res),
               "n_test": len(X_te), "churn_rate": rates,
               "majority_class_accuracy_test": 1 - rates["test"]}
    if verbose:
        print(json.dumps(summary, indent=2))
    return summary


def evaluate_model(model, X_test, y_test, name="Model", verbose=True):
    """Return Accuracy, Precision, Recall, F1 and ROC-AUC (positive class: churn = 1)."""
    y_pred = model.predict(X_test)
    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "AUC-ROC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }
    if verbose:
        print(f"===== {name} =====")
        print(classification_report(y_test, y_pred, zero_division=0))
    return metrics


def train_baselines(data, k=5, n_jobs=-1):
    """KNN (k=5) trained with and without SMOTE."""
    def fit(X, y):
        return KNeighborsClassifier(n_neighbors=k, n_jobs=n_jobs).fit(X, y)
    return {"KNN baseline + SMOTE": fit(data["X_train_res"], data["y_train_res"]),
            "KNN baseline (no SMOTE)": fit(data["X_train"], data["y_train"])}


def run_grid_search(data, param_grid=None, sub_n=SUB_N, cv=CV_FOLDS, seed=SEED, n_jobs=-1, verbose=1):
    """F1 grid search with SMOTE inside each fold, on a stratified subsample of the pre-SMOTE train set."""
    X, y = data["X_train"], data["y_train"]
    if sub_n is not None and sub_n < len(X):
        X, _, y, _ = train_test_split(X, y, train_size=sub_n, stratify=y, random_state=seed)

    pipe = ImbPipeline([("smote", SMOTE(random_state=seed)),
                        ("knn", KNeighborsClassifier(n_jobs=n_jobs))])
    grid = GridSearchCV(pipe, param_grid or PARAM_GRID, scoring="f1",
                        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed),
                        n_jobs=n_jobs, verbose=verbose)
    start = time.time()
    grid.fit(X, y)
    grid.fit_seconds_ = time.time() - start
    grid.n_search_rows_ = len(X)
    return grid


def cv_table(grid):
    columns = ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    return pd.DataFrame(grid.cv_results_)[columns].sort_values("rank_test_score")


def fit_best_model(best_params, data, n_jobs=-1):
    """Refit the best configuration on the full resampled train set."""
    params = {k.replace("knn__", ""): v for k, v in best_params.items()}
    return KNeighborsClassifier(n_jobs=n_jobs, **params).fit(data["X_train_res"], data["y_train_res"])


def build_predictions(models, data):
    """Test-set labels, predictions and churn probabilities of every model."""
    df = pd.DataFrame({"y_true": np.asarray(data["y_test"])})
    for name, model in models.items():
        tag = MODEL_TAGS.get(name, name.replace(" ", "_"))
        df[f"y_pred_{tag}"] = model.predict(data["X_test"])
        df[f"y_proba_{tag}"] = model.predict_proba(data["X_test"])[:, 1]
    return df


def save_artifacts(best_model, data, grid, results_df, predictions_df, out_dir=OUT_DIR):
    """Save the model, the full pipeline, result tables and metadata. Returns the file paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"model": out_dir / MODEL_FILENAME,
             "pipeline": out_dir / PIPELINE_FILENAME,
             "metadata": out_dir / "best_knn_model_meta.json",
             "results_csv": out_dir / "knn_results.csv",
             "cv_results_csv": out_dir / "knn_cv_results.csv",
             "predictions_csv": out_dir / "knn_test_predictions.csv"}

    joblib.dump(best_model, paths["model"], compress=3)
    pipeline = Pipeline([("preprocess", data["preprocessor"]), ("knn", best_model)])
    joblib.dump(pipeline, paths["pipeline"], compress=3)
    results_df.to_csv(paths["results_csv"])
    cv_table(grid).to_csv(paths["cv_results_csv"], index=False)
    predictions_df.to_csv(paths["predictions_csv"], index=False)

    meta = {
        "model_file": MODEL_FILENAME,
        "pipeline_file": PIPELINE_FILENAME,
        "feature_names": list(data["feature_names"]),
        "input_columns": data["preprocessor"].num_cols + data["preprocessor"].cat_cols,
        "label_mapping": {"0": "No churn", "1": "Churn"},
        "best_params": grid.best_params_,
        "best_cv_f1": float(grid.best_score_),
        "cv_folds": CV_FOLDS, "scoring": "f1", "seed": SEED,
        "grid_search_rows": grid.n_search_rows_,
        "sklearn_version": sklearn.__version__,
        "test_metrics": results_df.to_dict("index"),
    }
    paths["metadata"].write_text(json.dumps(meta, indent=2, default=lambda v: v.item()), encoding="utf-8")
    return paths


def load_model(path=OUT_DIR / MODEL_FILENAME):
    return joblib.load(path)


def main():
    data = load_data()
    check_data(data)

    models = train_baselines(data)
    rows = [evaluate_model(m, data["X_test"], data["y_test"], name) for name, m in models.items()]

    grid = run_grid_search(data)
    print("Best params:", grid.best_params_)
    print(f"Best CV F1 : {grid.best_score_:.4f}")

    models["KNN tuned"] = fit_best_model(grid.best_params_, data)
    rows.append(evaluate_model(models["KNN tuned"], data["X_test"], data["y_test"], "KNN tuned"))
    results_df = pd.DataFrame(rows).set_index("Model")
    print(results_df.round(4).to_string())

    paths = save_artifacts(models["KNN tuned"], data, grid, results_df, build_predictions(models, data))
    print("Saved to", paths["model"].parent)


if __name__ == "__main__":
    main()
