"""
Train the custom Logistic Regression and save it as a .joblib file.

Run this from the same folder as preprocessing.py and cleaned_data.csv:
    python save_model.py

Output: logistic_regression_model.joblib
"""

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from preprocessing import get_data


# --- Same model code as the notebook -----------------------------------------
def sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def binary_cross_entropy(y_true, y_pred):
    eps = 1e-15
    y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(
        y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
    )


def fit_logistic_regression(X, y, lr=0.1, n_iters=1500):
    m, n_features = X.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    losses = []

    for _ in range(n_iters):
        y_pred = sigmoid(X @ w + b)
        losses.append(binary_cross_entropy(y, y_pred))

        dw = (1.0 / m) * (X.T @ (y_pred - y))
        db = (1.0 / m) * np.sum(y_pred - y)

        w -= lr * dw
        b -= lr * db

    return w, b, losses


# --- Load data and train -----------------------------------------------------
data = get_data(path="cleaned_data.csv", test_size=0.2, seed=42)

X_train = data["X_train_res"]
X_test = data["X_test"]
y_train = pd.Series(data["y_train_res"]).map({"No": 0, "Yes": 1, 0: 0, 1: 1}).to_numpy()
y_test = pd.Series(data["y_test"]).map({"No": 0, "Yes": 1, 0: 0, 1: 1}).to_numpy()

w, b, losses = fit_logistic_regression(X_train, y_train, lr=0.1, n_iters=1500)
print("Final training loss:", round(losses[-1], 4))


# --- Recover feature names (same logic as Step 9 in the notebook) -------------
df = pd.read_csv("cleaned_data.csv")
X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train_raw, _, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

num_cols = X_train_raw.select_dtypes(include="number").columns.tolist()
cat_cols = X_train_raw.select_dtypes(include=["object", "string"]).columns.tolist()

num_imputer = SimpleImputer(strategy="median", add_indicator=True)
num_imputer.fit(X_train_raw[num_cols])
indicator_names = [f"{num_cols[i]}_missing" for i in num_imputer.indicator_.features_]

cat_imputer = SimpleImputer(strategy="most_frequent")
X_train_cat = cat_imputer.fit_transform(X_train_raw[cat_cols])
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoder.fit(X_train_cat)

feature_names = num_cols + indicator_names + encoder.get_feature_names_out(cat_cols).tolist()
assert len(feature_names) == len(w), "Feature names do not match model weights!"


# --- Save the model ----------------------------------------------------------
model_artifact = {
    "w": w,
    "b": b,
    "feature_names": feature_names,
    "threshold": 0.5,
}
joblib.dump(model_artifact, "logistic_regression_model.joblib")
print("Model saved to logistic_regression_model.joblib")


# --- Verify: reload the file and check it reproduces the notebook's AUC -------
m = joblib.load("logistic_regression_model.joblib")
probs = sigmoid(X_test @ m["w"] + m["b"])
print("Reloaded model Test ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
