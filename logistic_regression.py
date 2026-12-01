"""
Logistic Regression from scratch (NumPy + Gradient Descent) - Customer Churn.

Python-script version of Logistic-regression.ipynb.
Requires `preprocessing.py` and `cleaned_data.csv` in the same folder.
Run with:  python logistic_regression.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from preprocessing import get_data


# ---------------------------------------------------------------------------
# Step 1: Load preprocessed data and verify it
# ---------------------------------------------------------------------------
data = get_data(path="cleaned_data.csv", test_size=0.2, seed=42)

X_train = data["X_train_res"]
X_test = data["X_test"]

y_train = pd.Series(data["y_train_res"]).map(
    {"No": 0, "Yes": 1, 0: 0, 1: 1}
).to_numpy()

y_test = pd.Series(data["y_test"]).map(
    {"No": 0, "Yes": 1, 0: 0, 1: 1}
).to_numpy()

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
print("\nTraining Target Distribution:")
print(pd.Series(y_train).value_counts())
print("\nTesting Target Distribution:")
print(pd.Series(y_test).value_counts())


# ---------------------------------------------------------------------------
# Step 2: Sigmoid function (+ plot)
# ---------------------------------------------------------------------------
def sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


z_grid = np.linspace(-8, 8, 200)
plt.figure(figsize=(6, 3.5))
plt.plot(z_grid, sigmoid(z_grid), linewidth=2)
plt.axhline(0.5, linestyle="--", color="gray")
plt.axvline(0.0, linestyle=":", color="black")
plt.title("Sigmoid Curve")
plt.xlabel("z")
plt.ylabel("Probability")
plt.grid(True, alpha=0.3)
plt.show()


# ---------------------------------------------------------------------------
# Step 3: Binary cross-entropy loss
# ---------------------------------------------------------------------------
def binary_cross_entropy(y_true, y_pred):
    eps = 1e-15
    y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(
        y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
    )


# ---------------------------------------------------------------------------
# Step 4: Gradient descent
# ---------------------------------------------------------------------------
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


w, b, losses = fit_logistic_regression(X_train, y_train, lr=0.1, n_iters=1500)
print("\nFinal training loss:", round(losses[-1], 4))


# ---------------------------------------------------------------------------
# Step 5: Loss curve
# ---------------------------------------------------------------------------
plt.figure(figsize=(6, 3.5))
plt.plot(losses, linewidth=2)
plt.title("Training Loss Curve")
plt.xlabel("Iteration")
plt.ylabel("Binary Cross-Entropy Loss")
plt.grid(True, alpha=0.3)
plt.show()


# ---------------------------------------------------------------------------
# Step 6: Prediction on the test set
# ---------------------------------------------------------------------------
y_test_prob = sigmoid(X_test @ w + b)
y_test_pred = (y_test_prob >= 0.5).astype(int)

print("\nPredicted test probabilities shape:", y_test_prob.shape)
print("Predicted classes count (0 vs 1):", np.bincount(y_test_pred))


# ---------------------------------------------------------------------------
# Step 7: Model evaluation
# ---------------------------------------------------------------------------
print("\nTest Accuracy:", round(accuracy_score(y_test, y_test_pred), 4))
print("\nClassification Report:\n", classification_report(y_test, y_test_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))


# ---------------------------------------------------------------------------
# Step 8: Confusion matrix visualization
# ---------------------------------------------------------------------------
cm = confusion_matrix(y_test, y_test_pred)
mid_val = cm.max() / 2.0

plt.figure(figsize=(5.5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks([0, 1], ["No Churn", "Churn"])
plt.yticks([0, 1], ["No Churn", "Churn"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        text_color = "white" if cm[i, j] > mid_val else "black"
        plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color=text_color, fontsize=11, fontweight="bold")

plt.colorbar()
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------------
# Step 9: Recover original feature names
# ---------------------------------------------------------------------------
df = pd.read_csv("cleaned_data.csv")
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train_raw, _, y_train_raw, _ = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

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

weights = np.asarray(w).reshape(-1)
print("\nNumber of weights:", len(weights))
print("Number of feature names:", len(feature_names))
assert len(weights) == len(feature_names), "Feature names do not match model weights!"


# ---------------------------------------------------------------------------
# Step 9b: Top 10 features by weight
# ---------------------------------------------------------------------------
top_idx = np.argsort(np.abs(weights))[-10:]
top_idx = top_idx[np.argsort(weights[top_idx])]

top_names = [feature_names[i] for i in top_idx]
top_vals = weights[top_idx]

plt.figure(figsize=(9, 6))
colors = ["crimson" if v < 0 else "seagreen" for v in top_vals]
plt.barh(top_names, top_vals, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Top 10 Features by Learned Weight")
plt.xlabel("Weight (w)")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

print("\nTop 10 features (weight):")
for n, v in sorted(zip(top_names, top_vals), key=lambda t: -abs(t[1])):
    print(f"  {n:40s} {v:+.3f}")


# ---------------------------------------------------------------------------
# Step 10: ROC-AUC and ROC curve
# ---------------------------------------------------------------------------
auc = roc_auc_score(y_test, y_test_prob)
fpr, tpr, _ = roc_curve(y_test, y_test_prob)
print("\nTest ROC-AUC:", round(auc, 4))

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, linewidth=2, label=f"Logistic Regression (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Random Guess")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------
majority_acc = (y_test == 0).mean()
print("\nMajority-class accuracy:", round(majority_acc, 4))

sk_model = LogisticRegression(max_iter=2000)
sk_model.fit(X_train, y_train)
sk_prob = sk_model.predict_proba(X_test)[:, 1]
sk_pred = (sk_prob >= 0.5).astype(int)

print("sklearn Accuracy:", round(accuracy_score(y_test, sk_pred), 4))
print("sklearn ROC-AUC :", round(roc_auc_score(y_test, sk_prob), 4))
print("Custom  ROC-AUC :", round(roc_auc_score(y_test, y_test_prob), 4))


# ---------------------------------------------------------------------------
# Step 11: Final model summary
# ---------------------------------------------------------------------------
print("\n===== Logistic Regression: Final Results =====")
print("Training Loss:", round(losses[-1], 4))
print("Test Accuracy:", round(accuracy_score(y_test, y_test_pred), 4))
print("Test Precision:", round(precision_score(y_test, y_test_pred, zero_division=0), 4))
print("Test Recall:", round(recall_score(y_test, y_test_pred, zero_division=0), 4))
print("Test F1-Score:", round(f1_score(y_test, y_test_pred, zero_division=0), 4))
print("Test ROC-AUC:", round(roc_auc_score(y_test, y_test_prob), 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))
