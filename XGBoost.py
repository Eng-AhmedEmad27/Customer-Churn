import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from preprocessing import get_data

d = get_data()
X_train, y_train = d["X_train"], d["y_train"]   # before SMOTE
X_test, y_test = d["X_test"], d["y_test"]


def evaluate(model, X, y, name, thr=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= thr).astype(int)
    print(f"\n=== {name} (threshold={thr:.2f}) ===")
    print("Confusion matrix:\n", confusion_matrix(y, pred))
    return {
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
    }


# imbalance handled by class weight (no SMOTE inside CV -> no leakage)
spw = (y_train == 0).sum() / (y_train == 1).sum()

base = XGBClassifier(
    n_estimators=400, learning_rate=0.03, reg_lambda=5, scale_pos_weight=spw,
    eval_metric="auc", tree_method="hist", n_jobs=-1, random_state=42,
)

param_grid = {
    "max_depth": [5, 7],
    "min_child_weight": [20, 50, 100],
    "colsample_bytree": [0.9, 1.0],
    "n_estimators": [400, 700],
}

grid = GridSearchCV(base, param_grid, scoring="roc_auc", cv=3, verbose=1)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("Best CV ROC-AUC:", round(grid.best_score_, 4))
xgb_best = grid.best_estimator_

# Pick the decision threshold from TRAIN out-of-fold predictions (never from the test set)
oof = cross_val_predict(
    xgb_best, X_train, y_train,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    method="predict_proba",
)[:, 1]
thresholds = np.arange(0.20, 0.80, 0.01)
f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in thresholds]
best_thr = float(thresholds[int(np.argmax(f1s))])
print("Best threshold (max F1 on train OOF):", round(best_thr, 2))

results = pd.DataFrame([
    evaluate(xgb_best, X_test, y_test, "XGBoost tuned", thr=0.5),
    evaluate(xgb_best, X_test, y_test, "XGBoost tuned + best threshold", thr=best_thr),
]).round(4)
print("\n", results.to_string(index=False))