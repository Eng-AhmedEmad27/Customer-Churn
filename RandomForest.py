import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV
from preprocessing import get_data

d = get_data()
X_train, y_train = d["X_train"], d["y_train"]                  #! before SMOTE
X_train_res, y_train_res = d["X_train_res"], d["y_train_res"]  #! after SMOTE
X_test, y_test = d["X_test"], d["y_test"]


def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"\n=== {name} ===")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }


#? A) Random Forest on the SMOTE-balanced train set
rf_smote = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_smote.fit(X_train_res, y_train_res)

#* B) Random Forest on the original train set with class_weight
rf_cw = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               random_state=42, n_jobs=-1)
rf_cw.fit(X_train, y_train)

results = pd.DataFrame([
    evaluate(rf_smote, X_test, y_test, "RF + SMOTE"),
    evaluate(rf_cw, X_test, y_test, "RF + class_weight"),
]).round(4)
print("\n", results.to_string(index=False))

param_grid = {
    "n_estimators": [300],
    "max_depth": [16, 24, None],        #* 16 was the edge of the old grid
    "min_samples_leaf": [2, 5, 10],     #* 10 was the edge of the old grid
    "max_features": ["sqrt", 0.3],
    "class_weight": ["balanced"],
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    scoring={"roc_auc": "roc_auc", "f1": "f1"},
    refit="roc_auc",
    cv=3,
    verbose=1,
)
grid.fit(X_train, y_train)   #? original train set (before SMOTE)

print("Best params:", grid.best_params_)
print("Best CV ROC-AUC:", round(grid.best_score_, 4))

rf_tuned = grid.best_estimator_
tuned = evaluate(rf_tuned, X_test, y_test, "RF tuned (GridSearchCV)")
print(pd.DataFrame([tuned]).round(4).to_string(index=False))

importances = pd.Series(rf_tuned.feature_importances_, index=d["feature_names"])
print(importances.sort_values(ascending=False).head(15).round(4))