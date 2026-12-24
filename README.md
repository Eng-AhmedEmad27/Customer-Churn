# Customer Churn Prediction (Cell2Cell Telecom)

Predict whether a telecom customer will churn, using seven machine learning models and one fair comparison between them.

## 1. Data Source

- **Dataset:** Cell2Cell Telecom Churn
- **Link:** https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom
- **File used:** `cell2celltrain.csv` (51,047 rows × 58 columns)
- **File NOT used:** `cell2cellholdout.csv`. Its `Churn` column is empty (no labels), so it cannot be used for training or evaluation. It must not be concatenated with the train file.
- **Task:** Binary classification. Predict whether a customer will churn (1) or stay (0).

## 2. Data Cleaning (Stage 1)

Script: `cleandata.py` | Output: `cleaned_data.csv` (51,047 rows × 56 columns)

| # | What we did | Why |
|---|---|---|
| 1 | Dropped `CustomerID` | It is only an identifier, not a useful feature |
| 2 | Converted `Churn` from Yes/No to 1/0 | Models need a numeric target |
| 3 | Checked for duplicate rows | Found 0 duplicates, so nothing was removed |
| 4 | Converted negative values in `MonthlyRevenue` and `TotalRecurringCharge` to NaN | Money amounts cannot be negative, so these are data errors |
| 5 | Converted zeros in `AgeHH1` and `AgeHH2` to NaN | A household age of 0 is impossible. Zero means "unknown" (13,917 zeros in AgeHH1 and 26,087 in AgeHH2). After this, about 29% of AgeHH1 and 53% of AgeHH2 are missing |
| 6 | Converted `HandsetPrice` from text to number, with "Unknown" as NaN | The column was stored as text, so it could not be used numerically |
| 7 | Converted `CreditRating` to a number from 1 to 7 | Values like "1-Highest" and "7-Lowest" are ordered, so the leading digit keeps the order |
| 8 | Kept "Unknown" as its own category in `Homeownership` and `MaritalStatus` | They are categorical, and "unknown" may itself carry information |
| 9 | **Dropped `ServiceArea`** | It has 747 unique values. One-hot encoding would create 747 new columns, which would slow every model and GridSearchCV heavily |

## 3. State of the Data After Stage 1

- **Shape:** 51,047 rows × 56 columns (55 features + the `Churn` target)
- **Class balance:** about 71.2% stayed (0) and 28.8% churned (1), so the classes are imbalanced
- **Still missing on purpose:** missing values, outliers, text columns, and different scales are handled in Stage 2

## 4. Preprocessing (Stage 2)

Script: `preprocessing.py`, function `get_data()`. The split comes first, and every step is fitted on the **train set only** to avoid data leakage.

| # | Step | Details |
|---|---|---|
| 1 | Train/test split | 80/20, `stratify=y`, `random_state=42` (40,837 train / 10,210 test rows) |
| 2 | Imputation | Numeric: median, plus missing-value indicator columns. Categorical: most frequent |
| 3 | Outliers | Numeric columns with more than 10 unique values are clipped to the 1st and 99th percentiles |
| 4 | Encoding | One-hot encoding (`handle_unknown="ignore"`) |
| 5 | Scaling | `StandardScaler` on the original numeric columns |
| 6 | Balancing | SMOTE on the train set only |

Result: **97 features**. The test set keeps its real class mix (28.8% churn).

The **Decision Tree** uses the same split but its own pipeline: median / most-frequent imputation with missing flags, `SMOTENC`, then one-hot encoding. It has no scaling or outlier clipping, because trees do not need them.

## 5. Models (Stage 3)

| Model | Imbalance handling | Tuning | Final settings |
|---|---|---|---|
| KNN | SMOTE | Grid search, F1, 5-fold, 15k subsample | `n_neighbors=51`, `weights="uniform"`, `p=2` |
| XGBoost | `scale_pos_weight` | Grid search, ROC-AUC, 3-fold | `n_estimators=400`, `max_depth=5`, `learning_rate=0.03`, `min_child_weight=20`, `colsample_bytree=0.9`, `reg_lambda=5` |
| Logistic Regression | SMOTE | No search | From scratch with gradient descent: `lr=0.1`, `n_iters=1500` |
| Naive Bayes (Gaussian) | SMOTE | Grid search, F1, 5-fold | `var_smoothing=10` |
| Decision Tree | SMOTENC | Randomized search, F1, 5-fold | `max_depth=3`, `min_samples_leaf=50`, `min_samples_split=2`, `ccp_alpha=0.0001` |
| Random Forest | `class_weight="balanced"` | Grid search, ROC-AUC, 3-fold | `n_estimators=300`, `max_depth=24`, `max_features=0.3`, `min_samples_leaf=10` |
| SVM (linear) | SMOTE | ROC-AUC, 5-fold, 8k sample. Linear, RBF and polynomial compared | `LinearSVC(C=0.001)` |

## 6. Repository Structure and Branches

The `main` branch holds the shared files. Each model was built on its own branch.

**Shared files (`main`):** `cell2celltrain.csv`, `cleandata.py`, `cleaned_data.csv`, `preprocessing.py`, `preprocessing.ipynb`

| Branch | Work | Main files |
|---|---|---|
| `Ahmed-Emad` | Random Forest, XGBoost | `RandomForest.py`, `RandomForest_plots.ipynb`, `XGBoost.py`, `XGBoost_plots.ipynb` |
| `Ahmed-Hatem` | KNN, model evaluation | `KNN_Customer_Churn.ipynb`, `models_a.py`, `Model_Evaluation_with_comparison.ipynb` |
| `Alaa-Nasser` | Logistic Regression | `logistic_regression.py`, `Logistic-regression.ipynb`, `Logistic-regression_updated (1).ipynb`, `save_model.py`, `logistic_regression_model.joblib` |
| `Eman-Emad` | Naive Bayes | `naive_bayes.py`, `Naive_Bayes.ipynb`, `naive_bayes_model.joblib` |
| `Sara-Sawi` | Decision Tree | `decision_tree_customer_churn_sara.py`, `Decision_Tree_Customer_Churn_Sara.ipynb`, `Decision_Tree_Customer_Churn_Sara_another.ipynb`, `decision_tree_customer_churn_sara.joblib` |
| `add-svm-notebook` | SVM | `Svm.ipynb` |

## 7. Evaluation (Stage 4)

Notebook: `Model_Evaluation_with_comparison.ipynb` (branch `Ahmed-Hatem`). All seven models are evaluated on the same test set with the same code.

- Logistic Regression and Naive Bayes are loaded from their saved models. The others are refit with the recorded best parameters.
- Checks: same split for all models, no train/test row overlap.
- Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, churners caught in the top 20%.
- Also: training and prediction time, train vs test gap, a common 5-fold cross-validation, threshold tuning, and bootstrap confidence intervals (1,000 resamples).

### Test results (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **XGBoost** | 0.623 | 0.403 | 0.640 | **0.494** | **0.678** | **0.459** |
| Random Forest | **0.656** | **0.424** | 0.541 | 0.475 | 0.671 | 0.445 |
| SVM | 0.582 | 0.364 | 0.603 | 0.454 | 0.615 | 0.383 |
| Logistic Regression | 0.582 | 0.364 | 0.603 | 0.454 | 0.615 | 0.382 |
| Decision Tree | 0.578 | 0.354 | 0.563 | 0.435 | 0.590 | 0.335 |
| Naive Bayes | 0.357 | 0.297 | **0.903** | 0.447 | 0.577 | 0.351 |
| KNN | 0.433 | 0.311 | 0.796 | 0.447 | 0.572 | 0.340 |

Baseline: always predicting "no churn" gives accuracy 0.712, so accuracy alone is misleading.

## 8. Conclusion

**Recommended model: XGBoost.**

- Highest ROC-AUC, PR-AUC and F1.
- Catches 33.9% of churners in the top 20% of customers (about 1.7x random targeting).
- Trains and predicts much faster than Random Forest.

**Close second: Random Forest.** Better accuracy and precision, so it may be preferred if a retention offer is expensive. It overfits much more (train-test AUC gap 0.30 vs 0.08).

Naive Bayes and KNN reach high recall mainly because they flag 87% and 74% of customers as churners.

## 9. Limitations

- A ROC-AUC of 0.68 is modest. Better features could help.
- Hyperparameters were not tuned equally across models.
- The common cross-validation scores are mildly optimistic, because the parameters were tuned on the same training data.
- XGBoost's lead over Random Forest is small (+0.007 ROC-AUC).

## 10. How to Run

```bash
git clone https://github.com/Eng-AhmedEmad27/Customer-Churn.git
cd Customer-Churn
pip install numpy pandas "scikit-learn==1.9.*" imbalanced-learn xgboost joblib matplotlib seaborn jupyter

# shared pipeline (main branch)
python cleandata.py
python preprocessing.py

# evaluation notebook
git checkout Ahmed-Hatem
jupyter notebook Model_Evaluation_with_comparison.ipynb
```

- To see a model, switch to its branches
- The evaluation notebook fetches the saved LR and NB models from their branches, and saves its figures and CSVs in `outputs/`.
- Use scikit-learn 1.9.x for the evaluation notebook. Older versions give slightly different Random Forest results.
