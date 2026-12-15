import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.over_sampling import SMOTE


def get_data(path="cleaned_data.csv", test_size=0.2, seed=42):
    """Load cleaned data and return model-ready train/test sets...

    Steps: split -> impute -> clip outliers -> one-hot encode -> scale -> SMOTE.
    Everything is fitted on the TRAIN set only (no data leakage).
    """
    # 1) Load + split
    df = pd.read_csv(path)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(include="object").columns.tolist()
    n = len(num_cols)

    # 2) Missing values
    num_imputer = SimpleImputer(strategy="median", add_indicator=True)
    X_train_num = np.asarray(num_imputer.fit_transform(X_train[num_cols]))
    X_test_num = np.asarray(num_imputer.transform(X_test[num_cols]))

    cat_imputer = SimpleImputer(strategy="most_frequent")
    X_train_cat = cat_imputer.fit_transform(X_train[cat_cols])
    X_test_cat = cat_imputer.transform(X_test[cat_cols])

    # 3) Outliers: clip at 1st/99th percentile (only columns with > 10 unique values)
    orig_train = X_train_num[:, :n].copy()
    clip_idx = [i for i in range(n) if np.unique(orig_train[:, i]).size > 10]
    low = np.percentile(orig_train, 1, axis=0)
    high = np.percentile(orig_train, 99, axis=0)
    for i in clip_idx:
        X_train_num[:, i] = np.clip(X_train_num[:, i], low[i], high[i])
        X_test_num[:, i] = np.clip(X_test_num[:, i], low[i], high[i])

    # 4) Encoding
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train_cat_enc = encoder.fit_transform(X_train_cat)
    X_test_cat_enc = encoder.transform(X_test_cat)

    # 5) Scaling (original numeric columns only, not the indicators)
    scaler = StandardScaler()
    X_train_num[:, :n] = scaler.fit_transform(X_train_num[:, :n])
    X_test_num[:, :n] = scaler.transform(X_test_num[:, :n])

    # 6) Combine
    X_train_final = np.hstack([X_train_num, X_train_cat_enc])
    X_test_final = np.hstack([X_test_num, X_test_cat_enc])

    # 7) SMOTE (train only)
    X_train_res, y_train_res = SMOTE(random_state=seed).fit_resample(X_train_final, y_train)

    return {
        "X_train": X_train_final, "y_train": y_train,                # before SMOTE (use for GridSearchCV)
        "X_train_res": X_train_res, "y_train_res": y_train_res,      # after SMOTE
        "X_test": X_test_final, "y_test": y_test,
    }


if __name__ == "__main__":
    d = get_data()
    print("Train:", d["X_train"].shape, "| Test:", d["X_test"].shape)
    print("Before SMOTE:\n", d["y_train"].value_counts())
    print("After SMOTE:\n", d["y_train_res"].value_counts())
    print("NaNs left:", np.isnan(d["X_train"]).sum())
