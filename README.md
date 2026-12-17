# Financial Transaction Fraud Detection

An end-to-end machine learning project exploring fraud detection across two transaction datasets using Python, `scikit-learn`, `XGBoost`, and `imbalanced-learn`. Both workflows address severe class imbalance, train/test data leakage prevention, evaluation metrics suited to imbalanced data, and probability threshold tuning.

---

## Datasets & Workflows

### 1. PaySim Synthetic Mobile Money Transactions
- **Dataset:** `data/paysim.csv` — **6,362,620** rows and **11** columns (`8,213` fraudulent transactions vs. `6,354,407` non-fraudulent).
- **Preprocessing & Split:**
  - Dropped `nameOrig`, `nameDest`, and `isFlaggedFraud`.
  - One-hot encoded the `type` column into binary indicator columns (`type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER`).
  - Applied an 80/20 stratified train/test split (`5,090,096` train / `1,272,524` test), preserving the ~`0.129%` fraud rate in both sets.
- **Model & Class Imbalance Handling:**
  - Trained an `XGBClassifier` (`n_estimators=300`, `max_depth=6`, `learning_rate=0.1`, `tree_method="hist"`) using `scale_pos_weight` calculated from the training class ratio.
- **Threshold Tuning (Test Set):**
  - Default threshold (`0.5`): Precision `0.444`, Recall `0.990`, F1 `0.613` (`3,665` flagged).
  - Tuned threshold (`0.98`): Precision `0.892`, Recall `0.916`, F1 `0.904` (`1,687` flagged).
  - Achieved **PR-AUC: `0.9681`**.
- **Saved Artifacts (`models/`):**
  - `paysim_xgb_model.joblib`
  - `paysim_feature_columns.joblib`
  - `paysim_threshold.joblib` (`0.98`)

---

### 2. Credit Card Transactions (PCA-Transformed)
- **Dataset:** `data/creditcard.csv` — **284,807** rows and **31** columns (`Time`, `V1`–`V28`, `Amount`, and `Class`).
- **Data Cleaning & EDA:**
  - Inspected distributions and summary statistics by `Class` (including log-scaled `Amount` and `Time` comparisons).
  - Found and removed **1,081** duplicate rows, resulting in **283,253** normal (`Class = 0`) and **473** fraudulent (`Class = 1`) transactions.
- **Preprocessing & Split:**
  - Separated features (`X`) and target (`Class`), followed by an 80/20 stratified split (`226,980` train / `56,746` test).
  - Fitted `RobustScaler` strictly on `X_train[['Amount', 'Time']]` and transformed both train and test sets to avoid data leakage.
- **Models Compared:**
  - **Logistic Regression (Baseline):** Precision `0.8615`, Recall `0.5895`, F1 `0.7000`, ROC-AUC `0.9575`.
  - **Logistic Regression (`class_weight='balanced'`):** Precision `0.0562`, Recall `0.8737`, F1 `0.1057`, ROC-AUC `0.9657`.
  - **SMOTE + Random Forest (`n_estimators=100`):** Applied `SMOTE` only on the training set (`378` fraud samples oversampled to `226,602` to match non-fraud). Achieved Precision `0.9136`, Recall `0.7789`, F1 `0.8409`, ROC-AUC `0.9590`.
  - **SMOTE + XGBoost (`n_estimators=100`, `learning_rate=0.1`, `max_depth=6`):** Achieved ROC-AUC `0.9714` and **PR-AUC: `0.7995`**, with threshold sweeps (`0.3`, `0.5`, `0.7`) and top feature importance analysis (`V14` ranked highest, followed by `V4` and `V8`).

---

## Project Structure

```text
fraud-detection/
├── data/
│   ├── paysim.csv
│   └── creditcard.csv
├── models/
│   ├── paysim_xgb_model.joblib
│   ├── paysim_feature_columns.joblib
│   └── paysim_threshold.joblib
├── notebooks/                # Jupyter notebooks for PaySim & Credit Card workflows
└── README.md
