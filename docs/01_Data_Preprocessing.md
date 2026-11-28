# 01. Data Preprocessing

Preprocessing is a shared, reproducible pipeline. The **corrected source-of-truth is
`prepare_data.py`**; `v1/preprocessing.ipynb` is the original exploratory notebook (kept
as-is, but it has known issues — see notes below). Both consume raw clinical and lifestyle
data (e.g., from the BRFSS survey) and prepare it for classification.

The raw input `dataset_under_40.csv` is **not committed** in this repo. `prepare_data.py`
records the raw file's SHA-256 and full provenance in `preprocessed/pipeline_meta.json`.

## ⚠️ Target is constructed and circular (read first)

The 3-class label `Risk_Level` (Low=0, Moderate=1, High=2) is **not an independently
observed outcome**. `assign_risk()` builds it deterministically from `Heart_Disease`
(+3), `Diabetes`, `Smoking_History`, `Exercise`, `Depression`, `BMI_Category` (←`BMI`)
and `Alcohol_Consumption`. `Heart_Disease` is dropped from X, but the rest remain, so a
model can partly **reconstruct the rule**. ~99% accuracy is partly tautological.

Consequences:
- `prepare_data.py --target heart_disease` builds a **non-circular** binary task on the
  **observed** `Heart_Disease` flag (and drops it from X). Recommended for any real claim.
  Note it emits **binary** artifacts (`n_classes=2`); the 3-class consolidated notebook is
  not a drop-in and would need adapting (`num_class=2`, drop class-`'2'`/High cells).
- `--target risk` (default) reproduces the 3-class label; `--drop-leakage-features`
  (default) removes every feature used to construct it from X and runs `leakage_audit()`.
  It still is **not** an independently observed outcome. For that you need a separate
  outcome column not used to build the label.
- The shipped `preprocessed/*.csv` were produced by `v1/preprocessing.ipynb` and retain
  the circular `risk` label.

## Key Pipeline Steps

1. **Feature Engineering** (unchanged)
   - Combines clinically related variable pairs (e.g., smoking combined with alcohol).
   - Generates composite scores (e.g., Healthy Diet Score, Lifestyle Score, Risk Composite).
   - Categorical encoding to numeric; `Sex` one-hot; `Heart_Disease`/`Risk_Level` dropped from X.

2. **Split first, then fit on train only** (leakage fix vs `v1`)
   - Stratified **70/15/15** train/val/test, `random_state=42`, after **de-duplication**.
   - **Imputation** medians AND **Z-score standardisation** (`StandardScaler`) are fit on
     the **training fold only**, then applied to val/test. (`v1` imputed on the full frame
     before splitting — a minor leak; harmless here since no NaNs occur.)
   - Numeric features standardised to mean 0 / std 1.

3. **Class Imbalance — no SMOTE on the saved data** (correction)
   - The dataset heavily skews toward the "Low Risk" majority; **High Risk ≈ 1.2%**.
   - **No SMOTE is applied.** `v1`'s earlier claim that SMOTE is applied to the training
     set is **false**; saved `y_train.csv` retains original proportions.
   - Imbalance is handled with **train-only `class_weights`** (`compute_class_weight('balanced')`),
     passed to RF/SVM/XGBoost/TabNet. Separately, **baseline TabNet** in the consolidated
     notebook uses in-training `ClassificationSMOTE` augmentation; Better TabNet does not.

4. **Data Splitting & Export**
   - Artefacts → `preprocessed/`: `X_{train,val,test}.csv`, `y_{train,val,test}.csv`,
     `scaler.pkl`, `feature_names.pkl`, `class_weights.pkl`, plus `pipeline_meta.json`.
   - Reproduce (needs raw data): `python prepare_data.py dataset_under_40.csv --out-dir preprocessed`.
   - Tests (synthetic data, no raw needed): `python -m pytest test_prepare_data.py`.

## Known issues in `v1/preprocessing.ipynb` (not applied there; fixed in `prepare_data.py`)

- `fillna(data.median())` on the **full** frame before splitting (minor leak).
- Circular `Risk_Level` construction from retained features.
- No saved `pipeline_meta.json`, no raw-data hash, no dependency pinning, no `random_state` note.
