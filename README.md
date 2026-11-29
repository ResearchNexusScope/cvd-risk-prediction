# Life-style Based Cardiovascular Disease Detection

Codebase for early cardiovascular risk prediction in young patients with Type 2 Diabetes
Mellitus (T2DM). Structured clinical, metabolic, and lifestyle data train/evaluate several
ML and deep-learning models, emphasizing **TabNet** sequential attention.

## ⚠️ Read first: scientific validity

- **The 3-class target is constructed and circular.** `Risk_Level` (Low/Moderate/High) is
  built from features that stay in X. ~99% accuracy is partly tautological; there is no
  independently observed outcome. See `docs/01_Data_Preprocessing.md`.
- **Headline metric** is binary **High-risk vs rest AUC (~0.79)**, not multi-class OvR
  AUC (~0.92); **High-risk recall is ~4–29%** on 136 test positives.
- **"Better TabNet" is not shown to beat Random Forest**, which is ~1000× faster.
- **No SMOTE** on saved data (earlier claim was false); class weights are used.
- **Legacy TabNet test-set tuning has been fixed**; the consolidated notebook
  uses preprocessed CV inputs, so CV remains exploratory. `plots/` scraped from `v1` is biased.
- Not a validated clinical decision-support tool.

## Final results

**`comprehensive_model_comparison.ipynb`** — 5 models, exploratory **descriptive 5×2 repeated CV**, corrected High-risk AUC, **Brier + ECE calibration**, `paper_plots/`. Generated
from **`v1/build_notebook.py`**. Runs on **CPU or CUDA** (auto-detected). Requires
`scikit-posthocs`, `pytorch-tabnet`, etc. (cell 1 installs). A full CPU run is saved at
`comprehensive_model_comparison.executed.ipynb` + regenerated `paper_plots/`. **No saved
model artifacts.** Results are on **circular shipped labels** (`docs/01`).

```powershell
%pip install xgboost pytorch-tabnet shap scikit-posthocs matplotlib seaborn scikit-learn pandas numpy nbconvert
jupyter nbconvert --to notebook --execute --inplace comprehensive_model_comparison.ipynb
```

## Preprocessing (corrected source-of-truth)

**`prepare_data.py`** — reproducible pipeline; leakage-free ordering (split-first,
train-only imputation + scaling); no SMOTE; class weights; `leakage_audit`; saved
`pipeline_meta.json`. Requires raw `dataset_under_40.csv` (**not committed**).

```powershell
python prepare_data.py dataset_under_40.csv --target risk --out-dir preprocessed # explicit circular target
python prepare_data.py dataset_under_40.csv --target heart_disease              # NON-circular observed label
python -m pytest test_prepare_data.py                                           # synthetic-data tests
```

`v1/preprocessing.ipynb` is the original exploratory notebook (known issues; superseded).
Shipped `preprocessed/*.csv` were produced by `v1/preprocessing.ipynb` and retain the
circular label; `prepare_data.py` is the corrected pipeline for regeneration.

## Project Structure

- **Data:** `preprocessed/` (X/y splits, scaler, feature_names, class_weights, pipeline_meta)
- **Consolidated model+eval:** `comprehensive_model_comparison.ipynb`, `v1/build_notebook.py`, `paper_plots/`
- **Legacy `v1/`** (note: notebooks live in `v1/`, not repo root):
  - `v1/preprocessing.ipynb`
  - `v1/model_random_forest.ipynb`, `v1/model_svm.ipynb`, `v1/model_xgboost.ipynb`, `v1/model_tabnet.ipynb`
  - `v1/better_tabnet.py`
  - `v1/create_comparison_graphs.py`, `v1/create_advanced_graphs.py` → `plots/`
- `models/` directory referenced previously is **not** in the repo.

## Reproducibility

- `requirements.txt` provides **minimum** pins (not a full lock); cell 1 also pip-installs.
  For real runs, install `requirements.txt` then `pip freeze` (or `uv lock`) to lock.
- `random_state=42` / `seed=42`; CPU-vs-CUDA TabNet results can differ slightly.
- No persistent `.paper/` manuscript in this repo.

## Documentation

- [01 Data Preprocessing](docs/01_Data_Preprocessing.md) (target circularity, no SMOTE, ordering, `prepare_data.py`)
- [02 Model Training](docs/02_Model_Training.md) (v1 paths, SVM naming, test-set tuning)
- [03 Evaluation and Results](docs/03_Evaluation.md) (metric definitions, calibration, significance, honest claims)


## Model correctness fixes (2026-11-30)

The default preprocessing target is now the observed binary `heart_disease` label.
The legacy three-class `risk` target remains explicitly opt-in and cannot establish
future-event prediction. Historical executed notebooks, plots and `results/key_metrics.csv`
predate these corrections; do not treat them as newly validated results.

- Preprocessing ignores unknown input columns (including precomputed risk labels and IDs),
  penalizes smoking in Lifestyle_Score, and imputes nonfinite or entirely missing numeric
  features using training-only statistics (zero fallback for an empty training column).
- Binary threshold selection searches all distinct validation scores for maximum F1,
  uses `>=` consistently, and respects the selected positive class. It cannot guarantee
  simultaneous improvements in precision and recall on unseen data.
- Ensemble artifacts now include the threshold and class labels. CatBoost early stopping
  uses an inner training split, preserving external validation for threshold selection.
- TabM fixes weighted focal loss, binary prior log-odds, sklearn classifier tags and
  training-only class weights. Insufficient early-stopping data now fails explicitly.
- The notebook uses log-loss early stopping and minority-class average precision for CV;
  class weights are recomputed per fold. Correlated CV folds no longer generate invalid
  Nemenyi significance claims. Legacy TabNet no longer early-stops on the test set.

Regenerate data and retrain: old saved models are incompatible with corrected preprocessing.
The local verification run uses `models/corrected_data`, `models/hd_rf_corrected.joblib`
and `models/gbdt_ensemble_corrected.joblib`, preserving previous artifacts.

```powershell
python prepare_data.py <raw.csv> --under-40 --target heart_disease --out-dir models/corrected_data
python train.py models/corrected_data --model rf --save models/hd_rf_corrected.joblib
python train_gbdt_ensemble.py models/corrected_data --save models/gbdt_ensemble_corrected.joblib
python -m pytest test_prepare_data.py test_model_correctness.py -q
```

For inference on the matching preprocessed feature matrix, use
`decision_threshold.predict_saved(joblib.load(path), X)`; calling the underlying
model's `.predict()` would discard the saved threshold.

Implementation references: [scikit-learn threshold semantics](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
and [classifier mixin inheritance](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClassifierMixin.html).


Measured verification on the same 10,978 held-out respondents (102 positives), with
thresholds selected on validation only; see `results/correctness_check.csv`:

| Ensemble | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Previous saved model | 10.62% | 11.76% | 11.16% | 0.0611 |
| Corrected retraining | 8.53% | 17.65% | 11.50% | 0.0643 |

These results verify execution, not a simultaneous precision/recall improvement or
statistical significance. Random Forest's F1 fell from 0.0926 to 0.0749. No settings
were changed in response to these test results. The full TabNet comparison was not
rerun; both edited notebooks were syntax-checked. The 18 regression tests passed,
including a short TabM training run and saved binary inference checks.
