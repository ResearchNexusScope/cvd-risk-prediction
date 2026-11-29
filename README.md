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
- **`v1/model_tabnet.ipynb` fine-tuning uses test-set tuning**; the **consolidated notebook
  is leakage-free**. `plots/` scraped from `v1` is biased.
- Not a validated clinical decision-support tool.

## Final results

**`comprehensive_model_comparison.ipynb`** — 5 models, leakage-free **5×2 repeated CV +
Nemenyi**, corrected High-risk AUC, **Brier + ECE calibration**, `paper_plots/`. Generated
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
python prepare_data.py dataset_under_40.csv --out-dir preprocessed              # 3-class circular 'risk'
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
