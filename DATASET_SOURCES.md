# Dataset provenance (from the uploaded GPU run bundle)

**Raw data is NOT committed in this repo.** These are the sources recorded by the GPU machine.

## 1. Primary BRFSS dataset — `CVD_cleaned.csv`

- **Kaggle:** `alphiree/cardiovascular-diseases-risk-prediction-dataset`
- URL: https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset
- Size 32,453,765 bytes; **308,854 rows × 19 columns**
- Outcome: `Heart_Disease` ∈ {`Yes`, `No`} (self-reported CVD)
- Columns: `General_Health, Checkup, Exercise, Heart_Disease, Skin_Cancer, Other_Cancer,
  Depression, Diabetes, Arthritis, Sex, Age_Category, Height_(cm), Weight_(kg), BMI,
  Smoking_History, Alcohol_Consumption, Fruit_Consumption, Green_Vegetables_Consumption,
  FriedPotato_Consumption`
- Under-40 filter (18-24/25-29/30-34/35-39) → **73,209 rows** before dedup, **73,185** after.

## 2. Secondary NHANES CVD dataset (2017–2023)

- **Kaggle:** `ahiduzzaman28/nhanes-cvd-raw-data-2017-23`
- URL: https://www.kaggle.com/datasets/ahiduzzaman28/nhanes-cvd-raw-data-2017-23
- Raw file `Nhanes_cvd_raw.csv`: 7,681,649 bytes; **27,493 rows × 47 columns**
- Indicators: `Congestive, Coronary, Heart_attack, Stroke, Angina` + clinical measures (`Age`, `BMI`, etc.)
- Merge rule: `Heart_Disease = Yes` if any indicator > 0.5, else `No`; `Age` mapped to BRFSS-style `Age_Category`.

## 3. Combined dataset used in the last GPU retrain

- `CVD_cleaned_brfss_nhanes_combined.csv`: **336,347 rows × 19 columns** (not committed)
- 23,284 duplicates removed; under-40 filter → ~74,605 rows; test positives = 280.
- Run: `results/gpu_runs/retrain_combined_brfss_nhanes_20261206_163500/`

## 4. Caveats

- **Different outcome semantics:** BRFSS self-reported CVD vs NHANES summed clinical indicators were
  harmonized into one binary label. Results from the combined run are **not directly comparable**
  to BRFSS-only runs.
- Source Kaggle license for BRFSS file: **CC0: Public Domain** (as displayed on the dataset page).
