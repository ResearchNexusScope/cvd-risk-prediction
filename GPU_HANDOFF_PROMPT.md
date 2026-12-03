# Handoff prompt — GPU retrain (copy everything below the line)

You are working on a **separate GPU computer**. Follow this exactly. Do NOT invent results, data, or files.

---

## PROMPT

Clone and retrain the cardiovascular risk project on this GPU machine, then report honest results.

### 0. Critical precondition — remote is behind local
Remote: `https://github.com/meenaraja181/Life-style-based-cardiovascular-risk-prediction.git`, branch `main`.
The local working tree has commits **ahead of origin/main** (`a7d5e6b`). The needed files (`train_all.py`, `decision_threshold.py`, `prepare_data.py --under-40`, `tabm_classifier.py`, `tabpack_integration.py`, `RESULTS.md`, `analyze_age_heart_disease.py`) are in local commit `99de9ac8e577721e40d3d1318a4d5af5febde0a5`.

```sh
git clone https://github.com/meenaraja181/Life-style-based-cardiovascular-risk-prediction.git
cd Life-style-based-cardiovascular-risk-prediction
git fetch origin
git checkout 99de9ac8e577721e40d3d1318a4d5af5febde0a5 2>/dev/null || echo "REMOTE IS BEHIND — ASK THE USER TO PUSH LOCAL main BEFORE CONTINUING"
```

If that commit (or `train_all.py`) is missing: **stop and ask the user to push**; do not improvise a replacement pipeline.

### 1. Raw data — not in the repo
The repo contains **no raw CSV**. Ask the user for the path to `CVD_cleaned.csv` (the compatible source; 19 columns: `General_Health, Checkup, Exercise, Heart_Disease, Skin_Cancer, Other_Cancer, Depression, Diabetes, Arthritis, Sex, Age_Category, Height_(cm), Weight_(kg), BMI, Smoking_History, Alcohol_Consumption, Fruit_Consumption, Green_Vegetables_Consumption, FriedPotato_Consumption`). Verify `n_rows=308854`, `Heart_Disease` in `{Yes,No}`, and that filtering `Age_Category` to `18-24/25-29/30-34/35-39` gives **73,209 rows** (matches the original under-40 source). **Never commit the raw CSV.**

### 2. Environment (record exact versions)
Use Python 3.11–3.13 with a CUDA build of torch. `requirements.txt` has minimum pins only; the CPU baseline used: python 3.14.7, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, torch 2.14.0+cpu, xgboost 3.4.1, catboost 1.2.10, lightgbm 4.7.0, pytorch-tabnet 4.1.0, tabm 0.0.3, tabpackage 0.0.1. Note: these are **not** identical to `requirements.txt` minimums — report your actual versions.

```sh
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Install a CUDA-matched torch build if `cuda.is_available()` is False. Report the GPU model.

### 3. Tests
```sh
python -m pytest test_model_correctness.py test_prepare_data.py -q
```
Expect **18 passed** on the CPU baseline. If failures are version-related, report them; do not weaken assertions to force a pass.

### 4. Enable GPU in the harness (small, explicit edits — keep a diff)
`train_all.py` was written CPU-only. Change only:
- `status['device']` → `'cuda'`
- `TabNetClassifier(..., device_name='cpu')` → `'cuda'`
- `TabMClassifier(..., device='cpu')` → `'cuda'`
- `make_tabpack_classifier(..., device='cpu')` → `'cuda'`
- optionally remove `torch.set_num_threads(4)` (CPU threading only)

Keep seed 42, `under_40_only=True`, `target='heart_disease'`, the same split, inner `Xstop` for early stopping, thresholds tuned on **validation only**. Do not touch test data for selection. Save the diff.

### 5. Run
```sh
python analyze_age_heart_disease.py <CVD_cleaned.csv>   # age/sex HD breakdown, saves results/age_heart_disease_breakdown.csv
python train_all.py <CVD_cleaned.csv> --output results/retrain_gpu_$(date +%Y%m%d_%H%M%S)
```
Verify `status.json`: all 10 models `complete`, `errors` empty (`Random Forest, SGD SVM, XGBoost, CatBoost, LightGBM, TabNet Baseline, Better TabNet, TabM, TabPack, Tree Ensemble`). Saved-model roundtrip check must pass.

### 6. Report (no fabrication)
- Exact GPU, torch/CUDA versions, package versions, runtime per model.
- Full `metrics.csv` table: precision/recall/F1/PR-AUC/ROC-AUC/Brier/threshold/TN/FP/FN/TP.
- Confusion matrices `[[TN,FP],[FN,TP]]`.
- Compare with CPU baseline `results/retrain_20261130_full/metrics.csv` **qualitatively only** — device + version differences mean not a controlled comparison. Do not claim improvement without it.
- **Honest caveats:** binary observed `heart_disease`, under-40 (~0.9% positive, 102 test cases), single split, no CV on this target, no CIs, **not clinical validation**, circular `risk` target is a separate older experiment. Expect F1-HD ~0.01–0.11; if GPU results differ, say so.
- If any model fails, report the traceback; do not fill in numbers.

### 7. Commit
Commit source edits + `RESULTS`/metrics summary if asked; **do not commit raw data, `.venv`, `models/`, `predictions/`, or large run dirs** unless explicitly asked. Do not push unless asked.
