# Handoff prompt — GPU retrain (copy everything below the line)

Saved in the public repo: `https://github.com/ResearchNexusScope/cvd-risk-prediction`.

---

## PROMPT

You are working on a **separate GPU computer**. Retrain the project's models and report honest, reproducible results. Do NOT invent data, results, or files.

### 0. Clone (public repo — no push needed)
```sh
git clone https://github.com/ResearchNexusScope/cvd-risk-prediction.git
cd cvd-risk-prediction
git log -1 --oneline
```
Verify these files exist: `train_all.py`, `prepare_data.py`, `decision_threshold.py`, `tabm_classifier.py`, `tabpack_integration.py`, `requirements.txt`, `RESULTS.md`, `GPU_HANDOFF_PROMPT.md`, `analyze_age_heart_disease.py`, `results/cpu_baseline_metrics.csv`. If any is missing, stop and report; don't improvise a replacement.

### 1. Raw data — NOT in the repo, never commit it
Ask the user for the path to **`CVD_cleaned.csv`** (public repo intentionally excludes raw data). Verify:
- shape **308,854 × 19**;
- `Heart_Disease` ∈ {`Yes`,`No`};
- filtering `Age_Category` to `18-24/25-29/30-34/35-39` gives **73,209 rows** (matches the original under-40 source).

### 2. Environment (record exact versions)
Python 3.11–3.13; CUDA-matched `torch`. `requirements.txt` has minimum pins only. CPU baseline versions (for context, not for copying): python 3.14.7, numpy 2.5.3, pandas 3.0.6, sklearn 1.9.1, torch 2.14.0+cpu, xgboost 3.4.1, catboost 1.2.10, lightgbm 4.7.0, pytorch-tabnet 4.1.0, tabm 0.0.3, tabpackage 0.0.1.
```sh
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```
If CUDA is unavailable, install the correct CUDA build first. Report GPU model + package versions.

### 3. Tests
```sh
python -m pytest test_model_correctness.py test_prepare_data.py -q
```
CPU baseline: **18 passed**. If version drift causes failures, report them; do not weaken assertions to force a pass.

### 4. Enable GPU (small explicit edits — keep a diff)
`train_all.py` was written CPU-only. Change only:
- `status['device']` → `'cuda'`;
- TabNet `device_name='cpu'` → `'cuda'`;
- TabM `device='cpu'` → `'cuda'`;
- TabPack `device='cpu'` → `'cuda'`;
- optionally remove `torch.set_num_threads(4)`.

Keep seed 42, `under_40_only=True`, `target='heart_disease'`, the same split, inner `Xstop` for early stopping, thresholds tuned on **validation only**. **Never tune on test.**

### 5. Run
```sh
python analyze_age_heart_disease.py <CVD_cleaned.csv>
python train_all.py <CVD_cleaned.csv> --output results/retrain_gpu_<timestamp>
```
Verify `status.json`: all 10 models `complete`, `errors` empty — Random Forest, SGD SVM, XGBoost, CatBoost, LightGBM, TabNet Baseline, Better TabNet, TabM, TabPack, Tree Ensemble. The saved-model roundtrip check must pass.

### 6. Report honestly
- GPU, torch/CUDA, package versions, per-model runtime.
- Full `metrics.csv`: precision/recall/F1/PR-AUC/ROC-AUC/Brier/threshold/TN/FP/FN/TP, plus `[[TN,FP],[FN,TP]]`.
- Compare qualitatively with committed `results/cpu_baseline_metrics.csv`. **Device + version differences mean this is not a controlled comparison** — don't claim improvement without evidence.
- Caveats: binary observed `heart_disease`, under-40 (~0.9% positive, **102 test** cases), single split, no CV on this target, no CIs, **not clinical validation**. The circular 3-class `risk` experiment in `RESULTS.md` is separate and older. Expect F1-HD ~0.01–0.11; if GPU differs, say so.
- If any model fails: report its traceback; never fill in numbers.

### 7. Commit
Commit source edits + a small results summary if asked. **Never commit raw data, `.venv/`, `models/`, `predictions/`, or generated run dirs.** Push only if explicitly asked.
