# GPU retrain results (uploaded 2026-12-06)

> **Honest status:** these are single-split research results, not clinical validation.
> Trained models (`models/*.joblib`) are **not committed** (too large).
> Raw datasets are in `datasets/`; per-run processed splits (`data/`), predictions
> (`predictions/`), metrics/logs/status/notebooks and source snapshots are in
> `results/gpu_runs/<run>/`. Local absolute paths from the GPU machine were redacted.

## Runs (all `device=cuda`, seed recorded below)

| Run dir | dataset | cohort | seed | status |
|---|---|---|---|---|
| `retrain_gpu_20261205_124500` | BRFSS `CVD_cleaned.csv` | **under-40** (test pos=102) | 42 | complete |
| `retrain_gpu_full_20261205_133000` | BRFSS full | all ages (test pos=3746) | 42 | complete |
| `retrain_gpu_full_seed7_20261205_140000` | BRFSS full | all ages (pos=3746) | 7 | complete |
| `retrain_gpu_full_seed123_20261205_154000` | BRFSS full | all ages (pos=3746) | 123 | complete |
| `retrain_tabpack_ablation_20261205_161000` | BRFSS full | all ages (pos=3746) | 123 | complete; TabPack ablation |
| `retrain_combined_brfss_nhanes_20261206_163000` | BRFSS+NHANES combined | under-40 (75,219 rows) | 123 | **PARTIAL — no metrics, aborted before training** |
| `retrain_combined_brfss_nhanes_20261206_163500` | BRFSS+NHANES combined | under-40 (test pos=280) | 123 | complete |

## Headline by run (best F1, PR-AUC, ROC-AUC on test)

| Run | best F1 (model) | best PR-AUC (model) | best ROC-AUC (model) |
|---|---|---|---|
| under-40 BRFSS (seed42) | 0.090 (XGBoost) | 0.077 (CatBoost) | 0.770 (TabPack) |
| full BRFSS seed42 | 0.373 (XGBoost) | 0.312 (TabPack) | 0.839 (TabPack) |
| full BRFSS seed7 | 0.373 (XGBoost / Tree Ensemble) | 0.311 (TabPack) | 0.839 (CatBoost / TabPack) |
| full BRFSS seed123 | 0.373 (TabPack) | 0.313 (TabPack) | 0.839 (TabPack) |
| TabPack ablation | 0.373 (Tree Ensemble) | 0.312 (TabPack) | 0.839 (TabPack) |
| **combined BRFSS+NHANES under-40** | **0.698 (CatBoost)** | **0.702 (TabM)** | **0.905 (TabM)** |

## What changed vs CPU baseline

- `train_all.py` updated to the **exact source used by the final combined run**: CUDA, seed=123,
  TabPack `n_models=16`, `max_epochs=60`, no CPU thread cap. All other source files are byte-identical.
- `results/cpu_baseline_metrics.csv` remains the CPU under-40 BRFSS-only baseline for comparison.

## Critical caveats (do not skip)

1. **The combined run uses a DIFFERENT dataset**, not the original BRFSS-only source: 308,854 BRFSS rows
   + 27,493 NHANES rows → 336,347 rows, then 23,284 duplicates removed and under-40 filter → ~74,605 rows.
   The label was **harmonized** from BRFSS self-reported CVD vs NHANES summed clinical indicators.
   **Do not claim the F1 jump is a model improvement.** It is mostly more/different positives
   (test positives 280 vs 102) and different outcome semantics.
2. **Single split, no CV/CI on these targets.** Thresholds were tuned on validation only; test untouched.
3. **Class weighting was used in the harness** (RF/SGD/XGB/TabM balanced); class weighting raised recall
   but hurt precision/calibration on the earlier CPU runs. Brier for RF/SVM/TabM is high in full runs.
4. **One partial run is explicitly labelled failed** (`...163000`): no metrics were produced; kept for audit only.
5. **Not clinical validation.** No external/temporal validation; not a calibrated clinical tool.

## Provenance

See `DATASET_SOURCES.md` (sanitized): BRFSS-derived `CVD_cleaned.csv` (Kaggle `alphiree/...`, 2021 BRFSS),
plus NHANES 2017–23 (Kaggle `ahiduzzaman28/...`). The combined CSV itself is **not** in this repo.
