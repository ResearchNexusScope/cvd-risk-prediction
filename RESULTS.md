# Results (honest, measured)

> **Not clinically validated.** Everything here is on this repo's data. Keep **circular
> target** vs **non-circular** separate. Confidence intervals are NOT provided; repeated-CV
> spread is not the same as a CI. CPU-only runs here; not bit-reproducible across CPU/GPU.
> No fabricated numbers; every figure is from a committed cell / printed output / saved CSV.

**Reproduce:** `python prepare_data.py …`, `python train.py …`, `python train_gbdt_ensemble.py …`,
`python -m pytest` (10 passed), execute `comprehensive_model_comparison.ipynb`.
**Machine-readable:** `results/key_metrics.csv`, `paper_plots/calibration_table.csv`,
`paper_plots/confusion_matrices.png`, `comprehensive_model_comparison.executed.ipynb`.

---

## A. Consolidated notebook — 3-class CIRCULAR `Risk_Level` (shipped `preprocessed/`, test n=10978; Low=7669/Mod=3173/High=136)

Executed `comprehensive_model_comparison.executed.ipynb`, CPU, leakage-free **5×2 repeated CV (10 blocks)**, `seed=42`. (`dea552b`.)

### Test set (held out)
| Model | Acc | High-Risk AUC (binary High vs rest) | Brier-High | High-Recall |
|---|---|---|---|---|
| Random Forest | 0.9880 | 0.7918 | 0.01572 | 0.272 |
| SVM (linear `SGDClassifier`, not kernel) | 0.9378 | 0.7966 | 0.02632 | 0.037 |
| XGBoost | 0.9832 | 0.7782 | 0.01634 | 0.287 |
| TabNet Baseline | 0.9879 | 0.8080 | 0.00935 | 0.257 |
| Better TabNet | 0.9856 | 0.7801 | 0.01078 | 0.169 |

### 5×2 repeated CV accuracy (10 blocks) + rank
| Model | CV mean ± sd | rank |
|---|---|---|
| Random Forest | **0.9892 ± 0.0006** | **1.0** |
| XGBoost | 0.9864 ± 0.0006 | 2.8 |
| TabNet Baseline | 0.9861 ± 0.0016 | 2.9 |
| Better TabNet | 0.9859 ± 0.0016 | 3.3 |
| SVM | 0.9311 ± 0.0059 | 5.0 |

### Nemenyi post-hoc (10 blocks) — significant pairs
RF>SVM, RF>Better-TabNet, SVM<TabNet-Base, SVM<XGBoost. **No model beats RF.** Nothing sig. vs TabNet-Baseline.
(RF best accuracy; **TabNet Baseline best High-AUC + Brier + calibration**; "Better TabNet" not better.)

### Calibration table (High risk) — `paper_plots/calibration_table.csv`
See committed CSV. ECE-10 + Brier + mean predicted vs observed P(High)=0.0124. (TabNet Baseline best Brier/ECE; RF/XGB/SVM ECE higher.)

### Confusion matrices (3×3, circular) — `paper_plots/confusion_matrices.png`
Low/Mod/High. **High recall ~0.04–0.34, High-F1 ~0.41.** (Numbers in image; not re-printed here to avoid transcription error.)

---

## B. Under-40 + NON-CIRCULAR observed `heart_disease` (`CVD_cleaned.csv` → `prepare_data.py --under-40 --target heart_disease`, `preprocessed_u40`; test n=10978; actual HD=102; prev=0.0093)

### GBDT + blend (`train_gbdt_ensemble.py`; threshold tuned on validation; PR-AUC tracked)
| Model | PR-AUC | ROC | Brier | P(HD) | R(HD) | F1-HD | TN | FP | FN | TP | acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.0432 | 0.7308 | 0.0091 | 0.088 | 0.098 | 0.093 | 10772 | 104 | 92 | 10 | 0.982 |
| CatBoost | 0.0732 | 0.7565 | 0.0090 | 0.066 | 0.167 | 0.094 | 10634 | 242 | 85 | 17 | 0.970 |
| LightGBM | 0.0402 | 0.6558 | 0.0093 | 0.059 | 0.177 | 0.089 | 10590 | 286 | 84 | 18 | 0.966 |
| **BLEND** (mean prob) | 0.0611 | 0.7517 | 0.0090 | **0.106** | 0.118 | **0.112** | 10775 | 101 | 90 | 12 | 0.983 |

**Honest headline:** ~98% accuracy but actual-HD prevalence ~0.9%; **F1-HD ~0.09–0.11, recall ~0.1–0.18, precision ~0.06–0.11, PR-AUC ~0.04–0.07.** accuracy ≠ detection. `machine-readable: results/key_metrics.csv`.

### Confusion matrix per model (`[[TN,FP],[FN,TP]]`, order = rows actual / cols predicted)
```
Random Forest  [[10772,104],[92,10]]
CatBoost       [[10634,242],[85,17]]
LightGBM       [[10590,286],[84,18]]
BLEND          [[10775,101],[90,12]]
```

---

## C. TabM + TabPack trials (CIRCULAR shipped 3-class `risk`, test n=10978, High=136)

### TabM (my `tabm_classifier.py`; CPU; inner early-stop; ~743 s)
- class-weighted, num_embeddings=none, 80 ep: **acc=0.9731 HighAUC=0.8214 Brier=0.0286 ECE=0.089 HighRecall=0.338**
- confusion `[[7574,13,82],[23,3063,87],[41,49,46]]`. **class-weighted**; not CV-integrated. 

### TabPack (official `tabpackage` `TabPackClassifier`; CPU; `n_models=8`, `max_epochs=30`, `extra_set=X_val`, ~1094 s)
- unweighted, defaults (cosine embeddings, muon-adamw): **acc=0.9893 HighAUC=0.8439 Brier=0.0091 ECE=0.0029 HighRecall=0.272**
- confusion `[[7669,0,0],[15,3155,3],[43,56,37]]`. **Best on my runs.** Not in leakage-free CV. `extra_set=X_val` for early-stop + ensemble selection (test untouched).

> Not apples-to-apples: TabM class-weighted vs TabPack unweighted vs earlier 10-block RF/TabNet; **circular label**. 

---

## D. Controlled findings (proof, not promises)

1. **Circularity inflates everything.** Circular 3-class `risk`: acc ~0.99, F1-High ~0.4. Non-circular observed `heart_disease` + under-40: acc ~0.98 but F1-HD ~0.09. Circularity was tautology. (`assign_risk()` builds label from retained features; `Heart_Disease` dropped.)
2. **Recall↔precision tradeoff.** RF sweep on circular High: t 0.5→0.005 recall 0.27→0.97, precision →0.016. Can't raise both; F1 cap ~0.4 (circular) / ~0.1 (non-circular under-40).
3. **Class weighting.** `class_weight='balanced'` / CatBoost `auto_class_weights` / LightGBM `is_unbalance`+`scale_pos_weight`: **recall↑, precision↓, Brier↑, PR-AUC not better** on my data. Unweighted RF: precision 0.567 vs 0.236 (full). **Hurts calibration.**
4. **NOT bad backprop.** If training converges, recall isn't about gradient quality. NOT total N per se — **few positives + prevalence + AUC + threshold + weighting.**
5. **More epochs.** CatBoost sweep 50→3000: **trees_used caps 140**, PR-AUC flat 0.0732. Early stopping overrides; converged. No effect.
6. **No SMOTE on saved data.** `prepare_data.py` no SMOTE; consolidated **TabNet Baseline uses in-training `ClassificationSMOTE`**; original docs falsely claimed SMOTE.
7. **Not under-40-restricted full set** `CVD_cleaned.csv` full (n=46317, prev=0.081, AUC~0.83) > under-40 (n=10978, prev=0.0093, AUC~0.73). More data helps, not sufficient.
8. **Models.** TabPack + TabM + CatBoost + GBDT + blend tried; **still cap**. (LightGBM weaker here.)
9. **No saved model artifacts in repo for the paper**; my `train.py`/`train_gbdt_ensemble.py` save to `models/` (generated, not committed).

---

## E. Caveats

- **Circular label** unless `--target heart_disease`. **No independent outcome.**
- **No raw `dataset_under_40.csv`.** `CVD_cleaned.csv` is **compatible-not-identical** (73,185 match after under-40 filter + sizes match; not byte-identical; **not** confirmed T2DM-filtered).
- **No clinical validation**, no external test, no temporal split, no CIs on test. 
- CPU-only; no CUDA; seeds=42; CPU/GPU TabNet/TabM may differ. 
- `prepare_data.py` tested on **synthetic** data (10 passed); real-data run verified manually. 
