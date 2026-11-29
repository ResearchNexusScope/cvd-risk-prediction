# 02. Model Training

Models compare baselines against TabNet. **Note:** on a leakage-free 5×2 CPU run, **Random
Forest has the best accuracy/CV rank, is ~1000× faster, and no model significantly
outperforms it (Nemenyi)**; RF is significantly better than Better TabNet & SVM. But
**TabNet Baseline wins High-risk AUC + Brier + calibration**. The narrative of blanket
deep-learning superiority is not supported. See `docs/03_Evaluation.md`.

The **authoritative comparison is `comprehensive_model_comparison.ipynb`**, generated from
`v1/build_notebook.py`. The `v1/` notebooks below are an earlier, smaller pipeline.

## Baseline Machine Learning Models

1. **Random Forest (`v1/model_random_forest.ipynb`)**
   - Ensemble of decision trees; strong baseline for tabular data.
2. **SVM-linear (`v1/model_svm.ipynb`)**
   - **Not a kernel SVM.** It is `SGDClassifier(loss='modified_huber')`, a *linear*
     approximation. (In the consolidated notebook this model is labelled "SVM".)
   - Relies on the Z-score normalisation applied in preprocessing.
3. **XGBoost (`v1/model_xgboost.ipynb`)**
   - Gradient boosting; CPU-or-CUDA; highly performant on tabular data.

## Deep Learning Models

1. **TabNet Baseline (`v1/model_tabnet.ipynb`)**
   - TabNet classifier; sequential attention; interpretable feature masks.
2. **"Better" / Fine-Tuned TabNet (`v1/better_tabnet.py`)**
   - Larger capacity (`n_d=n_a=64`, `n_steps=5`, `mask_type='entmax'`, `lambda_sparse=1e-4`),
     batch 1024; early stopping.
   - **Known issue in `v1/model_tabnet.ipynb` fine-tuning (test-set tuning):** it early-stops
     and selects best epoch on `eval_set=[(X_test, y_test)]`, then reports accuracy on the
     same test set, and `v1/create_comparison_graphs.py` scrapes those "Fine-tuned" numbers.
     Treat `v1` fine-tuned TabNet results as **not** unbiased. **The consolidated notebook
     is leakage-free** — it early-stops on the separate `X_val`, never `X_test`.

## Notes

- Original docs referenced `preprocessing.ipynb`, `model_*.ipynb`, `better_tabnet.py`, and
  `create_comparison_graphs.py` at repo root; these actually live in `v1/`.
- Consolidated notebook uses `RepeatedStratifiedKFold(5×2)`, leakage-free inner early-stop,
  CPU-or-CUDA, seeds=42. **No model artifacts are saved** in `v1` `models/`; the `models/`
  directory referenced in `README.md` is not in the repo.
