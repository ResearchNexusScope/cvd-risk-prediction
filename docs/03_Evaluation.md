# 03. Evaluation and Results

Evaluation must reflect the **1.2% High-risk** minority. **Overall accuracy is not a
sufficient indicator**, and on this project accuracy ~99% coexists with weak High-risk
detection (High-risk recall ~4–29%) because the label is partly circular (see `docs/01`).

## Metrics Used

The **consolidated notebook** (`comprehensive_model_comparison.ipynb`) reports:
- **Accuracy** — raw correct rate (dominated by the majority classes).
- **Binary High-risk AUC** — `roc_auc_score(y_test==2, P(High))`, i.e. **High vs rest**.
  This replaces the earlier multi-class one-vs-rest AUC (~0.92), which averaged three
  problems and hid weak minority discrimination. Binary AUC is ~0.79. The ROC figure and
  the printed number share one source and cannot diverge. (The `v1/` notebooks still print
  multi-class **OvR AUC**; the two definitions are not interchangeable.)
- **Precision / Recall / F1 (macro)** + **High-risk recall** + confusion matrices.
- **Calibration**, quantified for High risk: **Brier score** + 10-bin **ECE**, saved to
  `paper_plots/calibration_table.csv`. (`brier_score_loss` was previously imported but
  unused.) High-risk calibration is expected to be poor on 136 test positives.
- **Significance**: 5×2 repeated stratified CV → **Nemenyi** post-hoc; only blocks from a
  leakage-free inner early-stop; note repeated blocks aren't fully independent. **Leakage-
  free 5×2 CPU run (10 blocks):** mean-rank RF 1.0 < XGB 2.8 < TabNet-Base 2.9 < Better
  3.3 < SVM 5.0. Significant pairs: RF>SVM, RF>Better-TabNet, SVM<XGB, SVM<TabNet-Base.
  **No model beats RF**; nothing sig. vs TabNet-Baseline. RF best accuracy, TabNet-Baseline
  best High-risk AUC/Brier/calibration. Results in `comprehensive_model_comparison.executed.ipynb`.

## Comparison Visualization

- **Consolidated:** `paper_plots/` (ROC, PR, calibration + table, confusion matrices,
  training curves, feature importance, SHAP, Nemenyi), generated in-notebook.
- **`v1/create_comparison_graphs.py` / `v1/create_advanced_graphs.py`:** scrape metrics from
  `v1/*.ipynb` outputs with regex. **They preferentially read "Fine-tuned Accuracy /
  ROC-AUC"** and the last macro-avg, which for `v1/model_tabnet.ipynb` are **test-set-tuned**
  → outputs in `plots/` are biased. Prefer the consolidated notebook.
- The regex uses unescaped `(0.\d+)`; outputs must match its expected phrasing.

## Interpretability

TabNet provides feature masks; RF/XGBoost provide `feature_importances_`; **SHAP** (XGBoost,
High risk) on a subset. **Caveat:** interpretability is hollow when the label is circular
(`docs/01`) — it reveals the constructed rule, not clinical insight.

## Honest claim check

- ~99% accuracy reflects constructed-label reconstruction + class imbalance, not clinical
  skill; **do not claim "clinical decision support"** or "trustworthy" without an
  independent outcome, external validation, and confidence intervals on a 136-positive test set.
- **"Better TabNet" is not shown to be better** than Random Forest (RF is significantly
  better by CV, Nemenyi, accuracy, recall; Better only edges it on Brier).
- `docs/01`'s SMOTE claim is false; `docs/02`'s "Support Vector Machine" naming is loose.
