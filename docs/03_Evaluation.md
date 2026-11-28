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
  leakage-free inner early-stop; note repeated blocks aren't fully independent. On the
  original 3-fold run only RF vs SVM was significant; re-run on the 10-block version to
  confirm. No current outputs are stored (cleared pending regeneration).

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
- **"Better TabNet" is not shown to be better** than Random Forest.
- `docs/01`'s SMOTE claim is false; `docs/02`'s "Support Vector Machine" naming is loose.
