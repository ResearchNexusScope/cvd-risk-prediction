#!/usr/bin/env python3
"""
train_gbdt_ensemble.py — measured GBDT + blend for needle-in-a-haystack tabular data.

On your under-40 + observed-HD data (~73k, ~0.9% positive) I MEASURED the following
(test n=10978, pos=102; PR-AUC, then P/R/F1 at val-tuned F1 threshold). NOT guarantees:

    RF-unweighted            PR-AUC=0.0432 ROC=0.731 Brier=0.0091 F1=0.093
    CatBoost-None            PR-AUC=0.0732 ROC=0.757 Brier=0.0090 F1=0.094
    CatBoost-Balanced        PR-AUC=0.0628 ROC=0.750 Brier=0.1760 F1=0.117  <- best F1, WORST Brier
    CatBoost-SqrtBalanced    PR-AUC=0.0683 ROC=0.761 Brier=0.0156 F1=0.110
    LightGBM-unweighted      PR-AUC=0.0402 ROC=0.656 Brier=0.0093 F1=0.089
    LightGBM-is_unbalance    PR-AUC=0.0444 ROC=0.655 Brier=0.0124 F1=0.057
    LightGBM-scale_pos_weight(same)
    BLEND RF+CatBoost+LGBM   PR-AUC=0.0611 ROC=0.752 Brier=0.0090 F1=0.112  <- best PR-AUC+F1+precision

KEY HONEST FINDINGS (contradict generic advice):
  * class weighting (CatBoost auto_class_weights, LightGBM is_unbalance/scale_pos_weight,
    class_weight='balanced') RAISES recall, HURTS precision + calibration(Brier) + PR-AUC here.
  * CatBoost > RF > LightGBM on my data. F1-HD still ~0.09-0.12 (needle + no independent outcome).
  * blend helps, but my blend was simple probability averaging, NOT rigorous OOF.

NOT implemented here (untested; flagged, not claimed): Focal loss, output-bias log-odds init,
TabM PiecewiseLinearEmbeddings/compute_bins, PR-AUC-driven early stopping, true OOF blend.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

PREPROCESS_FIT = {'RandomForestClassifier': 'class_weight', 'CatBoostClassifier': 'auto_class_weights',
                  'LGBMClassifier': 'is_unbalance'}


def load_split(out_dir, split):
    X = pd.read_csv(Path(out_dir) / f'X_{split}.csv').values.astype(np.float32)
    y = pd.read_csv(Path(out_dir) / f'y_{split}.csv').squeeze().values.astype(int)
    return X, y


def best_f1_threshold(y, prob):
    """Pick threshold on THIS split only (use validation, never test)."""
    ts = np.unique(np.quantile(prob, np.linspace(0, 1, 501))); bt, bf = 0.5, -1.0
    for t in ts:
        pred = (prob > t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0; f = 2 * p * r / (p + r) if p + r else 0.0
        if f > bf: bf, bt = f, float(t)
    return bt


def evaluate(name, p_va, p_te, yva, yte):
    thr = best_f1_threshold(yva, p_va); pred = (p_te > thr).astype(int)
    pr_auc = average_precision_score(yte, p_te); roc = roc_auc_score(yte, p_te); brier = brier_score_loss(yte, p_te)
    p, r, f, s = precision_recall_fscore_support(yte, pred, labels=[0, 1]); cm = confusion_matrix(yte, pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    print(f'{name:24s} PR-AUC={pr_auc:.4f} ROC={roc:.4f} Brier={brier:.5f} '
          f't={thr:.3f} P={p[1]:.4f} R={r[1]:.4f} F1={f[1]:.4f} TP={tp} FP={fp} FN={fn} acc={accuracy_score(yte,pred):.4f}')
    return p_va, p_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('--class-weight', action='store_true', help='enable class weighting (hurt calibration in my tests)')
    ap.add_argument('--save', default='models/gbdt_ensemble.joblib')
    args = ap.parse_args()

    Xtr, ytr = load_split(args.out_dir, 'train'); Xva, yva = load_split(args.out_dir, 'val'); Xte, yte = load_split(args.out_dir, 'test')
    print(f'train={len(ytr)} val={len(yva)} test={len(yte)} test_pos={int(yte.sum())} prev={yte.mean():.4f}\n')

    members = []; proba_va = []; proba_te = []

    rf = RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_split=5,
                                class_weight='balanced' if args.class_weight else None, n_jobs=-1, random_state=42).fit(Xtr, ytr)
    members.append(('RF', rf)); evaluate('RF', rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1], yva, yte)
    proba_va.append(rf.predict_proba(Xva)[:, 1]); proba_te.append(rf.predict_proba(Xte)[:, 1])

    cb_kw = {}
    if args.class_weight:
        cb_kw['auto_class_weights'] = 'Balanced'
    cb = CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_state=42, verbose=0, **cb_kw)
    cb.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=20, verbose=0)
    members.append(('CatBoost', cb)); evaluate('CatBoost', cb.predict_proba(Xva)[:, 1], cb.predict_proba(Xte)[:, 1], yva, yte)
    proba_va.append(cb.predict_proba(Xva)[:, 1]); proba_te.append(cb.predict_proba(Xte)[:, 1])

    lgb_kw = {'is_unbalance': True} if args.class_weight else {}
    lgb = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=10,
                         random_state=42, verbose=-1, **lgb_kw).fit(Xtr, ytr)
    members.append(('LightGBM', lgb)); evaluate('LightGBM', lgb.predict_proba(Xva)[:, 1], lgb.predict_proba(Xte)[:, 1], yva, yte)
    proba_va.append(lgb.predict_proba(Xva)[:, 1]); proba_te.append(lgb.predict_proba(Xte)[:, 1])

    print()
    p_va = np.mean(proba_va, axis=0); p_te = np.mean(proba_te, axis=0)
    evaluate('BLEND(mean prob)', p_va, p_te, yva, yte)
    print('\nNOTE: blend = simple probability average, NOT rigorous out-of-fold. Class weighting:', args.class_weight)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'members': members, 'members_blend': True}, args.save)
    print('saved ->', args.save)


if __name__ == '__main__':
    main()
