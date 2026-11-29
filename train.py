#!/usr/bin/env python3
"""
train.py — train + honestly evaluate a model on artifacts from prepare_data.py.

    python prepare_data.py <raw.csv> --under-40 --target heart_disease --out-dir preprocessed_u40
    python train.py preprocessed_u40 --model rf --save models/hd_rf.joblib

Prints test confusion matrix + metrics + PR-AUC + calibration, picks NO threshold
on test (tune on val), saves model. NOT clinically validated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             average_precision_score, roc_auc_score, brier_score_loss,
                             precision_recall_fscore_support)

try:
    import xgboost as xgb
    _XGB = True
except Exception:
    _XGB = False


def load_split(out_dir: Path, split: str):
    X = pd.read_csv(out_dir / f'X_{split}.csv').values.astype(np.float32)
    y = pd.read_csv(out_dir / f'y_{split}.csv').squeeze().values.astype(int)
    return X, y


def best_f1_threshold(y, prob, pos_label):
    """Pick threshold on THIS split to maximize F1 for pos_label (never use test!)."""
    if len(np.unique(y)) < 2:
        return 0.5
    ts = np.unique(np.quantile(prob, np.linspace(0, 1, 501)))
    best_t, best_f1 = 0.5, -1.0
    for t in ts:
        pred = (prob > t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', help='preprocessed dir from prepare_data.py')
    ap.add_argument('--model', choices=['rf', 'xgb'], default='rf')
    ap.add_argument('--class-weight', default=None, help='balanced | None')
    ap.add_argument('--save', default=None, help='save trained model + threshold here')
    ap.add_argument('--pos-label', type=int, default=1, help='positive class for binary metrics')
    ap.add_argument('--n-estimators', type=int, default=300)
    args = ap.parse_args()

    out = Path(args.out_dir)
    Xtr, ytr = load_split(out, 'train'); Xva, yva = load_split(out, 'val'); Xte, yte = load_split(out, 'test')
    n_classes = len(np.unique(ytr))
    cw = 'balanced' if args.class_weight == 'balanced' else None

    if args.model == 'rf':
        model = RandomForestClassifier(n_estimators=args.n_estimators, max_depth=15, min_samples_split=5,
                                       class_weight=cw, n_jobs=-1, random_state=42)
    else:
        if not _XGB:
            raise SystemExit('xgboost not installed')
        sw = None
        if cw == 'balanced':
            from sklearn.utils.class_weight import compute_class_weight
            w = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
            sw = np.array([w[int(y)] for y in ytr])
        model = xgb.XGBClassifier(objective='binary:logistic' if n_classes == 2 else 'multi:softprob',
                                  num_class=None if n_classes == 2 else n_classes, n_estimators=400,
                                  learning_rate=0.05, max_depth=6, tree_method='hist', random_state=42)
        model.fit(Xtr, ytr, sample_weight=sw)
        # xgb already fit
        return _evaluate_and_save(model, Xtr, ytr, Xva, yva, Xte, yte, args, n_classes, prefit=True)

    model.fit(Xtr, ytr)
    return _evaluate_and_save(model, Xtr, ytr, Xva, yva, Xte, yte, args, n_classes, prefit=True)


def _evaluate_and_save(model, Xtr, ytr, Xva, yva, Xte, yte, args, n_classes, prefit=True):
    pos = args.pos_label
    proba_va = model.predict_proba(Xva); proba_te = model.predict_proba(Xte)

    if n_classes == 2:
        p_va = proba_va[:, 1]; p_te = proba_te[:, 1]
        yva_bin = (yva == pos).astype(int); yte_bin = (yte == pos).astype(int)
        thr = best_f1_threshold(yva_bin, p_va, pos)        # tuned on VALIDATION only
        pred_te = (p_te > thr).astype(int)
        auc = roc_auc_score(yte_bin, p_te); ap = average_precision_score(yte_bin, p_te); brier = brier_score_loss(yte_bin, p_te)
        cm = confusion_matrix(yte_bin, pred_te)
        print(f'\n=== {args.model} | n_classes=2 | class_weight={args.class_weight} | threshold(tuned on val)={thr:.4f} ===')
        print(f'train={len(ytr)} val={len(yva)} test={len(yte)} | test positives={int(yte_bin.sum())} | prevalence={yte_bin.mean():.4f}')
        print(f'AUC={auc:.4f} PR-AUC={ap:.4f} Brier={brier:.5f} accuracy={accuracy_score(yte_bin,pred_te):.4f}')
        print('confusion matrix [[TN FP][FN TP]]:'); print(cm)
        p, r, f, s = precision_recall_fscore_support(yte_bin, pred_te, labels=[0, 1])
        print(f'pos: precision={p[1]:.4f} recall={r[1]:.4f} F1={f[1]:.4f} | macro-F1={f.mean():.4f}')
    else:
        pred_te = model.predict(Xte)
        print(f'\n=== {args.model} | n_classes={n_classes} | class_weight={args.class_weight} ===')
        print(f'train={len(ytr)} val={len(yva)} test={len(yte)}')
        print(classification_report(yte, pred_te, digits=4))
        print('confusion matrix:'); print(confusion_matrix(yte, pred_te))
        acc = accuracy_score(yte, pred_te); print('accuracy', round(acc, 4))

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        payload = {'model': model, 'n_classes': n_classes}
        if n_classes == 2:
            payload['threshold'] = thr
        joblib.dump(payload, args.save)
        print('saved model ->', args.save)


if __name__ == '__main__':
    main()
