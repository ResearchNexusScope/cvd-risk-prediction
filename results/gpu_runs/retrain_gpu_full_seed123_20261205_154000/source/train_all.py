"""Retrain every supported model on corrected binary data, preserving prior runs."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from decision_threshold import best_f1_threshold, predict_saved
from prepare_data import prepare


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text); stream.flush()
    def flush(self):
        for stream in self.streams: stream.flush()


def run(raw, output):
    output.mkdir(parents=True, exist_ok=False)
    for sub in ['models', 'predictions', 'source']: (output / sub).mkdir()
    for name in ['train_all.py', 'prepare_data.py', 'decision_threshold.py', 'tabm_classifier.py', 'tabpack_integration.py', 'requirements.txt']:
        shutil.copy2(name, output / 'source' / name)
    with (output / 'training.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            execute(raw, output)


def execute(raw, output):
    torch.manual_seed(123)
    np.random.seed(123)
    names = ['Random Forest', 'SGD SVM', 'XGBoost', 'CatBoost', 'LightGBM',
             'TabNet Baseline', 'Better TabNet', 'TabM', 'TabPack', 'Tree Ensemble']
    status = dict(started=datetime.now().isoformat(), output=str(output.resolve()),
                  target='observed Heart_Disease, under 40', device='cuda', seed=123,
                  models={name: 'pending' for name in names}, errors={})
    rows = []
    def persist():
        (output / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        if rows:
            table = pd.DataFrame(rows)
            table.to_csv(output / 'metrics.csv', index=False)
            columns = ['model', 'precision', 'recall', 'f1', 'average_precision', 'roc_auc', 'threshold']
            lines = [' | '.join(columns), ' | '.join(['---'] * len(columns))]
            for row in rows:
                lines.append(' | '.join(str(row[k]) if isinstance(row[k], str) else f'{row[k]:.4f}' for k in columns))
            notebook = nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_markdown_cell('# Full corrected retraining\n\n'+
                    'Observed heart disease, under 40. Fixed train/validation/test split; '+
                    'early stopping uses training-only holdouts, thresholds use validation only. '+
                    'These are single-split research results, not clinical validation. '+
                    'This run retrains each model once; it does not repeat the legacy circular-target CV experiment.\n\n'+
                    '**Progress:** '+json.dumps(status['models'])+'\n\n'+ '\n'.join(lines)),
                nbformat.v4.new_code_cell("import pandas as pd\nfrom pathlib import Path\nrun_dir = Path("+repr(str(output.resolve()))+")\npd.read_csv(run_dir / 'metrics.csv')")])
            nbformat.write(notebook, output / 'results.ipynb')
    persist()
    print('OUTPUT:', output.resolve(), flush=True)
    data = prepare(raw, output / 'data', target='heart_disease', under_40_only=False)
    Xtr, Xva, Xte = [X.to_numpy(dtype=np.float32) for X in (data.X_train, data.X_val, data.X_test)]
    ytr, yva, yte = [y.to_numpy(dtype=int) for y in (data.y_train, data.y_val, data.y_test)]
    Xfit, Xstop, yfit, ystop = train_test_split(Xtr, ytr, test_size=.15, stratify=ytr, random_state=123)
    status['sizes'] = dict(train=len(ytr), validation=len(yva), test=len(yte), test_positive=int(yte.sum()))
    import importlib.metadata as metadata
    status['versions'] = {'python': platform.python_version()}
    for package in ['numpy', 'pandas', 'scikit-learn', 'torch', 'xgboost', 'catboost', 'lightgbm', 'pytorch-tabnet', 'tabm', 'tabpackage']:
        status['versions'][package] = metadata.version(package)
    members = {}
    def finish(name, model, elapsed, config, ensemble=False):
        slug = name.lower().replace(' ', '_')
        if ensemble:
            pva = np.mean([m.predict_proba(Xva)[:, 1] for _, m in model], axis=0)
            pte = np.mean([m.predict_proba(Xte)[:, 1] for _, m in model], axis=0)
            payload = dict(members=model, members_blend=True)
        else:
            positive = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
            pva, pte = model.predict_proba(Xva)[:, positive], model.predict_proba(Xte)[:, positive]
            payload = dict(model=model)
        threshold = best_f1_threshold(yva, pva)
        pred = (pte >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        payload.update(threshold=threshold, threshold_operator='>=', pos_label=1, negative_label=0,
                       n_classes=2, feature_names=data.feature_names, preprocessing_directory='../data', config=config)
        path = output / 'models' / (slug+'.joblib')
        joblib.dump(payload, path)
        restored = joblib.load(path)
        assert np.array_equal(predict_saved(restored, Xte[:32]), pred[:32]), 'Saved-model roundtrip mismatch'
        pd.DataFrame(dict(actual=yte, probability=pte, prediction=pred)).to_csv(output / 'predictions' / (slug+'.csv'), index=False)
        row = dict(model=name, precision=precision_score(yte, pred, zero_division=0),
                   recall=recall_score(yte, pred), f1=f1_score(yte, pred),
                   average_precision=average_precision_score(yte, pte), roc_auc=roc_auc_score(yte, pte),
                   brier=brier_score_loss(yte, pte), threshold=threshold,
                   tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), training_seconds=elapsed)
        rows.append(row)
        status['models'][name] = 'complete'
        persist()
        print('COMPLETE', json.dumps(row), flush=True)

    for name in names:
        status['models'][name] = 'training'; persist()
        print('\nSTART', name, datetime.now().isoformat(), flush=True)
        start = time.monotonic()
        try:
            if name == 'Random Forest':
                model = RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_split=5,
                                               class_weight='balanced', n_jobs=4, random_state=123).fit(Xtr, ytr)
            elif name == 'SGD SVM':
                model = SGDClassifier(loss='modified_huber', alpha=.001, class_weight='balanced',
                                      max_iter=2000, n_jobs=4, random_state=123).fit(Xtr, ytr)
            elif name == 'XGBoost':
                from xgboost import XGBClassifier
                model = XGBClassifier(n_estimators=400, learning_rate=.05, max_depth=6,
                                      objective='binary:logistic', tree_method='hist', n_jobs=4, random_state=123)
                model.fit(Xtr, ytr, sample_weight=compute_sample_weight('balanced', ytr))
            elif name == 'CatBoost':
                from catboost import CatBoostClassifier
                config = dict(iterations=400, learning_rate=.05, depth=6, random_seed=123,
                              thread_count=4, verbose=False, allow_writing_files=False)
                model = CatBoostClassifier(**config).fit(Xfit, yfit, eval_set=(Xstop, ystop), early_stopping_rounds=20)
                config['iterations'] = model.best_iteration_ + 1
                model = CatBoostClassifier(**config).fit(Xtr, ytr)
            elif name == 'LightGBM':
                from lightgbm import LGBMClassifier
                model = LGBMClassifier(n_estimators=400, learning_rate=.05, num_leaves=63,
                                       min_child_samples=10, n_jobs=4, verbosity=-1, random_state=123).fit(Xtr, ytr)
            elif name in ['TabNet Baseline', 'Better TabNet']:
                from pytorch_tabnet.tab_model import TabNetClassifier
                from pytorch_tabnet.augmentations import ClassificationSMOTE
                baseline = name == 'TabNet Baseline'
                model = TabNetClassifier(n_d=32 if baseline else 64, n_a=32 if baseline else 64,
                                         n_steps=4 if baseline else 5, gamma=1.3 if baseline else 1.5,
                                         optimizer_fn=torch.optim.Adam,
                                         optimizer_params={'lr': .002 if baseline else .001},
                                         mask_type='sparsemax' if baseline else 'entmax', seed=123,
                                         device_name='cuda', verbose=10)
                model.fit(Xfit, yfit, eval_set=[(Xstop, ystop)], eval_name=['stop'], eval_metric=['logloss'],
                          max_epochs=80 if baseline else 120, patience=15 if baseline else 20,
                          batch_size=512 if baseline else 1024, virtual_batch_size=128,
                          weights=0, drop_last=False,
                          augmentations=ClassificationSMOTE(p=.2) if baseline else None)
                (output / 'models' / (name.lower().replace(' ', '_')+'_history.json')).write_text(
                    json.dumps(dict(model.history.history), default=float), encoding='utf-8')
            elif name == 'TabM':
                from tabm_classifier import TabMClassifier
                model = TabMClassifier(class_weight='balanced', max_epochs=200, patience=20, random_state=123,
                                       device='cuda', verbose=1).fit(Xtr, ytr)
            elif name == 'TabPack':
                from tabpack_integration import make_tabpack_classifier, tabpack_fit
                model = make_tabpack_classifier(n_models=8, max_epochs=30, device='cuda', random_state=123,
                                                print_progress=True, eval_metrics=['log_loss'],
                                                eval_criterion_metric='log_loss')
                tabpack_fit(model, Xfit, yfit, X_val=Xstop, y_val=ystop)
            else:
                model = [(key, members[key]) for key in ['Random Forest', 'CatBoost', 'LightGBM']]
            if name in ['Random Forest', 'CatBoost', 'LightGBM']: members[name] = model
            config = model.get_params() if hasattr(model, 'get_params') else {'blend': 'equal probability mean'}
            # Store portable descriptions of callables and non-JSON parameters.
            config = json.loads(json.dumps(config, default=str))
            finish(name, model, time.monotonic()-start, config, ensemble=name=='Tree Ensemble')
        except Exception:
            status['models'][name] = 'failed'
            status['errors'][name] = traceback.format_exc()
            traceback.print_exc(); persist()
    status['finished'] = datetime.now().isoformat()
    persist()
    if status['errors']: raise RuntimeError('Some models failed; inspect status.json')
    print('ALL MODELS COMPLETE:', output.resolve(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('raw')
    parser.add_argument('--output', default='results/retrain_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    run(args.raw, Path(args.output))
