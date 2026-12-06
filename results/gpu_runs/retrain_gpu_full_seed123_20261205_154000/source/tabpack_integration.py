"""TabPack integration (TabPack, ICML 2026; arXiv:2607.05380).

TabPack ("Efficient Hyperparameter Ensembles for Tabular Deep Learning") ALREADY ships a
scikit-learn API — we do NOT reimplement it. This module adds a thin convenience factory.

    pip install "tabpackage[sklearn]"

Facts verified against yandex-research/tabpack@main + installed `tabpackage` 0.0.2.dev0:
  - package: `tabpackage`, extra `[sklearn]`
  - `from tabpackage.sklearn import TabPackClassifier, TabPackRegressor`
  - `TabPackClassifier.__init__(*, n_models, n_blocks, d_block, dropout,
        numerical_embeddings='cosine', optimizer='muon-adamw', ...,
        early_stopping_patience=16, eval_metrics=[...], ensembles=...,
        random_state=None, device='auto', print_progress=True, ...)`
  - `fit(X, y, *, extra_set=...)` — `extra_set` is REQUIRED (tuple or dict of
    (name, (X, y))); used for evaluation / early stopping / ensemble selection.
  - `predict_proba(X) -> (n, n_classes)`, columns in `classes_` order.
  - underlying `tabpackage.nn.TabPack` outputs (pack_size, batch, d_out), PACK_DIM=0;
    `prediction_transform=softmax` for classification; d_out = n_classes; trained on
    mean/per-member loss; ensembles combine member predictions.
  - `torch>=2.7.1,<3`, python>=3.11; runtime dep only `torch`; optional numpy/sklearn.
  - **Not a drop-in** for this repo's sklearn pipeline: `fit` needs `extra_set`.

NOTE: not wired into `v1/build_notebook.py`. `TabPackClassifier` is not `sklearn.clone`-
trivial for our custom CV branches; integrate explicitly, don't assume.
"""
from __future__ import annotations

try:
    from tabpackage.sklearn import TabPackClassifier, TabPackRegressor
    _TABPACK_AVAILABLE = True
except Exception:  # package not installed
    _TABPACK_AVAILABLE = False
    TabPackClassifier = None  # type: ignore
    TabPackRegressor = None  # type: ignore


def tabpack_available() -> bool:
    return _TABPACK_AVAILABLE


def make_tabpack_classifier(**kwargs) -> "TabPackClassifier":
    """Thin factory; sensible quiet defaults for our use. Returns TabPack's own class."""
    if not _TABPACK_AVAILABLE:
        raise ImportError('Install TabPack: pip install "tabpackage[sklearn]"')
    kwargs.setdefault('print_progress', False)
    kwargs.setdefault('show_progress_bar', False)
    kwargs.setdefault('random_state', 42)
    return TabPackClassifier(**kwargs)


def tabpack_fit(m, X, y, *, X_val, y_val, **fit_kwargs):
    """fit() with required extra_set wired to a validation split (no test-set leakage)."""
    return m.fit(X, y, extra_set=(X_val, y_val), **fit_kwargs)
