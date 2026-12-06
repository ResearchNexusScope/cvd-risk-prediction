"""Sklearn-style wrapper around tabm.TabM (TabM, ICLR 2025; arXiv:2410.24210).

TabM is a PyTorch nn.Module emitting k predictions per object. This wrapper:
  - trains with MEAN loss over the k predictions (NOT loss of the mean prediction),
  - averages k *probabilities* for predict_proba (not logits),
  - early-stops on an inner stratified holdout (outer data untouched),
  - is sklearn-cloneable; exposes no feature_importances_ (TabM has none),
  - optional class-weighted cross-entropy for imbalance.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tabm import TabM


def focal_cross_entropy(logits, targets, weight=None, gamma=1.5):
    # Focusing uses the true-class probability BEFORE applying class weights.
    ce = F.cross_entropy(logits, targets, reduction='none')
    terms = (1.0 - torch.exp(-ce)).pow(gamma) * ce
    if weight is None:
        return terms.mean()
    sample_weights = weight[targets]
    return (terms * sample_weights).sum() / sample_weights.sum()


def initialize_binary_prior(output, prevalence):
    log_odds = float(np.log(prevalence / (1.0 - prevalence)))
    with torch.no_grad():
        output.bias.zero_()
        output.bias[..., 1] = log_odds


class TabMClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_blocks: int = 3,
        d_block: int = 128,
        dropout: float = 0.1,
        k: int = 32,
        arch_type: str = 'tabm',           # 'tabm' | 'tabm-mini' | 'tabm-packed'
        num_embeddings: str = 'none',      # 'none' | 'linear_relu' | 'piecewise_linear'
        d_embedding: int = 16,
        n_bins: int = 48,                  # for piecewise_linear; bins computed on TRAIN only
        loss: str = 'ce',                  # 'ce' | 'focal'
        focal_gamma: float = 1.5,          # focal loss focusing parameter
        early_stop_metric: str = 'logloss',  # 'logloss' | 'pr_auc'
        init_output_bias_to_log_odds: bool = False,  # binary: set P(pos) bias to log(pi/(1-pi))
        lr: float = 2e-3,
        weight_decay: float = 3e-4,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 256,
        val_frac: float = 0.15,
        class_weight: str | None = None,   # 'balanced' | None
        random_state: int = 42,
        device: str | None = None,
        verbose: int = 0,
    ):
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.k = k
        self.arch_type = arch_type
        self.num_embeddings = num_embeddings
        self.d_embedding = d_embedding
        self.n_bins = n_bins
        self.loss = loss
        self.focal_gamma = focal_gamma
        self.early_stop_metric = early_stop_metric
        self.init_output_bias_to_log_odds = init_output_bias_to_log_odds
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.val_frac = val_frac
        self.class_weight = class_weight
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    # -- helpers --------------------------------------------------------------
    def _make_embeddings(self, n_features: int, X_num_train=None):
        if self.num_embeddings == 'none':
            return None
        if self.num_embeddings == 'linear_relu':
            from rtdl_num_embeddings import LinearReLUEmbeddings
            return LinearReLUEmbeddings(n_features, d_embedding=self.d_embedding)
        if self.num_embeddings == 'piecewise_linear':
            from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
            # bins computed on TRAIN only (no leakage), on raw numerical features
            Xt = torch.tensor(np.asarray(X_num_train, dtype=np.float32))
            bins = compute_bins(Xt, n_bins=self.n_bins)
            return PiecewiseLinearEmbeddings(bins=bins, d_embedding=self.d_embedding, activation=False, version='B')
        raise ValueError(f"unknown num_embeddings {self.num_embeddings!r}")

    def _build_model(self, n_features: int, n_out: int, X_num_train=None):
        return TabM.make(
            n_num_features=n_features,
            d_out=n_out,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=self.dropout,
            k=self.k,
            arch_type=self.arch_type,
            num_embeddings=self._make_embeddings(n_features, X_num_train),
        )

    # -- sklearn API ----------------------------------------------------------
    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        # remap labels to 0..n_out-1 contiguous
        self._label_map = {int(c): i for i, c in enumerate(self.classes_)}
        y_mapped = np.vectorize(self._label_map.get)(y).astype(int)
        n_out = len(self.classes_)
        n_features = X.shape[1]

        self.device_ = self.device or ('cuda' if torch.cuda.is_available() else 'cpu')

        if self.loss not in {'ce', 'focal'} or self.early_stop_metric not in {'logloss', 'pr_auc'}:
            raise ValueError('Unsupported loss or early_stop_metric')
        if n_out < 2 or (self.early_stop_metric == 'pr_auc' and n_out != 2):
            raise ValueError('Classification requires two classes; pr_auc supports binary targets only')
        if self.max_epochs < 1 or self.batch_size < 1 or self.patience < 1 or self.focal_gamma < 0:
            raise ValueError('Invalid training parameters')
        if self.class_weight not in {None, 'balanced'}:
            raise ValueError('class_weight must be None or balanced')

        # inner stratified holdout for early stopping (outer fold untouched)
        # Reject insufficient data instead of silently early-stopping on training data.
        Xtr, Xva, ytr, yva = train_test_split(
            X, y_mapped, test_size=self.val_frac, stratify=y_mapped,
            random_state=self.random_state)
        if len(np.unique(ytr)) != n_out or len(np.unique(yva)) != n_out:
            raise ValueError('Every class must occur in training and early-stopping splits')
        if self.class_weight == 'balanced':
            cw = compute_class_weight('balanced', classes=np.arange(n_out), y=ytr)
            self._class_w = torch.tensor(cw, dtype=torch.float32, device=self.device_)
        else:
            self._class_w = None

        Xtr_t = torch.tensor(Xtr, device=self.device_)
        ytr_t = torch.tensor(ytr, dtype=torch.long, device=self.device_)
        Xva_t = torch.tensor(Xva, device=self.device_)
        yva_t = torch.tensor(yva, dtype=torch.long, device=self.device_)

        self.model_ = self._build_model(n_features, n_out, Xtr).to(self.device_)

        # optional output-bias init to natural-class log-odds (binary case), to avoid
        # wasting early epochs pushing predictions down toward a tiny positive rate
        if self.init_output_bias_to_log_odds and n_out == 2 and hasattr(self.model_.output, 'bias'):
            pi = float(np.clip(ytr.mean(), 1e-6, 1 - 1e-6))
            initialize_binary_prior(self.model_.output, pi)

        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        k = self.k
        B = self.batch_size
        n = len(Xtr_t)

        def criterion(logits, targets):
            Bcur = logits.shape[0]
            flat_logits = logits.reshape(-1, n_out)
            flat_targets = targets.unsqueeze(1).expand(Bcur, k).reshape(-1)
            if self.loss == 'focal':
                # multiclass focal loss on raw logits, mean loss per k-head (NOT averaging preds)
                return focal_cross_entropy(flat_logits, flat_targets, self._class_w, self.focal_gamma)
            return F.cross_entropy(flat_logits, flat_targets, weight=self._class_w)

        @torch.no_grad()
        def val_ensemble_metric():
            self.model_.eval()
            logits = self.model_(Xva_t)                       # (N, k, C)
            probs = F.softmax(logits, dim=-1).mean(dim=1).clamp_min(1e-12)  # avg PROBS over k
            if self.early_stop_metric == 'pr_auc':
                # maximize average precision on the positive class -> minimize negative
                from sklearn.metrics import average_precision_score
                y_true = (yva_t.detach().cpu().numpy() == 1).astype(int)
                if y_true.sum() == 0 or y_true.sum() == len(y_true):
                    return float('nan')
                return -average_precision_score(y_true, probs[:, 1].detach().cpu().numpy())
            return F.nll_loss(probs.log(), yva_t).item()

        best = float('inf'); best_state = None; wait = 0
        gen = torch.Generator(device='cpu').manual_seed(self.random_state)

        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n, generator=gen).to(self.device_)
            for i in range(0, n, B):
                idx = perm[i:i + B]
                xb = Xtr_t[idx]; yb = ytr_t[idx]
                logits = self.model_(xb)                      # (b, k, C)
                loss = criterion(logits, yb)                  # MEAN loss over b*k
                opt.zero_grad(); loss.backward(); opt.step()

            vloss = val_ensemble_metric()
            if self.verbose:
                print(f'epoch {epoch} val_metric({self.early_stop_metric})={vloss:.4f}')
            if vloss == vloss and vloss < best - 1e-4:   # skip NaN
                best = vloss
                best_state = {kk: vv.detach().clone() for kk, vv in self.model_.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.n_features_in_ = n_features
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        x = torch.tensor(X, device=self.device_)
        # batch to avoid OOM
        outs = []
        for i in range(0, len(x), 4096):
            logits = self.model_(x[i:i + 4096])               # (b, k, C)
            probs = F.softmax(logits, dim=-1).mean(dim=1)     # avg PROBS over k
            outs.append(probs.cpu().numpy())
        P = np.concatenate(outs, axis=0)
        P = np.clip(P, 1e-12, None)
        P = P / P.sum(axis=1, keepdims=True)
        # order columns by sorted classes_
        return P

    def predict(self, X):
        P = self.predict_proba(X)
        return self.classes_[np.argmax(P, axis=1)]
