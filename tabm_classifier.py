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


class TabMClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        n_blocks: int = 3,
        d_block: int = 128,
        dropout: float = 0.1,
        k: int = 32,
        arch_type: str = 'tabm',           # 'tabm' | 'tabm-mini' | 'tabm-packed'
        num_embeddings: str = 'none',      # 'none' | 'linear_relu' | 'piecewise_linear'
        d_embedding: int = 16,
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
    def _make_embeddings(self, n_features: int):
        if self.num_embeddings == 'none':
            return None
        if self.num_embeddings == 'linear_relu':
            from rtdl_num_embeddings import LinearReLUEmbeddings
            return LinearReLUEmbeddings(n_features, d_embedding=self.d_embedding)
        if self.num_embeddings == 'piecewise_linear':
            raise NotImplementedError(
                "piecewise_linear needs `bins` from train data; use 'linear_relu' or 'none'.")
        raise ValueError(f"unknown num_embeddings {self.num_embeddings!r}")

    def _build_model(self, n_features: int, n_out: int):
        return TabM.make(
            n_num_features=n_features,
            d_out=n_out,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=self.dropout,
            k=self.k,
            arch_type=self.arch_type,
            num_embeddings=self._make_embeddings(n_features),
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

        # class weights (on mapped labels)
        if self.class_weight == 'balanced':
            cw = compute_class_weight('balanced', classes=np.arange(n_out), y=y_mapped)
            self._class_w = torch.tensor(cw, dtype=torch.float32, device=self.device_)
        else:
            self._class_w = None

        # inner stratified holdout for early stopping (outer fold untouched)
        can_strat = len(np.unique(y_mapped)) > 1 and min(np.bincount(y_mapped)) >= 2
        if can_strat and len(X) > 50:
            Xtr, Xva, ytr, yva = train_test_split(
                X, y_mapped, test_size=self.val_frac, stratify=y_mapped,
                random_state=self.random_state)
        else:
            Xtr, Xva, ytr, yva = X, X, y_mapped, y_mapped

        Xtr_t = torch.tensor(Xtr, device=self.device_)
        ytr_t = torch.tensor(ytr, dtype=torch.long, device=self.device_)
        Xva_t = torch.tensor(Xva, device=self.device_)
        yva_t = torch.tensor(yva, dtype=torch.long, device=self.device_)

        self.model_ = self._build_model(n_features, n_out).to(self.device_)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        k = self.k
        B = self.batch_size
        n = len(Xtr_t)

        def criterion(logits, targets):
            Bcur = logits.shape[0]
            flat_logits = logits.reshape(-1, n_out)
            flat_targets = targets.unsqueeze(1).expand(Bcur, k).reshape(-1)
            return F.cross_entropy(flat_logits, flat_targets, weight=self._class_w)

        @torch.no_grad()
        def val_ensemble_logloss():
            self.model_.eval()
            logits = self.model_(Xva_t)                       # (N, k, C)
            probs = F.softmax(logits, dim=-1).mean(dim=1)     # avg PROBS over k
            probs = probs.clamp_min(1e-12)
            nll = F.nll_loss(probs.log(), yva_t).item()
            return nll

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

            vloss = val_ensemble_logloss()
            if self.verbose:
                print(f'epoch {epoch} val_ensemble_logloss={vloss:.4f}')
            if vloss < best - 1e-4:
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
