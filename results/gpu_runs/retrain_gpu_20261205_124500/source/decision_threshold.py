"""Validation-only binary threshold selection; inference uses score >= threshold."""
import numpy as np
from sklearn.metrics import precision_recall_curve


def best_f1_threshold(y, prob, pos_label=1):
    y, prob = np.asarray(y), np.asarray(prob, dtype=float)
    if y.ndim != 1 or prob.shape != y.shape or not len(y):
        raise ValueError('Expected nonempty, aligned one-dimensional labels and scores')
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError('Probabilities must be finite and in [0, 1]')
    if len(np.unique(y)) != 2 or pos_label not in y:
        raise ValueError('Threshold tuning requires both binary classes and a valid positive label')
    precision, recall, thresholds = precision_recall_curve(y, prob, pos_label=pos_label)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    # Exact search over distinct scores. In an exact tie prefer the higher threshold.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def positive_probability(model, X, pos_label=1):
    indices = np.flatnonzero(np.asarray(model.classes_) == pos_label)
    if len(indices) != 1:
        raise ValueError(f'Positive label {pos_label!r} is absent from model.classes_')
    return model.predict_proba(X)[:, indices[0]]


def predict_saved(payload, X):
    """Apply a saved binary model or equal-weight ensemble with its tuned rule."""
    pos = payload['pos_label']
    if payload.get('members_blend'):
        prob = np.mean([positive_probability(m, X, pos) for _, m in payload['members']], axis=0)
    else:
        prob = positive_probability(payload['model'], X, pos)
    return np.where(prob >= payload['threshold'], pos, payload['negative_label'])
