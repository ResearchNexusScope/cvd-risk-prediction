import numpy as np
import pytest
from sklearn.base import is_classifier
from sklearn.metrics import f1_score

from decision_threshold import best_f1_threshold, positive_probability, predict_saved


def test_threshold_matches_exhaustive_search_with_ties():
    rng = np.random.default_rng(12)
    y = rng.binomial(1, 0.08, 2000)
    p = np.round(rng.random(2000), 2)
    threshold = best_f1_threshold(y, p)
    assert f1_score(y, p >= threshold) == max(f1_score(y, p >= t) for t in np.unique(p))
    assert best_f1_threshold([0, 1], [0.2, 0.2]) == 0.2


def test_threshold_positive_label_and_invalid_inputs():
    assert best_f1_threshold([0, 1], [0.8, 0.1], pos_label=0) == 0.8
    for y, p in [([1, 1], [0.2, 0.3]), ([0, 1], [np.nan, 0.3])]:
        with pytest.raises(ValueError):
            best_f1_threshold(y, p)


class FixedModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        return np.array([[0.8, 0.2], [0.1, 0.9]])


def test_positive_class_and_serialized_inference(tmp_path):
    import joblib
    model = FixedModel()
    assert np.allclose(positive_probability(model, None, 0), [0.8, 0.1])
    for extra in [dict(model=model), dict(members=[('a', model), ('b', model)], members_blend=True)]:
        payload = dict(extra, threshold=0.8, pos_label=0, negative_label=1)
        path = tmp_path / 'model.joblib'
        joblib.dump(payload, path)
        assert predict_saved(joblib.load(path), None).tolist() == [0, 1]


def test_tabm_prior_focal_loss_and_sklearn_tags():
    torch = pytest.importorskip('torch')
    pytest.importorskip('tabm')
    from tabm_classifier import TabMClassifier, focal_cross_entropy, initialize_binary_prior
    assert is_classifier(TabMClassifier())
    layer = torch.nn.Linear(3, 2)
    initialize_binary_prior(layer, 0.01)
    assert torch.softmax(layer.bias, -1)[1].item() == pytest.approx(0.01)
    logits = torch.tensor([[0.2, 1.2], [0.4, -0.3]], requires_grad=True)
    labels = torch.tensor([1, 0])
    weights = torch.tensor([1., 7.])
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction='none')
    pt = torch.softmax(logits, -1)[torch.arange(2), labels]
    expected = ((1 - pt)**2 * ce * weights[labels]).sum() / weights[labels].sum()
    actual = focal_cross_entropy(logits, labels, weights, gamma=2)
    assert actual.item() == pytest.approx(expected.item())
    actual.backward()
    assert torch.isfinite(logits.grad).all()
    assert focal_cross_entropy(logits, labels, weights, gamma=0).item() == pytest.approx(
        torch.nn.functional.cross_entropy(logits, labels, weight=weights).item())


def test_tabm_training_smoke():
    pytest.importorskip('tabm')
    from tabm_classifier import TabMClassifier
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3)).astype('float32')
    y = np.tile([0, 1], 40)
    model = TabMClassifier(n_blocks=1, d_block=8, k=2, max_epochs=2,
                           batch_size=16, device='cpu', loss='focal',
                           class_weight='balanced', init_output_bias_to_log_odds=True).fit(X, y)
    prob = model.predict_proba(X[:5])
    assert prob.shape == (5, 2)
    assert np.allclose(prob.sum(axis=1), 1)


def test_binary_evaluation_saves_correct_positive_label(tmp_path):
    from argparse import Namespace
    import joblib
    from train import _evaluate_and_save
    args = Namespace(pos_label=0, model='rf', class_weight=None, save=str(tmp_path / 'rf.joblib'))
    y = np.array([0, 1])
    _evaluate_and_save(FixedModel(), None, y, None, y, None, y, args, 2)
    payload = joblib.load(args.save)
    assert predict_saved(payload, None).tolist() == y.tolist()
