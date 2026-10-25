"""The temporal 1D-CNN classifier (backend/seqnet.py), which the trainer selects for large vocabularies.

The app's own training only offers it for more than 40 signs, so these tests exercise it directly on small
synthetic data: learning, probabilities, save/load of the weights, and the trainer path that uses it.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import config, model as model_mod, seqnet  # noqa: E402
from backend.features import frames_to_vector  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402

pytestmark = pytest.mark.skipif(not seqnet.available(), reason="PyTorch not installed")

SPECS = make_sign_specs(4)


def _data(per_sign=8, seed=0):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for k, spec in enumerate(SPECS):
        for _ in range(per_sign):
            x.append(frames_to_vector(make_sample(spec, rng)))
            y.append(k)
    return np.stack(x), np.array(y)


def test_cnn_learns_separable_signs_and_returns_probabilities():
    x, y = _data()
    clf = seqnet.SeqCNN(hidden=32, epochs=15, seed=0).fit(x, y)
    xt, yt = _data(per_sign=4, seed=99)
    p = clf.predict_proba(xt)
    assert p.shape == (len(xt), len(SPECS))
    assert np.allclose(p.sum(1), 1.0, atol=1e-5) and (p >= 0).all()
    assert (clf.predict(xt) == yt).mean() >= 0.75


def test_cnn_pickles_weights_and_predicts_the_same_after_loading():
    """Regression: the network class is built lazily, so pickling the module itself failed; weights are saved."""
    x, y = _data(per_sign=5)
    clf = seqnet.SeqCNN(hidden=16, epochs=3, seed=1).fit(x, y)
    clone = pickle.loads(pickle.dumps(clf))
    assert "_weights" not in clone.__dict__ and hasattr(clone, "model_")
    assert np.allclose(clone.predict_proba(x[:6]), clf.predict_proba(x[:6]), atol=1e-6)


def test_unfitted_cnn_pickles_without_weights():
    clone = pickle.loads(pickle.dumps(seqnet.SeqCNN(hidden=8)))
    assert not hasattr(clone, "model_") and clone.hidden == 8


def test_trainer_can_train_and_reload_a_cnn_model(tmp_path):
    rng = np.random.default_rng(3)
    samples = [(f"s{k}", make_sample(spec, rng)) for k, spec in enumerate(SPECS) for _ in range(6)]
    mdl, rep = model_mod.train(samples, augment=1, model_name="cnn")
    assert rep["model"] == "cnn" and len(mdl.labels) == len(SPECS)
    mdl.save(tmp_path / "m.joblib")
    again = model_mod.SignModel.load(tmp_path / "m.joblib")
    top = again.predict(samples[0][1], top_k=2)
    assert top[0]["id"] in mdl.labels and 0 <= top[0]["prob"] <= 1 and "novelty" in top[0]


def test_cnn_is_offered_only_for_large_vocabularies(monkeypatch):
    monkeypatch.setattr(config, "USE_CNN", True)
    assert "cnn" not in model_mod._candidates(100, big=False)
    assert "cnn" in model_mod._candidates(100, big=True)
    monkeypatch.setattr(config, "USE_CNN", False)
    assert "cnn" not in model_mod._candidates(100, big=True)


def test_model_asked_for_by_name_is_always_available(monkeypatch):
    """Regression (D9): train(model_name="cnn") on a small vocabulary raised KeyError: 'cnn'."""
    monkeypatch.setattr(config, "USE_CNN", False)
    assert "cnn" in model_mod._candidates(100, big=False, want="cnn")
    assert "mlp" in model_mod._candidates(100, big=True, want="mlp")
