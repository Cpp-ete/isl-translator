"""Regression tests for the live-recognition audit (reports/audit/AUDIT.md):
1. training clips were whole recordings, the live app sends only the segmenter's cut -> model.training_view;
2. letter/digit photos had no body pose, live fingerspelling always has one -> spell mode drops the pose;
3. a saved model remembers the feature set and training view it was trained with."""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("ISL_DATA_DIR", str(Path(__file__).parent / "_tmp_data"))

from fastapi.testclient import TestClient  # noqa: E402

from backend import model as model_mod  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.segment import live_cut  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402

SPECS = make_sign_specs(4)


def _clip(i, seed=0):
    return make_sample(SPECS[i], np.random.default_rng(seed), n_idle=(6, 10))


def _real_word_clip():
    """A real recorded word clip (evaluation fixture) that the browser segmenter cuts."""
    clips = json.load(gzip.open(Path(__file__).parent / "fixtures" / "eval_fixture.json.gz"))
    return next(c["frames"] for c in clips if c["kind"] in ("word", "phrase") and live_cut(c["frames"]) is not None)


def test_training_view_cuts_words_like_the_browser_and_strips_pose_from_letters():
    word, letter = _real_word_clip(), _clip(2)
    kinds = {"w": "word", "a": "letter"}
    cut = live_cut(word)
    assert cut is not None and len(cut) < len(word)
    live = model_mod.training_view([("w", word), ("a", letter)], kinds, view="live", spell_without_pose=True)
    assert [x[0] for x in live] == ["w", "a"]
    assert live[0][1] == cut                                         # word: exactly the browser's cut
    assert all("p" not in f for f in live[1][1])                     # letter: no body pose
    both = model_mod.training_view([("w", word, "S-1")], kinds, view="both", spell_without_pose=False)
    assert [len(x[1]) for x in both] == [len(word), len(cut)] and both[1][2] == "S-1"   # signer id kept
    assert both[0][3] == both[1][3] == 0      # same origin: cross-validation keeps both versions in one fold
    full = model_mod.training_view([("a", letter)], kinds, view="full", spell_without_pose=False)
    assert full[0][1] == letter


def test_a_clip_the_segmenter_never_cuts_is_kept_whole():
    never = [{"l": None, "r": None, "p": None}] * 10 + _clip(1)[:3]     # hand visible for 3 frames only
    out = model_mod.training_view([("w", never)], {"w": "word"}, view="live", spell_without_pose=False)
    assert out == [("w", never, None, 0)]


class _Spy:
    """Stands in for the trained model and records the frames /api/predict gives it."""
    def __init__(self, meta):
        self.meta, self.labels, self.seen = meta, ["a", "w"], []

    def predict(self, frames, top_k=3, allow=None):
        self.seen.append(frames)
        return [{"id": "a", "prob": 0.9, "novelty": 0.5}, {"id": "w", "prob": 0.1}]


def _client_with(tmp_path, meta):
    app = create_app(tmp_path)
    spy = _Spy(meta)
    app.state.trainer.model = spy
    return TestClient(app), spy


def test_spell_mode_drops_the_pose_only_when_the_model_was_trained_without_it(tmp_path):
    frames = _clip(2)
    c, spy = _client_with(tmp_path, {"spell_without_pose": True})
    assert c.post("/api/predict", json={"frames": frames, "mode": "spell"}).status_code == 200
    assert all("p" not in f for f in spy.seen[-1])
    assert c.post("/api/predict", json={"frames": frames, "mode": "words"}).status_code == 200
    assert any("p" in f for f in spy.seen[-1])                       # words keep the body (location matters)
    c2, spy2 = _client_with(tmp_path / "old", {})                    # a model from before the fix
    c2.post("/api/predict", json={"frames": frames, "mode": "spell"})
    assert any("p" in f for f in spy2.seen[-1])


def test_model_remembers_feature_set_and_training_view(tmp_path):
    rng = np.random.default_rng(1)
    samples = [(f"s{k}", make_sample(SPECS[k], rng)) for k in range(3) for _ in range(4)]
    mdl, rep = model_mod.train(samples, augment=1, model_name="svm", feature_set="v2",
                               meta={"train_view": "both", "spell_without_pose": True})
    mdl.save(tmp_path / "m.joblib")
    again = model_mod.SignModel.load(tmp_path / "m.joblib")
    assert again.feature_set == "v2" and rep["feature_set"] == "v2"
    assert again.meta["train_view"] == "both" and again.meta["spell_without_pose"] is True
    assert again.predict(samples[0][1])[0]["id"] in {"s0", "s1", "s2"}
    old = model_mod.SignModel(again.pipeline, again.labels, {"report": {}})       # pre-2.2 file: no feature_set
    assert old.feature_set == "v1"


def test_versions_of_one_recording_never_split_across_cv_folds(monkeypatch):
    """Regression: with whole + cut clips, a random split put a recording's two versions on both sides of the
    trainer's cross-validation and inflated its accuracy (96.6% reported). Folds are now grouped by origin."""
    seen = []
    real = model_mod.StratifiedGroupKFold.split

    def spy(self, x, y, groups=None):
        for tr, va in real(self, x, y, groups):
            seen.append((set(np.asarray(groups)[tr]), set(np.asarray(groups)[va])))
            yield tr, va
    monkeypatch.setattr(model_mod.StratifiedGroupKFold, "split", spy)
    rng = np.random.default_rng(2)
    base = [(f"s{k}", make_sample(SPECS[k], rng)) for k in range(3) for _ in range(6)]
    samples = [(l, f, None, i) for i, (l, f) in enumerate(base)] + [(l, f[2:], None, i) for i, (l, f) in enumerate(base)]
    model_mod.train(samples, augment=1)
    assert seen and all(not (tr & va) for tr, va in seen)


def test_novelty_scale_ignores_the_other_version_of_the_same_recording():
    """Regression (found by e2e_grammar): with whole + cut clips, each clip's nearest neighbour was its own twin,
    the per-sign "normal distance" collapsed towards 0 and a fresh, correctly recognised signing scored a huge
    novelty and was rejected as not understood. Twins (same origin) no longer count as neighbours."""
    rng = np.random.default_rng(4)
    base = [(f"s{k}", make_sample(SPECS[k], rng)) for k in range(3) for _ in range(6)]
    single, _ = model_mod.train(base, augment=1, model_name="svm")
    twins, _ = model_mod.train([(l, f, None, i) for i, (l, f) in enumerate(base)] * 2, augment=1, model_name="svm")
    assert np.all(twins.thresh > 0.5 * single.thresh)
    fresh = make_sample(SPECS[0], rng)
    assert twins.predict(fresh)[0]["novelty"] < 5
