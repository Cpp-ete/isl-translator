import sys
from pathlib import Path
from types import SimpleNamespace as P

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark  # noqa: E402
from backend import config, model as model_mod  # noqa: E402
from backend.features import dominant_side, parse_frames, trim  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402


def test_left_handed_signer_is_recognised_when_trained_right_handed():
    r = benchmark.run(n_signs=6, n_train=6, n_test=4)
    assert r["right_handed_accuracy"] >= 0.9
    assert r["left_handed_accuracy"] >= 0.85


def test_dominant_side_detection():
    rng = np.random.default_rng(0)
    spec = dict(make_sign_specs(4)[1], hand="r", two_hands=False)
    assert dominant_side(trim(*parse_frames(make_sample(spec, rng)))) == "r"
    assert dominant_side(trim(*parse_frames(benchmark.mirror_frames(make_sample(spec, rng))))) == "l"


def test_novelty_reported_and_unknown_signs_score_higher():
    r = benchmark.run(n_signs=8, n_train=8, n_test=5)
    assert r["unknown_novelty_median"] > r["known_novelty_median"]
    assert r["false_reject_at_2"] <= 0.1


def test_model_roundtrip_keeps_novelty(tmp_path):
    rng = np.random.default_rng(2)
    specs = make_sign_specs(3)
    data = [(s["id"], make_sample(s, rng)) for s in specs for _ in range(5)]
    m, _ = model_mod.train(data, augment=2)
    m.save(tmp_path / "m.joblib")
    m2 = model_mod.SignModel.load(tmp_path / "m.joblib")
    assert "novelty" in m2.predict(data[0][1], 1)[0]


def test_build_frame_uses_pose_wrists_over_wrong_label():
    import import_videos as iv

    hand = lambda x: [P(x=x + 0.01 * i, y=0.5, z=0.0) for i in range(21)]
    pose = [P(x=0.5, y=0.5, z=0.0) for _ in range(33)]
    pose[15] = P(x=0.3, y=0.5, z=0.0)   # signer's left wrist
    pose[16] = P(x=0.7, y=0.5, z=0.0)
    f = iv.build_frame([hand(0.3), hand(0.7)], ["Right", "Left"], pose, 1.0)   # labels swapped
    assert abs(f["l"][0] - 0.3) < 1e-3 and abs(f["r"][0] - 0.7) < 1e-3
