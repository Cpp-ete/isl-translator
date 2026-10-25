"""SE Lab 10 - property-based tests (Hypothesis) of the feature pipeline, and equivalence partitioning / boundary
values of the training input. IDs continue the TC numbering of tests/test_lab10.py."""
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import config, model as model_mod  # noqa: E402
from backend.features import dominant_side, frames_to_vector, mirror_arrays, parse_frames, sequence_to_vector  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402

SPECS = make_sign_specs(10)
N_FEAT = config.RESAMPLE_STEPS * 2 * (63 + 2 + 2 + 1)   # steps x hands x (shape + body pos + nose pos + presence)

sample = st.builds(lambda i, seed: make_sample(SPECS[i], np.random.default_rng(seed)),
                   st.integers(0, len(SPECS) - 1), st.integers(0, 10_000))


def _transform(frames, dx, dy, s):
    """Move and scale the whole scene (hands and body) in the image."""
    def tf(v):
        if v is None:
            return None
        a = np.asarray(v, dtype=np.float64).reshape(-1, 3)
        a = a * s
        a[:, 0] += dx
        a[:, 1] += dy
        return a.reshape(-1).tolist()
    return [{k: tf(f.get(k)) for k in ("l", "r", "p")} for f in frames]


@settings(max_examples=60, deadline=None)
@given(sample)
def test_tc39_feature_vector_fixed_length_and_finite(frames):
    """TC-39 PBT: every sign, whatever its length, becomes a vector of the same length with only finite values."""
    v = frames_to_vector(frames)
    assert v.shape == (N_FEAT,)
    assert np.isfinite(v).all()


@settings(max_examples=60, deadline=None)
@given(sample, st.floats(-0.4, 0.4), st.floats(-0.3, 0.3), st.floats(0.6, 1.6))
def test_tc40_features_invariant_to_position_and_scale(frames, dx, dy, s):
    """TC-40 PBT: standing further left/right, higher/lower, nearer/further from the camera changes nothing."""
    a = frames_to_vector(frames)
    b = frames_to_vector(_transform(frames, dx, dy, s))
    assert np.allclose(a, b, atol=1e-3), float(np.abs(a - b).max())


@settings(max_examples=40, deadline=None)
@given(sample)
def test_tc41_mirrored_left_handed_sign_matches(frames):
    """TC-41 PBT: a left-handed signer's mirror-image signing gives the same features as the right-handed original
    (when one hand clearly leads; two-handed symmetric signs are left as they are)."""
    arrays = parse_frames(frames)
    if dominant_side(arrays) is None:
        return
    a = sequence_to_vector(arrays)
    b = sequence_to_vector(mirror_arrays(arrays))
    assert np.allclose(a, b, atol=1e-3), float(np.abs(a - b).max())


@pytest.mark.parametrize("tc,counts,trained,excluded", [
    ("TC-42 BVA below minimum", {"a": 2, "b": 4, "c": 4}, {"b", "c"}, {"a": 2}),
    ("TC-43 BVA minimum", {"a": 3, "b": 4, "c": 4}, {"a", "b", "c"}, {}),
    ("TC-44 EP above minimum", {"a": 6, "b": 6, "c": 6}, {"a", "b", "c"}, {}),
])
def test_samples_per_sign_boundaries(tc, counts, trained, excluded):
    """Signs need MIN_SAMPLES_PER_SIGN (3) recordings to be trained; fewer are excluded and reported."""
    assert config.MIN_SAMPLES_PER_SIGN == 3
    rng = np.random.default_rng(1)
    samples = [(sid, make_sample(SPECS[k], rng)) for k, (sid, n) in enumerate(counts.items()) for _ in range(n)]
    _, rep = model_mod.train(samples, augment=1, model_name="svm")
    assert set(rep["labels"]) == trained, tc
    assert rep["excluded_signs"] == excluded, tc


def test_tc45_too_few_signs_is_a_clear_error():
    """TC-45 EP invalid: only one trainable sign -> a clear error, no model."""
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="at least 2 signs"):
        model_mod.train([("a", make_sample(SPECS[0], rng)) for _ in range(5)], augment=1, model_name="svm")
