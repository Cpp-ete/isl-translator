"""Robustness benchmark on synthetic signers (python tests/benchmark.py).

Measures two things that matter outside the lab: (1) a left-handed signer who was not in the
training data, (2) signs that were never taught. Synthetic data only: it proves the mechanisms
work, it is NOT an accuracy figure for real signers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import config, model as model_mod  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402


def mirror_frames(frames: list[dict]) -> list[dict]:
    """What a left-handed signer looks like: x flipped about the body centre, hands swapped."""
    out = []
    for f in frames:
        p = np.array(f["p"], dtype=float).reshape(-1, 3) if f.get("p") else None
        cx = (p[1, 0] + p[2, 0]) / 2 if p is not None else 0.0

        def flip(v):
            if v is None:
                return None
            a = np.array(v, dtype=float).reshape(-1, 3)
            a[:, 0] = 2 * cx - a[:, 0]
            return a.reshape(-1).tolist()

        np_ = None
        if p is not None:
            q = p.copy(); q[:, 0] = 2 * cx - q[:, 0]
            q = q[[0, 2, 1, 4, 3, 6, 5]]
            np_ = q.reshape(-1).tolist()
        out.append({"l": flip(f.get("r")), "r": flip(f.get("l")), "p": np_})
    return out


def run(n_signs: int = 8, n_train: int = 8, n_test: int = 6, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    specs = [dict(s, hand="r", two_hands=False) for s in make_sign_specs(n_signs, seed=3)]
    train = [(s["id"], make_sample(s, rng)) for s in specs for _ in range(n_train)]
    mdl, rep = model_mod.train(train, augment=6)
    right = [(s["id"], make_sample(s, rng)) for s in specs for _ in range(n_test)]
    left = [(l, mirror_frames(fr)) for l, fr in right]

    def acc(items):
        return float(np.mean([mdl.predict(fr, 1)[0]["id"] == l for l, fr in items]))

    unknown_specs = [dict(s, id="u" + s["id"]) for s in make_sign_specs(n_signs, seed=97)]
    unknown = [make_sample(s, rng) for s in unknown_specs for _ in range(n_test)]
    known_nov = [mdl.predict(fr, 1)[0].get("novelty") for _, fr in right]
    unk_nov = [mdl.predict(fr, 1)[0].get("novelty") for fr in unknown]
    return {
        "cv_accuracy": rep["cv_accuracy"],
        "right_handed_accuracy": acc(right),
        "left_handed_accuracy": acc(left),
        "canonical": config.CANONICAL_HANDEDNESS,
        "known_novelty_median": float(np.median(known_nov)),
        "unknown_novelty_median": float(np.median(unk_nov)),
        "false_reject_at_2": float(np.mean(np.array(known_nov) > 2.0)),
        "unknown_reject_at_2": float(np.mean(np.array(unk_nov) > 2.0)),
        "false_reject_at_3": float(np.mean(np.array(known_nov) > 3.0)),
        "unknown_reject_at_3": float(np.mean(np.array(unk_nov) > 3.0)),
    }


if __name__ == "__main__":
    for k, v in run().items():
        print(f"{k:28s} {v if isinstance(v, bool) else round(v, 3)}")
