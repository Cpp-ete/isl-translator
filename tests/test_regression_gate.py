"""Regression gate: held-out accuracy on a fixed fixture must not drop by more than 3 points
(tests/fixtures/eval_baseline.json).

* Always: a synthetic fixture generated here (8 signs x 4 synthetic signers with their own size, position and
  hand-shape style), evaluated with a signer split. No dataset data is needed or committed.
* Locally, when tests/fixtures/eval_fixture.json.gz exists (real INCLUDE landmarks, not committed - see
  .gitignore): the same check on real data with a recording-session split.
Also checks that the evaluation never puts a group on both sides of a split.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import evaluate as ev  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
REAL = FIX / "eval_fixture.json.gz"
BASE = json.loads((FIX / "eval_baseline.json").read_text())


def _styled(frames, scale, shift, bias):
    """One synthetic signer's style: body size/position in the picture and a personal hand-shape offset."""
    def move(v, n, hand):
        a = np.asarray(v, dtype=np.float64).reshape(n, 3)
        a[:, :2] = (a[:, :2] - 0.5) * scale + 0.5 + shift
        if hand:
            a += bias
        return [round(float(x), 4) for x in a.ravel()]
    out = []
    for f in frames:
        g = {}
        for k, n in (("l", 21), ("r", 21), ("p", 7)):
            if f.get(k):
                g[k] = move(f[k], n, k != "p")
        out.append(g)
    return out


def synthetic_fixture(n_signs=8, n_signers=4, takes=4, seed=11):
    specs = make_sign_specs(n_signs, seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_signers):
        scale, shift = rng.uniform(0.85, 1.15), rng.normal(0, 0.04, 2)
        bias = rng.normal(0, 0.006, (21, 3))
        for i, spec in enumerate(specs):
            for _ in range(takes):
                out.append({"label": f"sign_{i}", "frames": _styled(make_sample(spec, rng), scale, shift, bias),
                            "signer": f"S-{s:06d}", "kind": "word"})
    return out


def _gate(samples, base):
    p = base["params"]
    res = ev.evaluate(samples, k=p["folds"], augment=p["augment"], model_name=p["model_name"], oov=[],
                      n_random=p["n_random"], log=lambda *_: None)
    top1 = res["overall"]["top1"]
    print(f"top-1 {top1:.3f} (baseline {base['top1']:.3f}, {res['split']} split)")
    assert top1 >= base["top1"] - base["max_drop"], f"held-out top-1 fell from {base['top1']} to {top1}"
    return res


def test_synthetic_signer_split_does_not_regress():
    res = _gate(synthetic_fixture(), BASE["synthetic"])
    assert res["split"] == "signer" and res["groups"]["signer"] == 4


@pytest.mark.skipif(not REAL.exists(), reason="real-data fixture is local only (not committed)")
def test_real_session_split_does_not_regress():
    with gzip.open(REAL, "rt", encoding="utf-8") as f:
        assert _gate(json.load(f), BASE["real_include"])["split"] == "session"


def test_groups_never_straddle_folds():
    s = synthetic_fixture()
    ev.assign_groups(s)
    fold = ev.make_folds(s, 4, seed=1)
    per_group = {}
    for x, f in zip(s, fold):
        per_group.setdefault(x["group"], set()).add(f)
    assert len(per_group) == 4 and all(len(v) == 1 for v in per_group.values())


def test_session_groups_from_camera_file_numbers():
    s = [{"label": "a", "frames": [], "file": f"x/MVI_{n:04d}.MOV:1"} for n in (4586, 4590, 5005, 5010, 9999)]
    s.append({"label": "a", "frames": [], "file": "A/1.jpg:5"})
    assert ev.assign_groups(s) == "session"
    assert [x["group"] for x in s] == ["session:4586", "session:4586", "session:5005", "session:5005", "session:9999", None]
    assert s[-1]["split"] == "sample"


def test_signer_split_wins_over_sessions():
    s = [{"label": "a", "frames": [], "file": "x/MVI_0001.MOV:1", "signer": "S-000001"},
         {"label": "a", "frames": [], "file": "x/MVI_0002.MOV:1", "signer": None}]
    assert ev.assign_groups(s) == "signer" and s[0]["group"] == "signer:S-000001" and s[1]["split"] == "sample"


def test_calibration_meets_false_reject_target():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(400):
        p = float(rng.uniform(0.2, 1.0))
        rows.append({"true": "a", "pred": ["a" if rng.random() < p else "b", "c"], "probs": [p, (1 - p) / 2],
                     "novelty": float(rng.gamma(2, 0.4))})
    th = ev.calibrate(rows)
    frr = np.mean([r["probs"][0] < th["reject_prob"] or r["novelty"] > th["reject_novelty"] for r in rows])
    assert frr <= ev.FRR_CALIB + 1e-9 and th["reject_prob"] > 0


def test_calibration_leaves_a_precision_margin():
    # "confident" is calibrated to PRECISION_CALIB (> PRECISION_TARGET): at the bare target the report half fell below it
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(600):
        p = float(rng.uniform(0.2, 1.0))
        rows.append({"true": "a", "pred": ["a" if rng.random() < p else "b", "c"], "probs": [p, (1 - p) / 3],
                     "novelty": float(rng.gamma(2, 0.4))})
    th = ev.calibrate(rows)
    sel = [r for r in rows if r["probs"][0] >= th["confident_prob"] and r["probs"][0] - r["probs"][1] >= th["confident_margin"]
           and r["novelty"] <= th["confident_novelty"]]
    assert ev.PRECISION_CALIB > ev.PRECISION_TARGET
    assert len(sel) >= 10 and np.mean([r["pred"][0] == r["true"] for r in sel]) >= ev.PRECISION_CALIB
