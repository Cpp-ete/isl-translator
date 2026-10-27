"""The Python segmenter (backend/segment.py, used to cut training clips) must cut exactly like the browser's
frontend/js/segmenter.js (what the live app sends). Runs both on real landmark clips (the evaluation fixture)
and synthetic signs. Regression for the train/live mismatch found in the live-recognition audit."""
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from backend.segment import annotate, live_cut, segments  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402


def _clips():
    real = json.load(gzip.open(ROOT / "tests" / "fixtures" / "eval_fixture.json.gz"))
    rng = np.random.default_rng(5)
    synth = [make_sample(s, rng, n_idle=(6, 12)) for s in make_sign_specs(8)]
    return [c["frames"] for c in real] + synth


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_python_cuts_match_the_browser_segmenter(tmp_path):
    clips = _clips()
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps([{"key": str(i), "frames": f} for i, f in enumerate(clips)]))
    subprocess.run(["node", str(ROOT / "scripts" / "parity" / "segment_samples.mjs"), str(inp), str(out)], check=True,
                   capture_output=True)
    browser = {int(r["key"]): r["segments"] for r in json.loads(out.read_text())}
    mismatched = [i for i, f in enumerate(clips) if [list(s) for s in segments(f)] != browser[i]]
    assert not mismatched, f"{len(mismatched)}/{len(clips)} clips cut differently, e.g. #{mismatched[:5]}"
    assert sum(1 for i in browser if browser[i]) >= len(clips) // 2       # the comparison is not vacuous


def test_raise_line_rule():
    pose = [0.9, 0.25, 0, 0.73, 0.5, 0, 1.07, 0.5, 0, 0.7, 0.7, 0, 1.1, 0.7, 0, 0.7, 0.9, 0, 1.1, 0.9, 0]
    hand = lambda y: [0.9, y, 0.0] + [0.9, y - 0.05, 0.0] * 20      # noqa: E731 - wrist at height y
    limit = 0.5 + 0.6 * 0.34                                         # shoulder line + 0.6 shoulder widths
    assert annotate({"r": hand(limit - 0.01), "p": pose})["raised"] is True
    assert annotate({"r": hand(limit + 0.01), "p": pose})["raised"] is False
    assert annotate({"r": hand(0.95)})["raised"] is True             # no body pose: any visible hand counts
    assert annotate({"p": pose})["hasHand"] is False


def test_live_cut_is_part_of_the_clip_or_none():
    clips = _clips()
    cuts = [live_cut(f) for f in clips]
    assert any(c is not None for c in cuts)
    for f, c in zip(clips, cuts):
        if c is not None:
            assert 0 < len(c) <= len(f)
    still = [{"l": None, "r": None, "p": None}] * 30                 # nothing raised -> the app sends nothing
    assert live_cut(still) is None
