"""Smoke test of the EXPERIMENTAL continuous-recognition skeleton (research/continuous) on synthetic data.
Checks shapes, that CTC training lowers the loss, decoding, the WER metric and the Holistic converter.
Skipped when PyTorch is not installed (it is not an app dependency)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from research.continuous.ctc_model import (CTCRecognizer, ctc_loss, frames_to_features, greedy_decode,  # noqa: E402
                                           pad_batch, word_error_rate)
from research.continuous.datasets import Vocabulary, pseudo_sentences, to_wire_frames  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402


def test_ctc_skeleton_trains_on_pseudo_sentences():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    specs = make_sign_specs(3, seed=5)
    clips = [(f"s{i}", make_sample(spec, rng)) for i, spec in enumerate(specs) for _ in range(4)]
    sents = pseudo_sentences(clips, 24, rng, length=(2, 3))
    vocab = Vocabulary([" ".join(l) for l, _ in sents])
    feats = [frames_to_features(f) for _, f in sents]
    assert feats[0].shape[1] == 136
    x, xl = pad_batch(feats)
    tg = [vocab.encode(" ".join(l)) for l, _ in sents]
    targets, tl = torch.tensor([i for t in tg for i in t]), torch.tensor([len(t) for t in tg])
    model = CTCRecognizer(136, len(vocab.itos) - 1, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = float(ctc_loss(model, x, xl, targets, tl))
    for _ in range(40):
        opt.zero_grad()
        loss = ctc_loss(model, x, xl, targets, tl)
        loss.backward()
        opt.step()
    assert float(loss) < first * 0.8
    model.eval()
    with torch.no_grad():
        hyp = greedy_decode(model(x), model.out_lengths(xl))
    assert len(hyp) == len(sents) and all(all(0 < i < len(vocab.itos) for i in h) for h in hyp)


def test_wer_and_holistic_converter():
    assert word_error_rate([1, 2, 3], [1, 2, 3]) == 0 and word_error_rate([1, 2, 3], [1, 3]) == pytest.approx(1 / 3)
    arr = np.random.default_rng(1).random((5, 75, 3)).astype(np.float32)
    arr[2, 33:54] = 0                                              # left hand missing in frame 2
    frames = to_wire_frames(arr)
    assert len(frames) == 5 and len(frames[0]["l"]) == 63 and len(frames[0]["p"]) == 21 and "l" not in frames[2]
    with pytest.raises(ValueError):
        to_wire_frames(np.zeros((5, 10, 3)))
