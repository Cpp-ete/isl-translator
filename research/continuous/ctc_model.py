"""EXPERIMENTAL, UNVERIFIED - not wired into the app.

A CTC sequence model skeleton for continuous signing: per-frame landmark features in, a sequence of sign
glosses out, without frame-level alignment. Architecture: 1D convolutions (local motion) -> bidirectional
GRU (context) -> per-frame gloss distribution (+ a CTC "blank"), trained with CTC loss, greedy decoding.

It has only been run on tiny synthetic data (tests/test_research_ctc.py) to check that shapes, the loss and
decoding work. Nothing is known about its accuracy on real continuous ISL.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.features import frame_features, parse_frames, trim

BLANK = 0


def frames_to_features(frames: list[dict]) -> np.ndarray:
    """Same per-frame features the isolated-sign classifier uses ([T, 136]), without resampling,
    so the timing of a whole sentence is kept."""
    return frame_features(trim(*parse_frames(frames)))


class CTCRecognizer(nn.Module):
    def __init__(self, n_feat: int, n_glosses: int, hidden: int = 192):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2, stride=2), nn.BatchNorm1d(hidden), nn.ReLU())   # halves T
        self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, n_glosses + 1)          # +1: CTC blank at index 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x [B, T, F] -> log-probs [B, T', C]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(h)
        return F.log_softmax(self.out(h), -1)

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        return (lengths + 1) // 2                               # matches the stride-2 convolution


def ctc_loss(model: CTCRecognizer, x, x_len, targets, t_len) -> torch.Tensor:
    """x [B,T,F] padded, x_len [B]; targets: 1-D concatenation of gloss ids (1..C), t_len [B]."""
    logp = model(x).transpose(0, 1)                             # [T', B, C] for F.ctc_loss
    return F.ctc_loss(logp, targets, model.out_lengths(x_len), t_len, blank=BLANK, zero_infinity=True)


def greedy_decode(logp: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    """Best path: argmax per frame, merge repeats, drop blanks."""
    out = []
    for seq, n in zip(logp.argmax(-1), lengths):
        prev, ids = BLANK, []
        for t in seq[: int(n)].tolist():
            if t != prev and t != BLANK:
                ids.append(t)
            prev = t
        out.append(ids)
    return out


def pad_batch(feats: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(f) for f in feats)
    x = np.zeros((len(feats), n, feats[0].shape[1]), dtype=np.float32)
    for i, f in enumerate(feats):
        x[i, : len(f)] = f
    return torch.tensor(x), torch.tensor([len(f) for f in feats])


def word_error_rate(ref: list[int], hyp: list[int]) -> float:
    """Levenshtein distance / reference length (the usual metric for continuous recognition)."""
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(1, len(ref))
