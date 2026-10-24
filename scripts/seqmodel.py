"""Small CPU sequence models (1D-CNN or GRU) over the same landmark features as the baseline classifier.

Used by scripts/evaluate.py --compare cnn|gru to compare against the SVM on identical folds and identical
augmentation. Input per clip: the baseline's feature pipeline (trim, canonicalise, normalise, resample to 24
steps) kept as a [24, 136] sequence instead of being flattened. Needs PyTorch (CPU build is enough).
"""
from __future__ import annotations

import numpy as np

from backend import config
from backend.augment import augment_sequence
from backend.features import parse_frames, sequence_to_vector, trim


def _seq(arrays) -> np.ndarray | None:
    try:
        v = sequence_to_vector(arrays)
    except ValueError:
        return None
    return v.reshape(config.RESAMPLE_STEPS, -1)


def featurize(train: list[tuple], augment: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, ys, labels = [], [], sorted({l for l, _ in train})
    idx = {l: i for i, l in enumerate(labels)}
    for label, frames in train:
        arr = trim(*parse_frames(frames))
        for k in range(augment + 1):
            s = _seq(arr if k == 0 else augment_sequence(arr, rng))
            if s is not None:
                xs.append(s)
                ys.append(idx[label])
    return np.stack(xs).astype(np.float32), np.array(ys), labels


def build(kind: str, n_feat: int, n_cls: int, hidden: int = 64):
    import torch
    import torch.nn as nn

    if kind == "gru":
        class GRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.GRU(n_feat, hidden, batch_first=True, bidirectional=True)
                self.drop = nn.Dropout(0.3)
                self.out = nn.Linear(2 * hidden, n_cls)

            def forward(self, x):
                h, _ = self.rnn(x)
                return self.out(self.drop(h.mean(1)))
        return GRU()

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_feat, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
                nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU())
            self.drop = nn.Dropout(0.3)
            self.out = nn.Linear(2 * hidden, n_cls)

        def forward(self, x):                     # x: [B, T, F]
            h = self.net(x.transpose(1, 2))
            return self.out(self.drop(torch.cat([h.mean(2), h.amax(2)], 1)))   # average + max over time
    return CNN()


def fit_predict(kind: str, train: list[tuple], test_items: list[dict], augment: int, seed: int, epochs: int = 20,
                hidden: int = 64, batch: int = 64) -> list[dict]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    x, y, labels = featurize(train, augment, seed)
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-5
    xt, yt = torch.tensor((x - mu) / sd), torch.tensor(y)
    model = build(kind, x.shape[-1], len(labels), hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(xt), generator=g).split(batch):
            opt.zero_grad()
            F.cross_entropy(model(xt[b]), yt[b], label_smoothing=0.1).backward()
            opt.step()
        sched.step()
    model.eval()
    rows = []
    with torch.no_grad():
        for it in test_items:
            s = _seq(trim(*parse_frames(it["frames"])))
            if s is None:
                continue
            p = F.softmax(model(torch.tensor((s[None] - mu) / sd)), 1)[0].numpy()
            top = np.argsort(p)[::-1][:5]
            rows.append({"true": it["label"], "pred": [labels[i] for i in top], "probs": [float(p[i]) for i in top],
                         "novelty": None, "split": it.get("split", "sample")})
    return rows
