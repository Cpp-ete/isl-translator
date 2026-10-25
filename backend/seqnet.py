"""A small temporal 1D-CNN as a scikit-learn classifier, so the trainer can cross-validate it next to the SVM.

Input rows are the flat feature vectors of backend.features (RESAMPLE_STEPS x per-frame features); the network
reshapes them back to sequences and convolves over time, so it sees *how* the hands move, not only where they
are. On held-out INCLUDE recording sessions it beat the SVM clearly (reports/compare_cnn.json). Optional: it is
only offered when PyTorch is installed.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from . import config


def available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _net(n_feat: int, n_cls: int, hidden: int):
    import torch
    from torch import nn

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_feat, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
                nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.2),
                nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2), nn.BatchNorm1d(hidden), nn.ReLU())
            self.drop = nn.Dropout(0.3)
            self.out = nn.Linear(2 * hidden, n_cls)

        def forward(self, x):                      # x: [B, T, F]
            h = self.net(x.transpose(1, 2))
            return self.out(self.drop(torch.cat([h.mean(2), h.amax(2)], 1)))   # average + max over time
    return CNN()


class SeqCNN(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden: int = 128, epochs: int = 30, batch: int = 64, lr: float = 2e-3, seed: int = 0,
                 steps: int = config.RESAMPLE_STEPS):
        self.hidden, self.epochs, self.batch, self.lr, self.seed, self.steps = hidden, epochs, batch, lr, seed, steps

    def _seq(self, x: np.ndarray):
        import torch
        x = np.asarray(x, dtype=np.float32)
        return torch.from_numpy(x.reshape(len(x), self.steps, -1))

    def fit(self, x, y):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        idx = {c: i for i, c in enumerate(self.classes_)}
        yt = torch.tensor([idx[v] for v in y])
        xt = self._seq(x)
        self.model_ = _net(xt.shape[-1], len(self.classes_), self.hidden)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.model_.train()
            for b in torch.randperm(len(xt), generator=g).split(self.batch):
                if len(b) < 2:                  # BatchNorm needs two rows
                    continue
                opt.zero_grad()
                F.cross_entropy(self.model_(xt[b]), yt[b], label_smoothing=0.1).backward()
                opt.step()
            sched.step()
        self.model_.eval()
        return self

    # the network class is built lazily (PyTorch stays optional), so pickle the weights, not the module
    def __getstate__(self):
        state = self.__dict__.copy()
        net = state.pop("model_", None)
        if net is not None:
            state["_weights"] = {k: v.cpu().numpy() for k, v in net.state_dict().items()}
            state["_dims"] = (net.out.in_features // 2, len(self.classes_), net.net[0].in_channels)
        return state

    def __setstate__(self, state):
        weights, dims = state.pop("_weights", None), state.pop("_dims", None)
        self.__dict__.update(state)
        if weights is not None:
            import torch
            hidden, n_cls, n_feat = dims
            self.model_ = _net(n_feat, n_cls, hidden)
            self.model_.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
            self.model_.eval()

    def predict_proba(self, x):
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            return F.softmax(self.model_(self._seq(x)), 1).numpy()

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), 1)]
