"""Training and inference for the sign classifier.

Transfer-learning view of the system: the heavy lifting of finding hands/body in video is
done by pretrained MediaPipe landmark models (in the browser). This module trains a small
classifier on top of those landmark trajectories, using augmentation and cross-validated
model selection so that a few dozen recordings per sign are enough.
"""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config, seqnet
from .augment import augment_sequence
from .features import frames_to_vector, parse_frames, sequence_to_vector, trim

Progress = Callable[[str, float], None]

STATES = ("confident", "uncertain", "rejected")
EPS_PROB = 1e-12


def confidence_state(preds: list[dict], th: dict) -> str:
    """'confident', 'uncertain' or 'rejected' (not understood) for a prediction list, best first.
    Same rule as frontend/js/confidence.js; the thresholds come from scripts/evaluate.py's calibration."""
    if not preds:
        return "rejected"
    top = preds[0]
    p, nov = top["prob"], top.get("novelty")
    # + 1e-9: 0.6 - 0.5 is 0.0999... in floating point; a margin exactly at the cut-off counts as reaching it
    margin = p - (preds[1]["prob"] if len(preds) > 1 else 0.0) + 1e-9
    if p < th["reject_prob"] or (nov is not None and nov > th["reject_novelty"]):
        return "rejected"
    if p >= th["confident_prob"] and margin >= th["confident_margin"] and (nov is None or nov <= th["confident_novelty"]):
        return "confident"
    return "uncertain"


def _candidates(n_train: int, big: bool = False, want: str | None = None) -> dict[str, Pipeline]:
    """Model pipelines to choose from; ``want`` (a model asked for by name) is always included."""
    n_comp = max(2, min(64, n_train - 1))

    def pipe(clf):
        return Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_comp, random_state=0)),
            ("clf", clf),
        ])

    out = {
        "svm": pipe(SVC(C=10.0, kernel="rbf", gamma="scale", probability=True, random_state=0)),
        "logreg": pipe(LogisticRegression(C=0.3, max_iter=600)),
    }
    if not big or want == "mlp":  # the MLP is the slowest candidate; skip it for large vocabularies
        out["mlp"] = pipe(MLPClassifier(hidden_layer_sizes=(160,), alpha=1e-2, max_iter=400, random_state=0))
    if (big and config.USE_CNN or want == "cnn") and seqnet.available():
        # temporal 1D-CNN on the un-reduced sequence (PCA would destroy the time axis); for big vocabularies,
        # where it generalises to new recording sessions much better than the SVM
        out["cnn"] = Pipeline([("scale", StandardScaler()), ("clf", seqnet.SeqCNN(epochs=config.CNN_EPOCHS))])
    return out


@dataclass
class SignModel:
    pipeline: Pipeline
    labels: list[str]
    meta: dict
    ref: np.ndarray | None = None        # real training samples in PCA space
    ref_y: np.ndarray | None = None      # class index per reference row
    thresh: np.ndarray | None = None     # per-class "normal" nearest-neighbour distance

    def novelty(self, vec: np.ndarray, class_idx: int) -> float | None:
        """Distance to the closest taught example of ``class_idx`` divided by what is normal
        for that sign. About 1 or below = looks like a taught sign; well above 1 = unlike anything taught."""
        if self.ref is None or self.thresh is None:
            return None
        z = self.pipeline[:-1].transform(vec)[0]
        rows = self.ref[self.ref_y == class_idx]
        if not len(rows):
            return None
        d = float(np.min(np.linalg.norm(rows - z, axis=1)))
        return d / float(self.thresh[class_idx])

    def predict(self, frames: list[dict], top_k: int = 3, allow: Callable[[str], bool] | None = None) -> list[dict]:
        """Top-k signs, best first. ``allow`` restricts the answer to some signs (e.g. words only, so a moving
        word sign is never read as a still fingerspelled letter); the kept probabilities are renormalised."""
        vec = frames_to_vector(frames)[None, :]
        proba = self.pipeline.predict_proba(vec)[0]
        classes = self.pipeline.classes_
        if allow is not None:
            keep = np.array([allow(self.labels[int(c)]) for c in classes])
            if keep.any():
                proba = np.where(keep, proba, 0.0)
                proba = proba / max(float(proba.sum()), EPS_PROB)
                top_k = min(top_k, int(keep.sum()))
        order = np.argsort(proba)[::-1][:top_k]
        out = [{"id": self.labels[int(classes[i])], "prob": float(proba[i])} for i in order]
        nov = self.novelty(vec, int(classes[order[0]]))
        if nov is not None:
            out[0]["novelty"] = round(nov, 3)
        return out

    def save(self, path: Path) -> None:
        joblib.dump({"pipeline": self.pipeline, "labels": self.labels, "meta": self.meta,
                     "ref": self.ref, "ref_y": self.ref_y, "thresh": self.thresh}, path)

    @staticmethod
    def load(path: Path) -> SignModel:
        d = joblib.load(path)
        return SignModel(d["pipeline"], d["labels"], d["meta"], d.get("ref"), d.get("ref_y"), d.get("thresh"))


def _novelty_reference(final: Pipeline, x_clean: np.ndarray, y: np.ndarray, n_classes: int):
    """Per-class distance scale from leave-one-out nearest neighbours among the real samples."""
    z = final[:-1].transform(x_clean)
    sq = (z.astype(np.float64) ** 2).sum(1)          # pairwise distances via the Gram matrix: N x N memory only
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (z @ z.T), 0.0))
    np.fill_diagonal(d, np.inf)
    nn = np.array([d[i, y == y[i]].min() if (y == y[i]).sum() > 1 else np.inf for i in range(len(y))])
    finite = nn[np.isfinite(nn)]
    glob = float(np.median(finite)) if len(finite) else 1.0
    thresh = np.full(n_classes, glob)
    for c in range(n_classes):
        v = nn[(y == c) & np.isfinite(nn)]
        if len(v):
            thresh[c] = max(float(np.mean(v)), 0.5 * glob) * (1 + 3.0 / max(1, len(v)))   # few samples: be lenient
    return z, y.copy(), thresh


def _feature_or_none(arrays) -> np.ndarray | None:
    try:
        return sequence_to_vector(arrays)
    except ValueError:
        return None


def train(
    samples: list[tuple],
    augment: int = config.DEFAULT_AUGMENT,
    mirror: bool = False,
    seed: int = config.RANDOM_SEED,
    progress: Progress | None = None,
    model_name: str | None = None,
) -> tuple[SignModel, dict]:
    """samples: list of (sign_id, frames) or (sign_id, frames, signer). Returns (model, evaluation report).
    model_name ("svm", "logreg", "mlp") skips the cross-validated model selection (used by scripts/evaluate.py,
    which does its own held-out evaluation)."""
    t0 = time.time()
    say = progress or (lambda msg, frac: None)
    rng = np.random.default_rng(seed)

    say("Preparing samples", 0.02)
    parsed: list[tuple[str, tuple]] = []
    who: list[str | None] = []
    unusable = 0
    for item in samples:
        label, frames = item[0], item[1]
        try:
            parsed.append((label, trim(*parse_frames(frames))))
            who.append(item[2] if len(item) > 2 else None)
        except ValueError:
            unusable += 1

    counts = Counter(l for l, _ in parsed)
    keep = sorted(l for l, n in counts.items() if n >= config.MIN_SAMPLES_PER_SIGN)
    excluded = {l: n for l, n in counts.items() if n < config.MIN_SAMPLES_PER_SIGN}
    if len(keep) < 2:
        raise ValueError(
            f"Need at least 2 signs with {config.MIN_SAMPLES_PER_SIGN}+ recordings each "
            f"(have {len(keep)}). Record more samples first."
        )
    requested_augment = augment
    if len(keep) > 150 and augment > 6:   # keep training time reasonable for very large vocabularies
        augment = 6
    who = [w for (l, _), w in zip(parsed, who) if l in keep]
    parsed = [(l, a) for l, a in parsed if l in keep]
    idx_of = {l: i for i, l in enumerate(keep)}
    y = np.array([idx_of[l] for l, _ in parsed])

    say("Extracting features", 0.06)
    clean: list[np.ndarray] = []
    for _, arr in parsed:
        clean.append(sequence_to_vector(arr))
    x_clean = np.stack(clean)

    say("Augmenting data", 0.12)
    aug_x: list[list[np.ndarray]] = []
    for i, (_, arr) in enumerate(parsed):
        vecs = []
        tries = 0
        while len(vecs) < augment and tries < augment * 3:
            tries += 1
            v = _feature_or_none(augment_sequence(arr, rng, mirror=mirror))
            if v is not None:
                vecs.append(v)
        aug_x.append(vecs)
        if i % 20 == 0:
            say("Augmenting data", 0.12 + 0.18 * i / max(1, len(parsed)))

    def train_matrix(train_idx):
        xs = [x_clean[i] for i in train_idx]
        ys = [y[i] for i in train_idx]
        for i in train_idx:
            for v in aug_x[i]:
                xs.append(v)
                ys.append(y[i])
        return np.stack(xs), np.array(ys)

    # ---- cross-validated model selection ---------------------------------
    min_count = min(Counter(y.tolist()).values())
    big = len(keep) > 40
    k = 0 if model_name else min(3 if big else 5, min_count)
    cv_scores: dict[str, list[float]] = {}
    oof: dict[str, np.ndarray] = {}
    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        names = list(_candidates(10, big).keys())
        oof = {n: np.full(len(y), -1) for n in names}
        cv_scores = {n: [] for n in names}
        for f, (tr, va) in enumerate(skf.split(x_clean, y)):
            xtr, ytr = train_matrix(tr)
            for name, pipe in _candidates(len(xtr), big).items():
                say(f"Cross-validation fold {f + 1}/{k}: {name}", 0.30 + 0.55 * (f / k))
                pipe.fit(xtr, ytr)
                pred = pipe.predict(x_clean[va])
                oof[name][va] = pred
                cv_scores[name].append(float((pred == y[va]).mean()))
        mean_scores = {n: float(np.mean(s)) for n, s in cv_scores.items()}
        best = max(mean_scores, key=lambda n: (mean_scores[n], n == "svm"))
    else:
        mean_scores = {}
        best = model_name or "svm"

    # ---- unseen-signer evaluation: train on everyone else, test on one signer -------------
    signer_cv = None
    tagged = sorted({w for w in who if w})
    if len(tagged) >= 2 and len(y) <= 4000 and not model_name:
        say("Testing on unseen signers", 0.80)
        per, hits, tests = {}, 0, 0
        for g in tagged[:6]:
            tr = [i for i, w in enumerate(who) if w and w != g]
            seen = set(y[tr].tolist()) if tr else set()
            te = [i for i, w in enumerate(who) if w == g and int(y[i]) in seen]
            if len(te) < 3 or len(seen) < 2:
                continue
            xtr, ytr = train_matrix(tr)
            pipe = _candidates(len(xtr), big, best)[best]
            pipe.fit(xtr, ytr)
            ok = int((pipe.predict(x_clean[te]) == y[te]).sum())
            per[g] = {"accuracy": ok / len(te), "n_test": len(te)}
            hits += ok; tests += len(te)
        if tests:
            signer_cv = {"accuracy": hits / tests, "n_test": tests, "per_signer": per, "signers": tagged}

    say(f"Training final model ({best}) on all data", 0.88)
    xall, yall = train_matrix(list(range(len(y))))
    final = _candidates(len(xall), big, best)[best]
    final.fit(xall, yall)

    # ---- report ------------------------------------------------------------
    report: dict = {
        "model": best,
        "labels": keep,
        "n_real_samples": len(y),
        "n_training_vectors": len(yall),
        "augment_per_sample": augment,
        "augment_requested": requested_augment,
        "samples_per_sign": {l: int(counts[l]) for l in keep},
        "excluded_signs": excluded,
        "unusable_samples": unusable,
        "cv_folds": k if k >= 2 else 0,
        "cv_accuracy_by_model": mean_scores,
        "cv_accuracy": mean_scores.get(best),
        "signers": tagged,
        "signer_cv": signer_cv,
        "per_sign_accuracy": {},
        "confusions": [],
        "seconds": None,
    }
    if k >= 2:
        pred = oof[best]
        for l, i in idx_of.items():
            m = y == i
            report["per_sign_accuracy"][l] = float((pred[m] == i).mean()) if m.any() else None
        per, f1s = {}, []
        for l, i in idx_of.items():
            tp = int(((pred == i) & (y == i)).sum()); fp = int(((pred == i) & (y != i)).sum()); fn = int(((pred != i) & (y == i)).sum())
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            per[l] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4), "support": tp + fn}
            f1s.append(f1)
        report["per_sign"] = per
        report["macro_f1"] = float(np.mean(f1s))
        report["weighted_f1"] = float(np.average(f1s, weights=[per[l]["support"] for l in idx_of]))
        conf = Counter((keep[a], keep[b]) for a, b in zip(y, pred) if a != b)
        report["confusions"] = [
            {"true": t, "predicted": p, "count": c} for (t, p), c in conf.most_common(8)
        ]
    report["seconds"] = round(time.time() - t0, 1)

    ref = ref_y = thresh = None
    if len(y) <= 6000:
        ref, ref_y, thresh = _novelty_reference(final, x_clean, y, len(keep))
    model = SignModel(final, keep, {"report": report, "trained_at": time.time()}, ref, ref_y, thresh)
    say("Done", 1.0)
    return model, report
