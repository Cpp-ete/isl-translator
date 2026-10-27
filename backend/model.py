"""Training and inference for the sign classifier.

Transfer-learning view of the system: the heavy lifting of finding hands/body in video is
done by pretrained MediaPipe landmark models (in the browser). This module trains a small
classifier on top of those landmark trajectories, using augmentation and cross-validated
model selection so that a few dozen recordings per sign are enough.
"""
from __future__ import annotations

import gc
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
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


SPELL_KINDS = ("letter", "digit")


def training_view(samples: list[tuple], kinds: dict[str, str], view: str | None = None,
                  spell_without_pose: bool | None = None) -> list[tuple]:
    """Make training clips look like what the live app sends (see config.TRAIN_VIEW / SPELL_WITHOUT_POSE).
    samples: (label, frames[, signer]) tuples; kinds: sign id -> kind. Word/phrase clips are cut with the
    browser segmenter's Python port; letter/digit clips lose the body pose when spell_without_pose is set.
    Every output is (label, frames, signer, origin): origin = index of the recording it came from, so the
    trainer's cross-validation keeps a clip's whole and cut versions in the same fold."""
    from .features import without_pose
    from .segment import live_cut

    view = view or config.TRAIN_VIEW
    spell_without_pose = config.SPELL_WITHOUT_POSE if spell_without_pose is None else spell_without_pose
    out = []
    for origin, item in enumerate(samples):
        label, frames = item[0], item[1]
        rest = (item[2] if len(item) > 2 else None, origin)
        kind = kinds.get(label, "word")
        if kind in SPELL_KINDS:
            out.append((label, without_pose(frames) if spell_without_pose else frames) + rest)
            continue
        cut = live_cut(frames) if view in ("live", "both") else None
        if view in ("full", "both") or cut is None:
            out.append((label, frames) + rest)
        if cut is not None:
            out.append((label, cut) + rest)
    return out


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
        vec = frames_to_vector(frames, self.feature_set)[None, :]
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

    @property
    def feature_set(self) -> str:
        """Feature set the model was trained with (models from before the option existed: v1)."""
        return self.meta.get("feature_set", "v1")

    def save(self, path: Path) -> None:
        joblib.dump({"pipeline": self.pipeline, "labels": self.labels, "meta": self.meta,
                     "ref": self.ref, "ref_y": self.ref_y, "thresh": self.thresh}, path)

    @staticmethod
    def load(path: Path) -> SignModel:
        d = joblib.load(path)
        return SignModel(d["pipeline"], d["labels"], d["meta"], d.get("ref"), d.get("ref_y"), d.get("thresh"))


def _novelty_reference(final: Pipeline, x_clean: np.ndarray, y: np.ndarray, n_classes: int,
                       origin: np.ndarray | None = None):
    """Per-class distance scale from leave-one-recording-out nearest neighbours among the real samples.
    Versions of the same recording (whole clip + live cut, same ``origin``) are not each other's neighbour:
    they are near-identical, and counting them would shrink the scale and make every new signing look novel."""
    z = final[:-1].transform(x_clean)
    sq = (z.astype(np.float64) ** 2).sum(1)          # pairwise distances via the Gram matrix: N x N memory only
    d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (z @ z.T), 0.0))
    np.fill_diagonal(d, np.inf)
    if origin is not None:
        d[origin[:, None] == origin[None, :]] = np.inf
    nn = np.array([d[i, y == y[i]].min() for i in range(len(y))])
    finite = nn[np.isfinite(nn)]
    glob = float(np.median(finite)) if len(finite) else 1.0
    thresh = np.full(n_classes, glob)
    for c in range(n_classes):
        v = nn[(y == c) & np.isfinite(nn)]
        if len(v):
            thresh[c] = max(float(np.mean(v)), 0.5 * glob) * (1 + 3.0 / max(1, len(v)))   # few samples: be lenient
    return z, y.copy(), thresh


def _feature_or_none(arrays, feature_set: str) -> np.ndarray | None:
    try:
        return sequence_to_vector(arrays, feature_set=feature_set)
    except ValueError:
        return None


def train(
    samples: list[tuple],
    augment: int = config.DEFAULT_AUGMENT,
    mirror: bool = False,
    seed: int = config.RANDOM_SEED,
    progress: Progress | None = None,
    model_name: str | None = None,
    feature_set: str | None = None,
    meta: dict | None = None,
) -> tuple[SignModel, dict]:
    """samples: list of (sign_id, frames), (sign_id, frames, signer) or (sign_id, frames, signer, origin).
    Clips with the same origin (versions of one recording, see training_view) stay in one cross-validation fold.
    Returns (model, evaluation report).
    model_name ("svm", "logreg", "mlp") skips the cross-validated model selection (used by scripts/evaluate.py,
    which does its own held-out evaluation)."""
    t0 = time.time()
    feature_set = feature_set or config.FEATURE_SET
    say = progress or (lambda msg, frac: None)
    rng = np.random.default_rng(seed)

    say("Preparing samples", 0.02)
    parsed: list[tuple[str, tuple]] = []
    who: list[str | None] = []
    origin: list[int] = []
    unusable = 0
    for n_item, item in enumerate(samples):
        label, frames = item[0], item[1]
        try:
            parsed.append((label, trim(*parse_frames(frames))))
            who.append(item[2] if len(item) > 2 else None)
            origin.append(item[3] if len(item) > 3 else -1 - n_item)        # no origin: every clip on its own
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
    origin = [o for (l, _), o in zip(parsed, origin) if l in keep]
    parsed = [(l, a) for l, a in parsed if l in keep]
    idx_of = {l: i for i, l in enumerate(keep)}
    y = np.array([idx_of[l] for l, _ in parsed])
    # one clip per recording is scored in the report: its last version (the live cut, if training_view made one),
    # so a recording used twice (whole + cut) is neither counted nor scored twice
    last_of = {o: n for n, o in enumerate(origin)}
    primary = np.zeros(len(y), dtype=bool)
    primary[list(last_of.values())] = True

    say("Extracting features", 0.06)
    clean: list[np.ndarray] = []
    for _, arr in parsed:
        clean.append(sequence_to_vector(arr, feature_set=feature_set))
    x_clean = np.stack(clean)

    say("Augmenting data", 0.12)
    aug_x: list[list[np.ndarray]] = []
    for i, (_, arr) in enumerate(parsed):
        vecs = []
        tries = 0
        while len(vecs) < augment and tries < augment * 3:
            tries += 1
            v = _feature_or_none(augment_sequence(arr, rng, mirror=mirror), feature_set)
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
        skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        names = list(_candidates(10, big).keys())
        oof = {n: np.full(len(y), -1) for n in names}
        cv_scores = {n: [] for n in names}
        for f, (tr, va) in enumerate(skf.split(x_clean, y, groups=origin)):
            xtr, ytr = train_matrix(tr)
            for name, pipe in _candidates(len(xtr), big).items():
                say(f"Cross-validation fold {f + 1}/{k}: {name}", 0.30 + 0.55 * (f / k))
                pipe.fit(xtr, ytr)
                pred = pipe.predict(x_clean[va])
                oof[name][va] = pred
                pv = primary[va]
                cv_scores[name].append(float((pred[pv] == y[va][pv]).mean()))
        del xtr, ytr, pipe                      # free the last fold's training matrix before the final fit
        gc.collect()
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
        "feature_set": feature_set,
        "labels": keep,
        "n_real_samples": int(primary.sum()),            # recordings
        "n_training_clips": len(y),                       # recordings + their live cuts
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
        pred, y_rep = oof[best][primary], y[primary]
        y, y_all = y_rep, y                                # metrics below: one clip per recording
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
        y = y_all
    report["seconds"] = round(time.time() - t0, 1)

    ref = ref_y = thresh = None
    if len(y) <= 6000:
        ref, ref_y, thresh = _novelty_reference(final, x_clean, y, len(keep), np.array(origin))
    model = SignModel(final, keep, {"report": report, "trained_at": time.time(), "feature_set": feature_set,
                                    **(meta or {})}, ref, ref_y, thresh)
    say("Done", 1.0)
    return model, report
