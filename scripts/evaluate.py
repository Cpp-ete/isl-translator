"""Held-out evaluation, threshold calibration and model comparison.

    python scripts/evaluate.py                         # evaluate the app's data, write EVAL_REPORT.md + reports/eval.json
    python scripts/evaluate.py --apply                 # ... and store the calibrated thresholds for the app
    python scripts/evaluate.py --compare cnn           # separate run: baseline vs. a small 1D-CNN on the same folds
    python scripts/evaluate.py --fixture tests/fixtures/eval_fixture.json.gz --out-json x.json   # regression gate

Splits never put clips of the same group on both sides:
  * signer split when samples carry signer ids (consented recording sessions, signer tags);
  * otherwise INCLUDE clips are grouped by recording session (runs of camera file numbers "MVI_4586..4598"),
    a PROXY for "unseen signer" - the dataset does not say who signed;
  * samples without any grouping information (the Kaggle photos) are split per sample, which is optimistic
    (near-identical photos of the same person can land on both sides) and reported separately.
A fixed set of signs is left out of training in every fold: their clips are the out-of-vocabulary (OOV) test
set, together with random hand motions. Thresholds are calibrated on half of the held-out predictions (in-
vocabulary only, target false-reject rate below 5%) and reported on the other half.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from backend import config, model as model_mod  # noqa: E402
from backend.features import parse_frames, trim  # noqa: E402

SESSION_GAP = 30          # camera file numbers further apart than this start a new recording session
FRR_TARGET = 0.05         # at most this share of in-vocabulary signs may be rejected ...
FRR_CALIB = 0.04          # ... so calibrate to a little less, leaving room for the report half
PRECISION_TARGET = 0.95   # "confident" should be right at least this often ...
PRECISION_CALIB = 0.97    # ... so calibrate to a little more (at the bare target the report half fell to 93.7%)


# ---- data ------------------------------------------------------------------------------------------------
def load_store(data_dir: Path | None) -> list[dict]:
    from backend.store import Store

    store = Store(data_dir)
    meta = store._meta()
    vocab = store.vocab_map()
    out = []
    for label, sid, frames in store.iter_samples():
        m = meta.get(f"{label}/{sid}", {})
        out.append({"label": label, "frames": frames, "signer": m.get("signer"), "file": m.get("file"),
                    "source": m.get("source") or "untagged", "kind": vocab.get(label, {}).get("kind", "word")})
    return out


def assign_groups(samples: list[dict]) -> str:
    """Sets s["group"] (None = no grouping) and s["split"] ("signer" | "session" | "sample"). Returns the split used."""
    if any(s.get("signer") for s in samples):
        for s in samples:
            s["group"], s["split"] = (f"signer:{s['signer']}", "signer") if s.get("signer") else (None, "sample")
        return "signer"
    nums = {}
    for s in samples:
        m = re.search(r"MVI_(\d+)", s.get("file") or "")
        if m:
            nums[id(s)] = int(m.group(1))
    starts, prev = {}, None
    for n in sorted(set(nums.values())):
        starts[n] = n if prev is None or n - prev > SESSION_GAP else starts[prev]
        prev = n
    for s in samples:
        n = nums.get(id(s))
        s["group"], s["split"] = (f"session:{starts[n]}", "session") if n is not None else (s.get("group"), s.get("split", "sample"))
        if s["group"] is None:
            s["split"] = "sample"
    return "session" if nums else "sample"


def make_folds(samples: list[dict], k: int, seed: int) -> list[int]:
    """Fold index per sample: whole groups go to one fold (balanced by size); ungrouped samples are
    spread over the folds per sign."""
    rng = np.random.default_rng(seed)
    fold = [-1] * len(samples)
    groups = defaultdict(list)
    for i, s in enumerate(samples):
        if s.get("group"):
            groups[s["group"]].append(i)
    load = [0] * k
    for g in sorted(groups, key=lambda g: (-len(groups[g]), g)):
        f = int(np.argmin(load))
        for i in groups[g]:
            fold[i] = f
        load[f] += len(groups[g])
    per_label = defaultdict(list)
    for i, s in enumerate(samples):
        if fold[i] < 0:
            per_label[s["label"]].append(i)
    for label in sorted(per_label):
        idx = per_label[label]
        rng.shuffle(idx)
        off = int(rng.integers(k))
        for j, i in enumerate(idx):
            fold[i] = (j + off) % k
    return fold


def pick_oov(samples: list[dict], n_words: int = 4, n_spell: int = 3) -> list[str]:
    """A fixed, spread-out set of signs to leave out of training (half words/phrases, half letters/digits)."""
    labels = sorted({s["label"] for s in samples})
    kinds = {s["label"]: s["kind"] for s in samples}
    words = [l for l in labels if kinds[l] not in ("letter", "digit")]
    spell = [l for l in labels if kinds[l] in ("letter", "digit")]
    pick = lambda xs, n: [xs[int(i * len(xs) / n)] for i in range(n)] if len(xs) >= 3 * n else []  # noqa: E731
    return pick(words, n_words) + pick(spell, n_spell)


def random_motions(samples: list[dict], n: int, rng) -> list[list[dict]]:
    """Incoherent hand movement: hand frames drawn from random clips of random signs, in random order,
    on the body pose of a real clip. Nothing like any taught sign."""
    pool = [f for s in samples for f in s["frames"] if f.get("l") or f.get("r")]
    out = []
    for _ in range(n):
        base = samples[int(rng.integers(len(samples)))]["frames"]
        seq = []
        for f in base:
            h = pool[int(rng.integers(len(pool)))]
            seq.append({**({"p": f["p"]} if f.get("p") else {}), **{k: h[k] for k in ("l", "r") if h.get(k)}})
        out.append(seq)
    return out


# ---- metrics ------------------------------------------------------------------------------------------------
def summarize(rows: list[dict], labels: list[str]) -> dict:
    """rows: {true, pred: [ids], probs: [p], novelty}. Top-1/top-3, macro-F1, per-sign P/R/F1, confusions, calibration."""
    if not rows:
        return {}
    y = [r["true"] for r in rows]
    p1 = [r["pred"][0] for r in rows]
    top1 = float(np.mean([a == b for a, b in zip(y, p1)]))
    top3 = float(np.mean([r["true"] in r["pred"][:3] for r in rows]))
    per = {}
    for l in sorted(set(y)):
        tp = sum(1 for a, b in zip(y, p1) if a == l and b == l)
        fp = sum(1 for a, b in zip(y, p1) if a != l and b == l)
        fn = sum(1 for a, b in zip(y, p1) if a == l and b != l)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[l] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
                  "support": tp + fn}
    conf = Counter((a, b) for a, b in zip(y, p1) if a != b)
    bins = []
    probs = np.array([r["probs"][0] for r in rows])
    hit = np.array([a == b for a, b in zip(y, p1)], dtype=float)
    ece = 0.0
    for lo in np.linspace(0, 0.9, 10):
        m = (probs >= lo) & (probs < lo + 0.1 if lo < 0.9 else probs <= 1.0)
        if m.any():
            bins.append({"bin": f"{lo:.1f}-{lo + 0.1:.1f}", "n": int(m.sum()), "confidence": round(float(probs[m].mean()), 3),
                         "accuracy": round(float(hit[m].mean()), 3)})
            ece += m.sum() / len(rows) * abs(probs[m].mean() - hit[m].mean())
    return {"n": len(rows), "top1": round(top1, 4), "top3": round(top3, 4),
            "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4), "per_sign": per,
            "confusions": [{"true": a, "predicted": b, "count": c} for (a, b), c in conf.most_common(20)],
            "calibration": bins, "ece": round(float(ece), 4)}


def _margin(r):
    return r["probs"][0] - (r["probs"][1] if len(r["probs"]) > 1 else 0.0)


def state_counts(rows: list[dict], th: dict) -> dict:
    out = Counter()
    for r in rows:
        st = model_mod.confidence_state([{"prob": p, "novelty": r["novelty"] if i == 0 else None}
                                         for i, p in enumerate(r["probs"])], th)
        out[st] += 1
        if "true" in r and st != "rejected":
            out[f"{st}_correct"] += int(r["pred"][0] == r["true"])
    return dict(out)


def calibrate(rows: list[dict]) -> dict:
    """Thresholds from in-vocabulary held-out predictions only (never from the OOV set)."""
    nov = np.array([r["novelty"] for r in rows if r["novelty"] is not None]) if rows else np.array([])
    reject_novelty = float(np.quantile(nov, 1 - FRR_CALIB / 2)) if len(nov) else config.DEFAULT_THRESHOLDS["reject_novelty"]

    def frr(rp):
        return np.mean([r["probs"][0] < rp or (r["novelty"] is not None and r["novelty"] > reject_novelty) for r in rows])

    reject_prob = 0.0
    for rp in np.arange(0.0, 0.91, 0.01):
        if frr(rp) <= FRR_CALIB:
            reject_prob = float(round(rp, 2))
    ok = [r for r in rows if r["pred"][0] == r["true"] and r["novelty"] is not None]
    confident_novelty = float(np.quantile([r["novelty"] for r in ok], 0.9)) if ok else 1.5
    confident_margin = 0.10
    confident_prob = 0.99
    for cp in np.arange(max(reject_prob, 0.05), 1.0, 0.01):
        sel = [r for r in rows if r["probs"][0] >= cp and _margin(r) >= confident_margin
               and (r["novelty"] is None or r["novelty"] <= confident_novelty)]
        if len(sel) >= 10 and np.mean([r["pred"][0] == r["true"] for r in sel]) >= PRECISION_CALIB:
            confident_prob = float(round(cp, 2))
            break
    return {"reject_prob": reject_prob, "reject_novelty": round(reject_novelty, 3), "confident_prob": confident_prob,
            "confident_margin": confident_margin, "confident_novelty": round(confident_novelty, 3)}


# ---- the evaluation ------------------------------------------------------------------------------------------
SPELL_KINDS = ("letter", "digit")


def mode_filter(kinds: dict[str, str], kind: str):
    """What the app's mode allows for an input of this kind: words mode -> word/phrase signs, fingerspell mode ->
    letters/digits (the /api/predict "mode")."""
    spell = kind in SPELL_KINDS
    return lambda sid: (kinds.get(sid, "word") in SPELL_KINDS) == spell


def live_input(s: dict) -> list[dict] | None:
    """What the live app sends for this clip: the browser segmenter's cut for word/phrase signs (None: nothing is
    sent), the frames without the body pose for letters/digits when the model learns them that way."""
    from backend.features import without_pose
    from backend.segment import live_cut
    if s.get("kind") in SPELL_KINDS:
        return without_pose(s["frames"]) if config.SPELL_WITHOUT_POSE else s["frames"]
    return live_cut(s["frames"])


def predict_rows(mdl, items, labels_known=True, kinds: dict[str, str] | None = None) -> list[dict]:
    rows = []
    for it in items:
        if it.get("frames") is None:                             # live mode: the app would send nothing
            if labels_known:
                rows.append({"pred": ["<missed>"], "probs": [0.0], "novelty": None, "missed": True,
                             "split": it.get("split", "sample"), "true": it["label"]})
            continue
        allow = mode_filter(kinds, it.get("kind", "word")) if kinds else None
        try:
            preds = mdl.predict(it["frames"], top_k=5, allow=allow)
        except ValueError:
            continue                                             # no hands: the app would never send this
        r = {"pred": [p["id"] for p in preds], "probs": [p["prob"] for p in preds], "novelty": preds[0].get("novelty"),
             "split": it.get("split", "sample")}
        if labels_known:
            r["true"] = it["label"]
        rows.append(r)
    return rows


def evaluate(samples: list[dict], k: int = 5, augment: int = 6, model_name: str = "svm", seed: int = config.RANDOM_SEED,
             oov: list[str] | None = None, n_random: int = 150, log=print, live: bool = False) -> dict:
    """live=True evaluates the app as used: training clips prepared like the app's trainer
    (model.training_view), test inputs as the live app sends them (live_input), and each input compared only
    with the signs its mode allows (words vs fingerspelling)."""
    samples, split, oov, fold = prepare(samples, k, seed, oov)
    kinds = {s["label"]: s.get("kind", "word") for s in samples} if live else None
    view = (lambda s: {**s, "frames": live_input(s)}) if live else (lambda s: s)
    rng = np.random.default_rng(seed)
    noise = random_motions(samples, n_random, rng)
    rows, oov_rows, rnd_rows = [], [], []
    times = []
    for f in range(k):
        train = [(s["label"], s["frames"]) for s, fi in zip(samples, fold) if fi != f and s["label"] not in oov]
        if live:
            train = model_mod.training_view(train, kinds)
        test = [view(s) for s, fi in zip(samples, fold) if fi == f]
        t0 = time.time()
        mdl, _ = model_mod.train(train, augment=augment, seed=seed + f, model_name=model_name)
        times.append(time.time() - t0)
        rows += predict_rows(mdl, [s for s in test if s["label"] not in oov], kinds=kinds)
        oov_rows += predict_rows(mdl, [s for s in test if s["label"] in oov], labels_known=False, kinds=kinds)
        rnd_rows += predict_rows(mdl, [{"frames": x, "kind": "word"} for x in noise[f::k]], labels_known=False,
                                 kinds=kinds)
        log(f"fold {f + 1}/{k}: trained on {len(train)} clips in {times[-1]:.0f}s, tested {len(test)}")
        del mdl
    labels = sorted({s["label"] for s in samples if s["label"] not in oov})
    # calibrate on a random half of the held-out predictions, report on the other half
    sent = [r for r in rows if not r.get("missed")]            # cut-offs only apply to what the app sends
    idx = np.random.default_rng(seed).permutation(len(sent))
    cal = [sent[i] for i in idx[: len(sent) // 2]]
    rep = [sent[i] for i in idx[len(sent) // 2:]]
    th = calibrate(cal)
    res = {
        "date": date.today().isoformat(), "split": split, "folds": k, "augment": augment, "model": model_name, "seed": seed,
        "live": live, "train_view": config.TRAIN_VIEW if live else "full", "feature_set": config.FEATURE_SET,
        "spell_without_pose": bool(live and config.SPELL_WITHOUT_POSE),
        "missed_by_segmenter": sum(1 for r in rows if r.get("missed")),
        "n_samples": len(samples), "n_signs": len(labels), "oov_signs": oov,
        "groups": {sp: len({s["group"] for s in samples if s["split"] == sp and s.get("group")}) for sp in ("signer", "session")},
        "samples_by_split": dict(Counter(s["split"] for s in samples if s["label"] not in oov)),
        "train_seconds_per_fold": round(float(np.mean(times)), 1),
        "overall": summarize(rows, labels),
        "by_split": {sp: summarize([r for r in rows if r["split"] == sp], labels) for sp in sorted({r["split"] for r in rows})},
        "thresholds": {**th, "calibrated": True},
        "threshold_report": {
            "calibration_rows": len(cal), "report_rows": len(rep),
            "false_reject_rate": round(state_counts(rep, th).get("rejected", 0) / max(1, len(rep)), 4),
            "in_vocab_states": state_counts(rep, th),
            "oov_states": state_counts(oov_rows, th), "oov_n": len(oov_rows),
            "random_states": state_counts(rnd_rows, th), "random_n": len(rnd_rows),
            "default_thresholds": {"in_vocab": state_counts(rep, config.DEFAULT_THRESHOLDS),
                                   "oov": state_counts(oov_rows, config.DEFAULT_THRESHOLDS),
                                   "random": state_counts(rnd_rows, config.DEFAULT_THRESHOLDS)},
        },
        # held-out predictions, so the cut-offs can be recalibrated without retraining (--recalibrate)
        "_rows": {"calibration": cal, "report": rep, "oov": oov_rows, "random": rnd_rows},
    }
    return res


def prepare(samples: list[dict], k: int, seed: int, oov: list[str] | None):
    """Usable clips, split type, OOV signs and fold per clip - identical for every model compared."""
    samples = [s for s in samples if _usable(s["frames"])]
    split = assign_groups(samples)
    oov = pick_oov(samples) if oov is None else oov
    counts = Counter(s["label"] for s in samples)
    samples = [s for s in samples if counts[s["label"]] >= config.MIN_SAMPLES_PER_SIGN * 2 or s["label"] in oov]
    return samples, split, oov, make_folds(samples, k, seed)


def compare_models(samples: list[dict], kind: str, k: int = 5, augment: int = 6, model_name: str = "svm",
                   seed: int = config.RANDOM_SEED, max_folds: int | None = None, epochs: int = 20, hidden: int = 64,
                   minutes: float = 20.0, log=print) -> dict:
    """Baseline vs. a small sequence model on the SAME folds and augmentation, one model at a time (low memory).
    Stops after ``max_folds`` folds or when the time budget is used up, and says so in the result."""
    import gc

    import seqmodel

    samples, split, oov, fold = prepare(samples, k, seed, None)
    labels = sorted({s["label"] for s in samples if s["label"] not in oov})
    base_rows, seq_rows, bt, st = [], [], [], []
    t_start, done = time.time(), 0
    for f in range(min(k, max_folds or k)):
        if (time.time() - t_start) / 60 > minutes:
            log(f"time budget of {minutes} min used up after {done} folds")
            break
        train = [(s["label"], s["frames"]) for s, fi in zip(samples, fold) if fi != f and s["label"] not in oov]
        test = [s for s, fi in zip(samples, fold) if fi == f and s["label"] not in oov]
        t0 = time.time()
        mdl, _ = model_mod.train(train, augment=augment, seed=seed + f, model_name=model_name)
        bt.append(time.time() - t0)
        base_rows += predict_rows(mdl, test)
        del mdl
        gc.collect()
        t0 = time.time()
        seq_rows += seqmodel.fit_predict(kind, train, test, augment, seed + f, epochs=epochs, hidden=hidden)
        st.append(time.time() - t0)
        gc.collect()
        done += 1
        log(f"fold {f + 1}/{k}: {model_name} {bt[-1]:.0f}s, {kind} {st[-1]:.0f}s, {len(test)} test clips")

    def block(rows):
        return {"overall": summarize(rows, labels),
                "by_split": {sp: summarize([r for r in rows if r["split"] == sp], labels) for sp in sorted({r["split"] for r in rows})}}

    return {"date": date.today().isoformat(), "split": split, "folds_total": k, "folds_run": done,
            "limited": done < k, "epochs": epochs, "hidden": hidden, "augment": augment,
            "baseline": {"model": model_name, "train_seconds_per_fold": round(float(np.mean(bt)), 1) if bt else None, **block(base_rows)},
            "candidate": {"model": kind, "train_seconds_per_fold": round(float(np.mean(st)), 1) if st else None, **block(seq_rows)}}


def _usable(frames) -> bool:
    try:
        trim(*parse_frames(frames))
        return True
    except ValueError:
        return False


# ---- report ------------------------------------------------------------------------------------------------------
def write_report(res: dict, path: Path, names: dict[str, str]) -> None:
    nm = lambda i: names.get(i, i)  # noqa: E731
    o, tr = res["overall"], res["threshold_report"]
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731

    def share(st, key, n):
        return pct(st.get(key, 0) / n) if n else "-"

    L = ["# Evaluation report", "",
         f"Generated by `python scripts/evaluate.py` on {res['date']}. Every number below comes from that run.", "",
         "## Setup", "",
         f"- {res['n_samples']} clips, {res['n_signs']} signs evaluated; {len(res['oov_signs'])} signs left out of training as the "
         f"out-of-vocabulary set: {', '.join(nm(x) for x in res['oov_signs'])}.",
         f"- {res['folds']}-fold held-out evaluation, classifier `{res['model']}`, augmentation x{res['augment']}, "
         f"{res['train_seconds_per_fold']} s training per fold on this machine.",
         f"- Split: **{res['split']}**. Groups: {res['groups']}. Held-out clips per split type: {res['samples_by_split']}.",
         "  - `session` = INCLUDE clips grouped by recording session (runs of camera file numbers). Whole sessions are held out. "
         "This is a **proxy** for unseen signers: the dataset does not label signers, and one person may appear in several sessions.",
         "  - `sample` = clips with no grouping information (the Kaggle letter/digit photos): split per photo. "
         "Near-identical photos can fall on both sides, so these numbers are **optimistic**.",
         "  - `signer` = recordings with a signer id (none yet unless recording sessions were run).", "",
         "## Accuracy on held-out clips", "", "| Split | Clips | Top-1 | Top-3 | Macro-F1 | ECE |", "|---|---:|---:|---:|---:|---:|"]
    for sp, m in [("all", o)] + sorted(res["by_split"].items()):
        if m:
            L.append(f"| {sp} | {m['n']} | {pct(m['top1'])} | {pct(m['top3'])} | {m['macro_f1']:.3f} | {m['ece']:.3f} |")
    L += ["", "## Weakest signs (F1, all held-out clips)", "", "| Sign | Precision | Recall | F1 | Clips |", "|---|---:|---:|---:|---:|"]
    for l, m in sorted(o["per_sign"].items(), key=lambda x: (x[1]["f1"], x[0]))[:20]:
        L.append(f"| {nm(l)} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | {m['support']} |")
    L += ["", "## Most frequent confusions", "", "| True sign | Predicted as | Count |", "|---|---|---:|"]
    L += [f"| {nm(c['true'])} | {nm(c['predicted'])} | {c['count']} |" for c in o["confusions"][:15]]
    L += ["", "## Calibration (top-1 probability vs. how often it is right)", "", "| Probability | Clips | Mean probability | Accuracy |",
          "|---|---:|---:|---:|"]
    L += [f"| {b['bin']} | {b['n']} | {b['confidence']:.2f} | {b['accuracy']:.2f} |" for b in o["calibration"]]
    th = res["thresholds"]
    n_in, n_oov, n_rnd = sum(v for k, v in tr["in_vocab_states"].items() if not k.endswith("_correct")), tr["oov_n"], tr["random_n"]
    st_in, st_oov, st_rnd = tr["in_vocab_states"], tr["oov_states"], tr["random_states"]
    L += ["", "## Confidence states and unknown-sign rejection", "",
          f"Thresholds calibrated on {tr['calibration_rows']} held-out in-vocabulary clips (never on the OOV set): "
          f"not understood if probability < {th['reject_prob']} or novelty > {th['reject_novelty']}; confident if probability >= "
          f"{th['confident_prob']}, gap to the 2nd guess >= {th['confident_margin']} and novelty <= {th['confident_novelty']}.",
          f"Reported on the other {tr['report_rows']} held-out clips:", "",
          "| Input | Clips | Confident | Uncertain | Not understood |", "|---|---:|---:|---:|---:|",
          f"| In-vocabulary signs | {n_in} | {share(st_in, 'confident', n_in)} (top-1 right in {share(st_in, 'confident_correct', st_in.get('confident', 0))}) | "
          f"{share(st_in, 'uncertain', n_in)} (top-1 right in {share(st_in, 'uncertain_correct', st_in.get('uncertain', 0))}) | **{share(st_in, 'rejected', n_in)}** (false rejects) |",
          f"| Out-of-vocabulary signs (never trained) | {n_oov} | {share(st_oov, 'confident', n_oov)} | {share(st_oov, 'uncertain', n_oov)} | **{share(st_oov, 'rejected', n_oov)}** caught |",
          f"| Random hand motions | {n_rnd} | {share(st_rnd, 'confident', n_rnd)} | {share(st_rnd, 'uncertain', n_rnd)} | **{share(st_rnd, 'rejected', n_rnd)}** caught |",
          "", f"False-reject rate on the report half: **{pct(tr['false_reject_rate'])}** (target < {pct(FRR_TARGET)}).",
          "An OOV sign that is shown as *uncertain* is not spoken but is still displayed with a question mark; only "
          "*confident* OOV results are silent errors.", ""]
    d = tr["default_thresholds"]
    dn = lambda st: sum(v for k, v in st.items() if not k.endswith("_correct"))  # noqa: E731
    L += [f"For comparison, the uncalibrated defaults: in-vocabulary rejected {share(d['in_vocab'], 'rejected', dn(d['in_vocab']))}, "
          f"OOV caught {share(d['oov'], 'rejected', dn(d['oov']))}, random motions caught {share(d['random'], 'rejected', dn(d['random']))}.", ""]
    for cp in sorted((ROOT / "reports").glob("compare_*.json")):
        c = json.loads(cp.read_text(encoding="utf-8"))
        L += [f"## Baseline vs. {c['candidate']['model']} sequence model (identical folds and augmentation)", "",
              f"From `python scripts/evaluate.py --compare {c['candidate']['model']}` ({c['date']}): {c['folds_run']} of "
              f"{c['folds_total']} folds, {c['epochs']} epochs, width {c['hidden']}, augmentation x{c['augment']}."
              + (" **Limited comparison**: not all folds were run, to fit this laptop's memory and time." if c["limited"] else "")
              + (f" Both models used augmentation x{c['augment']} (the main evaluation above used x{res['augment']}), so"
                 " compare the two models with each other, not with the tables above." if c["augment"] != res["augment"] else ""),
              "", "| Model | Split | Clips | Top-1 | Top-3 | Macro-F1 | Train s/fold |", "|---|---|---:|---:|---:|---:|---:|"]
        for b in (c["baseline"], c["candidate"]):
            for sp, m in [("all", b["overall"])] + sorted(b["by_split"].items()):
                if m:
                    L.append(f"| {b['model']} | {sp} | {m['n']} | {pct(m['top1'])} | {pct(m['top3'])} | {m['macro_f1']:.3f} | {b['train_seconds_per_fold']} |")
        L.append("")
    L += ["## What this does not tell you", "",
          "- Accuracy for real users on real webcams/phones: unmeasured. These clips come from two datasets recorded with fixed cameras.",
          "- Accuracy for signers the model has never seen: only approximated by the session split.",
          "- Continuous signing: every clip here is one isolated sign.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--fixture", type=Path, help="evaluate a fixture (.json.gz list of {label, frames, file, kind}) instead")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--augment", type=int, default=6)
    ap.add_argument("--model", default="svm", choices=["svm", "logreg", "mlp", "cnn"])
    ap.add_argument("--compare", choices=["cnn", "gru"], help="instead: compare the baseline with a small PyTorch "
                    "sequence model on the same folds (writes reports/compare_<model>.json)")
    ap.add_argument("--max-folds", type=int, help="--compare: stop after this many folds")
    ap.add_argument("--epochs", type=int, default=20, help="--compare: training epochs of the sequence model")
    ap.add_argument("--hidden", type=int, default=64, help="--compare: width of the sequence model")
    ap.add_argument("--minutes", type=float, default=20, help="--compare: time budget; no new fold starts after it")
    ap.add_argument("--random", type=int, default=150, help="random hand-motion inputs for the rejection test")
    ap.add_argument("--no-oov", action="store_true", help="train on every sign (no out-of-vocabulary set)")
    ap.add_argument("--live", action="store_true", help="evaluate as the app is used: train like the app's trainer "
                    "(ISL_TRAIN_VIEW, ISL_SPELL_WITHOUT_POSE), test on what the live app sends, mode-aware")
    ap.add_argument("--apply", action="store_true", help="save the calibrated thresholds for the app (data/models/thresholds.json)")
    ap.add_argument("--report", type=Path, default=ROOT / "EVAL_REPORT.md")
    ap.add_argument("--out-json", type=Path, default=ROOT / "reports" / "eval.json")
    ap.add_argument("--report-only", action="store_true", help="rebuild EVAL_REPORT.md from --out-json (and any "
                    "reports/compare_*.json) without training anything")
    ap.add_argument("--recalibrate", action="store_true", help="recalibrate the thresholds from the held-out "
                    "predictions of the last run (<out-json>_rows.json) without training anything")
    a = ap.parse_args()
    if a.recalibrate:
        from backend.store import Store

        res = json.loads(a.out_json.read_text(encoding="utf-8"))
        rows = json.loads(a.out_json.with_name(a.out_json.stem + "_rows.json").read_text(encoding="utf-8"))
        th = calibrate(rows["calibration"])
        res["thresholds"] = {**th, "calibrated": True}
        res["threshold_report"].update({
            "false_reject_rate": round(state_counts(rows["report"], th).get("rejected", 0) / max(1, len(rows["report"])), 4),
            "in_vocab_states": state_counts(rows["report"], th), "oov_states": state_counts(rows["oov"], th),
            "random_states": state_counts(rows["random"], th)})
        a.out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
        write_report(res, a.report, {k: v["label"] for k, v in Store(a.data_dir).vocab_map().items()})
        print(f"thresholds: {res['thresholds']}")
        print(f"report half: {res['threshold_report']['in_vocab_states']}")
        if a.apply:
            save_thresholds(res, a.data_dir)
        return 0
    if a.report_only:
        from backend.store import Store

        write_report(json.loads(a.out_json.read_text(encoding="utf-8")), a.report,
                     {k: v["label"] for k, v in Store(a.data_dir).vocab_map().items()})
        print(f"Rebuilt {a.report} from {a.out_json}")
        return 0
    if a.fixture:
        with gzip.open(a.fixture, "rt", encoding="utf-8") as f:
            samples = json.load(f)
        names = {s["label"]: s.get("name", s["label"]) for s in samples}
    else:
        samples = load_store(a.data_dir)
        from backend.store import Store

        names = {k: v["label"] for k, v in Store(a.data_dir).vocab_map().items()}
    if a.compare:
        c = compare_models(samples, a.compare, a.folds, a.augment, a.model, max_folds=a.max_folds, epochs=a.epochs,
                           hidden=a.hidden, minutes=a.minutes)
        out = ROOT / "reports" / f"compare_{a.compare}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(c, indent=1), encoding="utf-8")
        for b in (c["baseline"], c["candidate"]):
            o = b["overall"]
            print(f"{b['model']:7s} top-1 {o['top1']:.3f} top-3 {o['top3']:.3f} macro-F1 {o['macro_f1']:.3f} "
                  f"({b['train_seconds_per_fold']} s/fold, {c['folds_run']}/{c['folds_total']} folds)")
        print(f"Wrote {out}; the next run without --compare adds it to EVAL_REPORT.md")
        return 0
    res = evaluate(samples, a.folds, a.augment, a.model, oov=[] if a.no_oov else None, n_random=a.random, live=a.live)
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    rows_file = a.out_json.with_name(a.out_json.stem + "_rows.json")
    rows_file.write_text(json.dumps(res.pop("_rows")), encoding="utf-8")
    a.out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if not a.fixture:
        write_report(res, a.report, names)
        print(f"Wrote {a.report} and {a.out_json}")
    o = res["overall"]
    print(f"top-1 {o['top1']:.3f}  top-3 {o['top3']:.3f}  macro-F1 {o['macro_f1']:.3f}  ({res['split']} split, {o['n']} held-out clips)")
    print(f"thresholds: {res['thresholds']}")
    if a.apply and not a.fixture:
        save_thresholds(res, a.data_dir)
    return 0


def save_thresholds(res: dict, data_dir: Path | None) -> None:
    from backend.store import Store

    th = {**res["thresholds"], "calibrated_on": f"{res['date']}, {res['split']} split, {res['threshold_report']['calibration_rows']} clips"}
    p = Store(data_dir).models_dir / "thresholds.json"
    p.write_text(json.dumps(th, indent=1), encoding="utf-8")
    print(f"Saved thresholds to {p} - the app uses them from the next prediction on.")


if __name__ == "__main__":
    sys.exit(main())
