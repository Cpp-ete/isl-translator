"""Live-parity evaluation: how the model does on the frames the live app actually sends.

The live app does not send whole clips: frontend/js/segmenter.js cuts a sign from "hands raised above the raise
line" to "hands lowered/still", while training clips run from the first to the last frame with a visible hand
(including raising and lowering the hands). This script cuts every word/phrase clip with the browser's own
segmenter (backend/segment.py, identical to the browser's) and compares, on the same grouped held-out folds as
scripts/evaluate.py (recording sessions never on both sides):

  full->full   train on whole clips, test on whole clips  (what the evaluation used to measure)
  full->live   train on whole clips, test on live cuts    (what a user gets with the old training)
  live->live   train on live cuts,   test on live cuts    (training matched to the app)
  both->live   train on whole clips and live cuts, test on live cuts

Clips the segmenter never cuts (hands never raised above the line) count as errors in the *_live columns
("missed"), because the app would never recognise them.

    python scripts/parity_eval.py --model svm --out reports/parity_svm.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_store, predict_rows, prepare, summarize

from backend import config
from backend import model as model_mod
from backend.segment import live_cut

WORD_KINDS = ("word", "phrase")


def live_cuts(samples: list[dict], fps: float = 30.0, raise_line: float = 0.6) -> list[list[dict] | None]:
    """Frames the live app would send for each clip (longest segment), or None when it sends nothing.
    backend/segment.py is the Python port of the browser segmenter (identical cuts: tests/test_segment_parity.py)."""
    return [live_cut(s["frames"], fps, raise_line) for s in samples]


def run(model_name: str, k: int, augment: int, seed: int, conditions: list[str], log=print) -> dict:
    samples, split, _, fold = prepare(load_store(None), k, seed, oov=[])
    keep = [i for i, s in enumerate(samples) if s["kind"] in WORD_KINDS]
    samples, fold = [samples[i] for i in keep], [fold[i] for i in keep]
    t0 = time.time()
    cuts = live_cuts(samples)
    log(f"{len(samples)} word/phrase clips, {sum(c is None for c in cuts)} never cut by the live segmenter "
        f"({time.time() - t0:.0f}s)")
    labels = sorted({s["label"] for s in samples})
    rows = {c: [] for c in conditions}
    missed = {c: 0 for c in conditions}
    for f in range(k):
        tr = [i for i in range(len(samples)) if fold[i] != f]
        te = [i for i in range(len(samples)) if fold[i] == f]
        for cond in conditions:
            src, dst = cond.split("->")
            if src == "both":       # whole clips and their live cuts
                train = [(samples[i]["label"], samples[i]["frames"]) for i in tr] +                         [(samples[i]["label"], cuts[i]) for i in tr if cuts[i] is not None]
            else:
                train = [(samples[i]["label"], (cuts[i] if src == "live" and cuts[i] is not None else samples[i]["frames"]))
                         for i in tr]
            mdl, _ = model_mod.train(train, augment=augment, seed=seed + f, model_name=model_name)
            items = []
            for i in te:
                frames = samples[i]["frames"] if dst == "full" else cuts[i]
                if frames is None:
                    missed[cond] += 1
                    rows[cond].append({"true": samples[i]["label"], "pred": ["<missed>"], "probs": [0.0],
                                       "novelty": None, "split": samples[i]["split"]})
                    continue
                items.append({**samples[i], "frames": frames})
            rows[cond] += predict_rows(mdl, items)
            log(f"fold {f + 1}/{k} {cond}: trained {len(train)}, tested {len(te)}")
            del mdl
    out = {"model": model_name, "folds": k, "augment": augment, "split": split, "n_clips": len(samples),
           "n_signs": len(labels), "never_cut": sum(c is None for c in cuts), "feature_set": config.FEATURE_SET,
           "conditions": {}}
    for cond in conditions:
        r = rows[cond]
        out["conditions"][cond] = {"overall": summarize(r, labels), "missed": missed[cond],
                                   "session": summarize([x for x in r if x["split"] == "session"], labels)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="svm", choices=["svm", "logreg", "mlp", "cnn"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--augment", type=int, default=6)
    ap.add_argument("--conditions", nargs="+", default=["full->full", "full->live", "live->live"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = run(a.model, a.folds, a.augment, config.RANDOM_SEED, a.conditions)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for cond, r in res["conditions"].items():
        s, o = r["session"], r["overall"]
        print(f"{res['model']:6s} {cond:11s} top-1 {o['top1']:.3f} top-3 {o['top3']:.3f} macro-F1 {o['macro_f1']:.3f} "
              f"| held-out sessions n={s['n']} top-1 {s['top1']:.3f} macro-F1 {s['macro_f1']:.3f} | missed {r['missed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
