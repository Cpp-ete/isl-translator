"""Fingerspelling parity: letters/digits were trained mostly from photos WITHOUT a body pose (hand-centred
normalisation), but the live app always sends a body pose (shoulder-centred normalisation).

On the same 5 folds as scripts/evaluate.py, among letters/digits only, tested on the photos that DO have a pose
(the live-like input):
  mixed->pose      train as before (pose where the photo had one),  test with pose        (live today)
  mixed->nopose    train as before,                                 test with pose removed
  nopose->nopose   train with pose removed from every letter/digit, test with pose removed (the fix:
                   Fingerspell mode drops the pose, so training and live use the same hand-centred features)

    python scripts/letters_parity.py --model svm --out reports/audit/letters_parity_svm.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from backend import config, model as model_mod  # noqa: E402
from backend.features import without_pose  # noqa: E402
from evaluate import load_store, predict_rows, prepare, summarize  # noqa: E402


def has_pose(frames) -> bool:
    return sum(1 for f in frames if f.get("p")) >= len(frames) / 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="svm", choices=["svm", "logreg", "mlp", "cnn"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--augment", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    samples, _, _, fold = prepare(load_store(None), a.folds, config.RANDOM_SEED, oov=[])
    keep = [i for i, s in enumerate(samples) if s["kind"] in ("letter", "digit")]
    samples, fold = [samples[i] for i in keep], [fold[i] for i in keep]
    labels = sorted({s["label"] for s in samples})
    rows = {"mixed->pose": [], "mixed->nopose": [], "nopose->nopose": []}
    for f in range(a.folds):
        tr = [s for s, fi in zip(samples, fold) if fi != f]
        te = [s for s, fi in zip(samples, fold) if fi == f and has_pose(s["frames"])]
        for src in ("mixed", "nopose"):
            train = [(s["label"], s["frames"] if src == "mixed" else without_pose(s["frames"])) for s in tr]
            mdl, _ = model_mod.train(train, augment=a.augment, seed=config.RANDOM_SEED + f, model_name=a.model)
            if src == "mixed":
                rows["mixed->pose"] += predict_rows(mdl, te)
                rows["mixed->nopose"] += predict_rows(mdl, [{**s, "frames": without_pose(s["frames"])} for s in te])
            else:
                rows["nopose->nopose"] += predict_rows(mdl, [{**s, "frames": without_pose(s["frames"])} for s in te])
            print(f"fold {f + 1}/{a.folds} {src}: trained {len(train)}, tested {len(te)} photos with a pose", flush=True)
    out = {"model": a.model, "n_letters_digits": len(samples), "n_with_pose": sum(has_pose(s["frames"]) for s in samples),
           "conditions": {c: summarize(r, labels) for c, r in rows.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for c, r in out["conditions"].items():
        print(f"{a.model:5s} {c:15s} n={r['n']} top-1 {r['top1']:.3f} top-3 {r['top3']:.3f} macro-F1 {r['macro_f1']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
