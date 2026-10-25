"""Demo preset: the signs the current model recognises best, and short sentences made only from them.

Ranked by the F1 measured on held-out recording sessions (reports/eval.json, scripts/evaluate.py) when that
evaluation used the same kind of model; otherwise by the trainer's cross-validated F1, which is optimistic
(clips of one session on both sides). Letters and digits are left out (they belong to Fingerspell mode).
"""
from __future__ import annotations

from .translator import assemble

MIN_F1 = 0.85          # a sign is "strong" from this cross-validated F1 upwards ...
MIN_F1_HELDOUT = 0.80  # ... or from this F1 on held-out recording sessions
MAX_WORDS = 12

# Candidate demo sentences as sign-id sequences (ISL order). Only those whose signs are all strong are offered.
SENTENCES = [
    ["w_she", "w_sad"],
    ["w_we", "w_sick"],
    ["w_monday", "w_we", "quiet"],
    ["w_she", "w_rich"],
    ["w_she", "w_weak"],
    ["hello", "p_how_are_you"],
    ["hello", "pleased"],
    ["w_i", "w_happy"],
    ["w_yesterday", "w_i", "w_sick"],
    ["w_tomorrow", "w_we", "w_happy"],
    ["w_they", "w_rich"],
    ["w_we", "w_strong"],
    ["w_he", "w_young"],
    ["w_you", "w_beautiful"],
    ["thank_you"],
    ["good_morning", "p_how_are_you"],
]


def heldout_f1(report: dict | None, evaluation: dict | None) -> dict[str, float] | None:
    """Per-sign F1 on held-out sessions, if ``evaluation`` was made with the model type in ``report``."""
    if not report or not evaluation or evaluation.get("model") != report.get("model"):
        return None
    split = (evaluation.get("by_split") or {}).get("session") or {}
    per = split.get("per_sign") or {}
    return {sid: m["f1"] for sid, m in per.items() if m.get("support")} or None


def preset(report: dict | None, vocab: dict[str, dict], evaluation: dict | None = None) -> dict:
    """{"words": [{id, label, f1}], "sentences": [{ids, gloss, text}], "min_f1", "measure"}; empty without a model."""
    if not report:
        return {"min_f1": MIN_F1, "measure": "none", "words": [], "sentences": []}
    held = heldout_f1(report, evaluation)
    if held:
        scores, cut, measure = held, MIN_F1_HELDOUT, "held-out sessions"
    else:
        scores = {sid: m.get("f1", 0) for sid, m in (report.get("per_sign") or {}).items()}
        cut, measure = MIN_F1, "cross-validation"
    trained = set(report.get("labels") or [])
    strong = {sid: f for sid, f in scores.items()
              if f >= cut and sid in trained and vocab.get(sid, {}).get("kind") in ("word", "phrase")}
    words = sorted(strong, key=lambda s: (-strong[s], vocab[s]["label"]))[:MAX_WORDS]
    sentences = []
    for ids in SENTENCES:
        if all(i in strong for i in ids):
            sentences.append({"ids": ids, "gloss": " ".join(vocab[i]["label"].upper() for i in ids),
                              "text": assemble(ids, vocab)["text"]})
        if len(sentences) == 4:
            break
    return {"min_f1": cut, "measure": measure,
            "words": [{"id": s, "label": vocab[s]["label"], "f1": round(strong[s], 3)} for s in words],
            "sentences": sentences}
