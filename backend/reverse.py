"""English -> ISL gloss (text-to-sign planning).

The reverse of translator.py: drops what ISL does not express (articles, "is/am/are", do-support,
"to" after motion verbs), turns possessives and inflected verbs into base signs, puts time first,
verbs last (SOV) and question words at the end, and marks negation after the verb. Words with no
taught sign are fingerspelled when the alphabet is available. Each planned sign is matched to a
recorded sample so the app can replay it as a skeleton animation.
"""
from __future__ import annotations

import re

from .translator import IRREGULAR_PAST, MOTION

DROP = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "to", "do", "does", "did", "of", "will", "shall"}
POSS = {"my": "i", "your": "you", "our": "we", "his": "he", "her": "she", "their": "they", "me": "i", "us": "we", "him": "he", "them": "they"}
NEG = {"not", "no", "never", "cannot", "don't", "doesn't", "didn't", "isn't", "aren't", "can't", "won't", "wasn't", "weren't"}
PAST_BACK = {v: k for k, v in IRREGULAR_PAST.items() if v != k}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", "", s.lower().replace("’", "'")).strip()


def _lemmas(w: str) -> list[str]:
    """Candidate base forms of an English word, most specific first."""
    c = [w]
    if w in PAST_BACK:
        c.append(PAST_BACK[w])
    if w.endswith("ies") and len(w) > 4:
        c.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 3:
        c.append(w[:-2])
    if w.endswith("s") and len(w) > 2:
        c.append(w[:-1])
    if w.endswith("ing") and len(w) > 5:
        c += [w[:-3], w[:-3] + "e"]
    if w.endswith("ed") and len(w) > 4:
        c += [w[:-2], w[:-1]]
    return c


def plan(text: str, vocab: dict[str, dict]) -> dict:
    by_text: dict[str, dict] = {}
    for v in vocab.values():
        if v["kind"] in ("word", "phrase", "digit"):
            by_text.setdefault(_norm(v["text"]), v)
            by_text.setdefault(_norm(v["label"]), v)
    letters = {v["text"].lower(): v for v in vocab.values() if v["kind"] == "letter"}
    longest = max((len(k.split()) for k in by_text if k), default=1)

    question = "?" in text
    words = _norm(text).split()
    items: list[dict] = []          # {"v": entry|None, "word": str, "neg": bool}
    unknown: list[str] = []
    negation = False
    i = 0
    while i < len(words):
        # longest taught phrase first ("thank you", "may i go out")
        hit = None
        for n in range(min(longest, len(words) - i), 0, -1):
            cand = " ".join(words[i:i + n])
            if cand in by_text and (n > 1 or cand not in DROP | NEG | set(POSS)):
                hit = (n, by_text[cand]); break
        if hit:
            items.append({"v": hit[1], "word": words[i]}); i += hit[0]; continue
        w = words[i]; i += 1
        if w in NEG:
            negation = True; continue
        if w in DROP:
            continue
        if w in POSS:
            w = POSS[w]
        if re.fullmatch(r"\d+", w):
            for d in w:
                if d in by_text:
                    items.append({"v": by_text[d], "word": d})
            continue
        v = next((by_text[c] for c in _lemmas(w) if c in by_text), None)
        if v is None and w.endswith("n't"):
            negation = True; continue
        items.append({"v": v, "word": w})

    # ---- ISL order: time first, wh last, verb at the end of its clause ----------------------
    def pos(it): return (it["v"] or {}).get("pos") if it["v"] else None
    time_ = [it for it in items if pos(it) == "time"]
    wh = [it for it in items if pos(it) == "wh"]
    rest = [it for it in items if pos(it) not in ("time", "wh")]
    vi = next((k for k, it in enumerate(rest) if pos(it) == "verb"), None)
    if vi is not None and vi < len(rest) - 1 and not any(pos(it) == "conj" for it in rest):
        verb = rest.pop(vi)
        rest.append(verb)                                       # S V O -> S O V
    ordered = time_ + rest
    if negation:
        neg_sign = by_text.get("not")
        ordered.append({"v": neg_sign, "word": "not"} if neg_sign else {"v": None, "word": "not"})
    ordered += wh

    signs: list[dict] = []
    for it in ordered:
        v = it["v"]
        if v is not None:
            signs.append({"id": v["id"], "label": v["label"], "kind": v["kind"], "spelled": False})
        elif it["word"] == "not":
            unknown.append("not")
        else:
            spell = [letters.get(ch) for ch in it["word"] if ch.isalpha()]
            if spell and all(spell):
                signs += [{"id": l["id"], "label": l["label"], "kind": "letter", "spelled": True, "word": it["word"]} for l in spell]
            else:
                unknown.append(it["word"])
    gloss = " ".join(("-".join(s["label"] for s in g) if g[0]["spelled"] else g[0]["label"]).upper() for g in _group(signs))
    return {"signs": signs, "gloss": gloss, "unknown": unknown, "question": question, "negation": negation}


def _group(signs: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for s in signs:
        if s["spelled"] and out and out[-1][0]["spelled"] and out[-1][0].get("word") == s.get("word"):
            out[-1].append(s)
        else:
            out.append([s])
    return out
