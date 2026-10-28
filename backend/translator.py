"""ISL gloss -> English.

Input is the sequence of recognised signs (optionally with non-manual flags from the face and
head: ``question``, ``negation``, ``affirm``). Indian Sign Language is topic-comment / SOV with
time signs first, question words last, no copula and no inflection, so a literal word-for-word
rendering is not English. This module applies a deterministic rule set:

  * fingerspelled letters in a row become one name              R,A,V,I        -> "Ravi"
  * consecutive digits become one number                        1,2,5          -> "125"
  * time signs move to the front and set the tense             YESTERDAY I GO -> "I went"
  * SOV -> SVO                                                  I WATER DRINK  -> "I drink water."
  * the copula is inserted                                      I HAPPY        -> "I am happy."
  * negation (NOT sign or head shake) -> do-support / "not"     I UNDERSTAND (shake) -> "I do not understand."
  * question (WH sign, raised brows) -> inversion and "?"      YOU NAME WHAT  -> "What is your name?"
  * "phrase" signs are complete utterances and are kept verbatim

The rules are intentionally conservative; ``llm.refine`` can optionally polish the result.
"""
from __future__ import annotations

import re

PRON_POSS = {"i": "my", "you": "your", "we": "our", "he": "his", "she": "her", "they": "their"}
MOTION = {"go", "come", "walk", "run", "return", "travel", "move"}
NO_TO = {"home", "here", "there", "back", "outside", "inside", "upstairs", "downstairs", "away"}
LEADING_CONJ = {"if", "although", "unless"}
OPENERS = {"please": "Please", "sorry": "Sorry,", "thanks": "Thanks,", "thank you": "Thank you,",
           "hello": "Hello,", "hi": "Hi,"}
# greeting signs that are a whole utterance on their own
GREETING_PHRASES = {"pleased": "Pleased to meet you."}
# GOOD + a time of day is the greeting ("GOOD MORNING" -> "Good morning."), not "Morning, good."
DAY_PARTS = {"morning", "afternoon", "evening", "night"}
ADJ_WORDS = {"alright", "fine", "okay"}          # signed as greetings, used like adjectives ("YOU ALRIGHT?")
# nouns used without an article ("Mother is a doctor.", "I go to school.")
KIN = {"mother", "father", "brother", "sister", "son", "daughter", "husband", "wife", "grandfather",
       "grandmother", "parent", "family", "baby"}
# places: "WE HOSPITAL" (no verb sign) means going there ("We go to the hospital.")
PLACES = {"hospital", "school", "house", "home", "office", "bank", "market", "shop", "store", "restaurant",
          "library", "court", "temple", "church", "train station", "station", "university", "park", "city",
          "village", "college", "hostel", "canteen", "street", "road", "ground", "kitchen", "bathroom",
          "bedroom"}
# role nouns: "SHE TEACHER GOOD" describes her ("She is a good teacher."), it is not "her teacher"
ROLES = {"teacher", "student", "doctor", "lawyer", "patient", "waiter", "secretary", "priest", "police", "manager",
         "director", "engineer", "farmer", "nurse", "man", "woman", "boy", "girl", "child", "king", "queen",
         "player", "friend", "neighbour", "principal"}
# part of speech for vocabulary entries that have none (dictionary words added without a category)
COLOURS = {"red", "green", "blue", "yellow", "black", "white", "brown", "pink", "orange", "grey", "gray"}
THINGS = {"car", "bus", "train", "bicycle", "plane", "boat", "truck", "dog", "cat", "bird", "cow", "fish", "horse",
          "book", "pen", "key", "bag", "table", "chair", "bed", "door", "window", "phone", "computer", "money",
          "water", "food", "shirt", "shoes", "dress", "name"}
BARE_PLACES = {"school", "home", "college", "church", "temple", "court", "university", "office"}
IRREGULAR_PAST = {
    "go": "went", "come": "came", "eat": "ate", "drink": "drank", "write": "wrote", "read": "read",
    "have": "had", "know": "knew", "sit": "sat", "stand": "stood", "understand": "understood",
    "give": "gave", "take": "took", "see": "saw", "get": "got", "make": "made", "say": "said",
}


# ---- morphology ------------------------------------------------------------
def _past(v: str) -> str:
    head, _, tail = v.partition(" ")
    p = IRREGULAR_PAST.get(head)
    if p is None:
        if head.endswith("e"):
            p = head + "d"
        elif head.endswith("y") and head[-2:-1] not in "aeiou":
            p = head[:-1] + "ied"
        else:
            p = head + "ed"
    return f"{p} {tail}".strip()


def _third(v: str) -> str:
    head, _, tail = v.partition(" ")
    if head == "have":
        s = "has"
    elif head.endswith(("s", "sh", "ch", "x", "z", "o")):
        s = head + "es"
    elif head.endswith("y") and head[-2:-1] not in "aeiou":
        s = head[:-1] + "ies"
    else:
        s = head + "s"
    return f"{s} {tail}".strip()


def _person(subj: dict | None) -> str:
    """'1' (I), '3' (he/she/noun) or 'p' (you/we/they)."""
    if subj is None:
        return "p"
    t = subj["text"].lower()
    if t == "i":
        return "1"
    if t in ("you", "we", "they"):
        return "p"
    return "3"


def _be(person: str, tense: str) -> str:
    if tense == "past":
        return "was" if person in ("1", "3") else "were"
    return {"1": "am", "3": "is", "p": "are"}[person]


def _article(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def _guess_pos(low: str) -> str:
    if low in COLOURS:
        return "adj"
    if low in THINGS or low in KIN or low in PLACES or low in ROLES:
        return "noun"
    return "other"


# ---- item preparation ------------------------------------------------------
def _normalise(tokens, vocab: dict[str, dict]) -> list[dict]:
    items = []
    for t in tokens:
        sid, flags = (t, {}) if isinstance(t, str) else (t.get("id"), t.get("flags") or {})
        v = vocab.get(sid)
        if v is None:
            continue
        text, kind = re.sub(r"\s*\(.*?\)", "", v["text"]).strip() or v["text"], v["kind"]
        low = text.lower()
        pos = v.get("pos") or ("num" if kind == "digit" else _guess_pos(low) if kind == "word" else "other")
        if kind == "word" and low in GREETING_PHRASES:
            text, kind = GREETING_PHRASES[low], "phrase"
        elif kind == "word" and low in ADJ_WORDS:
            pos = "adj"
        items.append({
            "id": sid, "kind": kind, "text": text, "label": v.get("label", v["text"]), "pos": pos,
            "question": bool(v.get("question")), "flags": {k: True for k, on in flags.items() if on},
        })
    return items


def _merge_greetings(items: list[dict]) -> list[dict]:
    """GOOD followed by MORNING / AFTERNOON / EVENING / NIGHT is one greeting phrase."""
    out: list[dict] = []
    for it in items:
        prev = out[-1] if out else None
        if (prev and prev["kind"] == "word" and prev["text"].lower() == "good" and it["kind"] == "word"
                and it["text"].lower() in DAY_PARTS):
            out[-1] = {**prev, "kind": "phrase", "pos": "other", "text": f"Good {it['text'].lower()}.",
                       "label": f"{prev['label']} {it['label']}", "ids": [prev["id"], it["id"]],
                       "question": prev["question"] or it["question"], "flags": {**prev["flags"], **it["flags"]}}
        else:
            out.append(it)
    return out


def _merge_runs(items: list[dict]) -> list[dict]:
    """Merge digit runs into one number and letter runs into one name."""
    out: list[dict] = []
    for it in items:
        prev = out[-1] if out else None
        if it["kind"] == "digit" and prev and prev["kind"] == "digit" or it["kind"] == "letter" and prev and prev["kind"] == "letter":
            prev["text"] += it["text"]; prev["ids"].append(it["id"]); prev["label"] += it["label"]
        else:
            cur = dict(it); cur["ids"] = it.get("ids") or [it["id"]]
            out.append(cur)
    for it in out:
        if it["kind"] == "letter":
            it["text"] = it["text"][:1].upper() + it["text"][1:].lower()
            it["pos"] = "noun"; it["proper"] = True
        elif it["kind"] == "digit":
            it["pos"] = "num"
    return out


# ---- clause builder --------------------------------------------------------
def _clause(items: list[dict]) -> dict:
    flags = {k for it in items for k in it["flags"]}
    neg = "negation" in flags
    openers: list[str] = []
    times: list[dict] = []
    whs: list[dict] = []
    rest: list[dict] = []
    for it in items:
        p, low = it["pos"], it["text"].lower()
        if p == "neg":
            neg = True
        elif p == "time":
            times.append(it)
        elif p == "wh":
            whs.append(it)
        elif low in OPENERS:
            openers.append(OPENERS[low])
        else:
            rest.append(it)
    question = "question" in flags or bool(whs) or any(it["question"] for it in items)
    tense = "pres"
    for t in times:
        if t["text"].lower() == "yesterday":
            tense = "past"
        elif t["text"].lower() == "tomorrow":
            tense = "future"
    time_txt = [t["text"] for t in times if t["text"].lower() != "now"] + [t["text"] for t in times if t["text"].lower() == "now"]
    modal = next((it for it in items if it["pos"] == "modal"), None)
    rest = [it for it in rest if it["pos"] != "modal"]

    vi = next((i for i, it in enumerate(rest) if it["pos"] == "verb"), None)
    pre, verb, post = (rest[:vi], rest[vi], rest[vi + 1:]) if vi is not None else (rest, None, [])
    if verb is None:
        pre = _possessives(pre)

    # subject: first pronoun, else first noun, among the words before the verb
    def pick_subject(seq):
        for want in ("pron", "noun"):
            for i, it in enumerate(seq):
                if it["pos"] == want:
                    return i
        return None

    si = pick_subject(pre)
    subj = pre[si] if si is not None else None
    others = [it for i, it in enumerate(pre) if i != si]
    wh_txt = [w["text"].lower() for w in whs]
    body: list[str]

    if verb is not None:
        base = verb["text"].lower()
        person = _person(subj)
        obj = _objects(others + post, base)
        sx = [_np(subj)] if subj else []
        if modal is not None:
            aux, main = modal["text"].lower(), base
        elif tense == "future":
            aux, main = "will", base
        elif neg or question:
            aux, main = ("did" if tense == "past" else ("does" if person == "3" else "do")), base
        else:
            aux, main = None, (_past(base) if tense == "past" else (_third(base) if person == "3" else base))
        notw = ["not"] if neg else []
        if modal is not None and neg and aux in ("can",):
            aux, notw = "cannot", []
        if question:
            body = wh_txt + ([aux] if aux else []) + sx + notw + [main] + obj if aux else wh_txt + sx + [main] + obj
        elif aux:
            body = sx + [aux] + notw + [main] + obj
        else:
            body = sx + [main] + obj
        if not subj and not question and neg:  # imperative: "Do not go"
            body = ["do", "not", base] + obj
    else:
        # verbless clause: insert the copula
        person = _person(subj)
        comp = others
        if subj is None and not comp and not whs:
            return _finish(openers, time_txt, [], question, items)   # only "Hello", "Please" ...
        if subj is None and comp:
            subj, comp = comp[0], comp[1:]
            if subj["pos"] in ("adj", "num", "other") and not whs:
                # a bare adjective/number/word: nothing to attach a copula to
                parts = [subj["text"]] + [c["text"] for c in comp]
                body = wh_txt + (["not"] if neg else []) + parts
                return _finish(openers, time_txt, body, question, items)
            person = _person(subj)
        if subj is not None and not whs and any(c["pos"] == "other" for c in comp):
            # a word of unknown role ("TEACHER HELP 12"): a copula would guess wrong, keep the signs literal
            body = (["not"] if neg else []) + [subj["text"]] + [c["text"] for c in comp]
            return _finish(openers, time_txt, body, question, items)
        if subj is not None and not comp and not whs:
            # a lone noun, name or pronoun: nothing to say about it
            return _finish(openers, time_txt, [subj["text"]], question, items)
        be = _be(person, tense)
        auxw = ["will"] if tense == "future" else [be]
        main_be = ["be"] if tense == "future" else []
        notw = ["not"] if neg else []
        sub_txt = _np(subj) if subj else ""
        if subj is not None and whs and comp and comp[0]["pos"] == "noun" and subj["pos"] in ("pron",):
            # "YOU NAME WHAT" -> "What is your name?"
            noun = comp[0]
            be = _be("3", tense)
            auxw = ["will"] if tense == "future" else [be]
            body = wh_txt + auxw + notw + main_be + [PRON_POSS.get(subj["text"].lower(), subj["text"]), noun["text"]] \
                + [c["text"] for c in comp[1:]]
            return _finish(openers, time_txt, body, question, items)
        place = comp[0] if len(comp) == 1 and _is_place(comp[0]) and subj["pos"] == "pron" else None
        if place is not None and not whs:
            # "WE HOSPITAL": ISL leaves the motion verb out -> "We go to the hospital."
            go = "go"
            if tense == "past" and not (neg or question):
                verbw = ["went"]
            elif tense == "future":
                verbw = ["will"] + (["not"] if neg else []) + [go]
            elif neg or question:
                verbw = [("did" if tense == "past" else "does" if person == "3" else "do")] + (["not"] if neg else []) + [go]
            else:
                verbw = [_third(go) if person == "3" else go]
            dest = ["to", _place(place["text"])]
            sx = [sub_txt]
            body = ([verbw[0]] + sx + verbw[1:] + dest) if question else (sx + verbw + dest)
            return _finish(openers, time_txt, body, question, items)
        ctext = _complement(comp, article=not whs and subj is not None)
        sx = [sub_txt] if sub_txt else []
        if question:
            body = wh_txt + auxw + sx + notw + main_be + ctext
        else:
            body = sx + auxw + notw + main_be + ctext
    return _finish(openers, time_txt, body, question, items)


def _possessives(seq: list[dict]) -> list[dict]:
    """ISL has no possessive sign in "I MOTHER DOCTOR": a pronoun right before a noun, followed by more of the
    clause, is a possessive ("My mother is a doctor."). "YOU TEACHER" (nothing after the noun) stays a subject."""
    if len(seq) >= 3 and seq[0]["pos"] == "pron" and seq[1]["pos"] == "noun" and seq[0]["text"].lower() in PRON_POSS \
            and seq[1]["text"].lower() not in ROLES:
        np_ = dict(seq[1])
        np_["text"] = f"{PRON_POSS[seq[0]['text'].lower()]} {seq[1]['text']}"
        np_["det"] = True
        return [np_] + seq[2:]
    return seq


def _np(it: dict) -> str:
    """A subject noun phrase: common nouns get "the" ("The bus is slow."); names, kin terms, pronouns don't."""
    t = it["text"]
    if it["pos"] == "noun" and not it.get("proper") and not it.get("det") and t.lower() not in KIN:
        return f"the {t}"
    return t


def _is_place(it: dict) -> bool:
    return it["pos"] == "noun" and it["text"].lower() in PLACES


def _place(t: str) -> str:
    return t if t.lower() in BARE_PLACES else f"the {t}"


def _complement(comp: list[dict], article: bool) -> list[str]:
    """What follows the copula. Adjectives join a noun in either order ("GOOD TEACHER" / "TEACHER GOOD" ->
    "a good teacher"); several adjectives are listed with "and" ("red and big")."""
    nouns = [c for c in comp if c["pos"] == "noun"]
    adjs = [c for c in comp if c["pos"] == "adj"]
    rest = [c for c in comp if c["pos"] not in ("noun", "adj")]
    if len(nouns) == 1 and not rest:
        n = nouns[0]
        phrase = " ".join([a["text"] for a in adjs] + [n["text"]])
        if article and not n.get("proper") and not n.get("det"):
            phrase = _article(phrase)
        return [phrase]
    if adjs and not nouns and not rest and len(adjs) >= 2:
        words = [a["text"] for a in adjs]
        return [", ".join(words[:-1]) + " and " + words[-1]]
    out = []
    for c in comp:
        if c["pos"] == "noun" and article and not c.get("proper") and not c.get("det") and c is comp[-1]:
            out.append(_article(c["text"]))
        else:
            out.append(c["text"])
    return out


def _objects(seq: list[dict], verb: str | None = None) -> list[str]:
    """Words after the verb: ISL noun-ADJ -> adj noun, pron+noun -> possessive, motion verb + place -> 'to'."""
    out: list[str] = []
    i = 0
    while i < len(seq):
        it = seq[i]
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        if it["pos"] == "noun" and nxt and nxt["pos"] == "adj":
            out += [nxt["text"], it["text"]]; i += 2; continue
        if it["pos"] == "pron" and nxt and nxt["pos"] == "noun":
            noun = nxt["text"]
            nn = seq[i + 2] if i + 2 < len(seq) else None
            if nn and nn["pos"] == "adj":
                out += [PRON_POSS.get(it["text"].lower(), it["text"]), nn["text"], noun]; i += 3; continue
            out += [PRON_POSS.get(it["text"].lower(), it["text"]), noun]; i += 2; continue
        if it["pos"] == "noun" and verb in MOTION and it["text"].lower() not in NO_TO and not (out and out[-1].lower() in PREPS):
            out.append("to")
            out.append(_place(it["text"]) if _is_place(it) else it["text"]); i += 1; continue
        out.append(it["text"]); i += 1
    return out


PREPS = {"to", "in", "on", "at", "with", "from", "for", "of", "by", "about", "into", "under", "near"}


def _finish(openers, time_txt, body, question, items) -> dict:
    words = [w for w in openers + body if w]
    if words and not body:
        words[-1] = words[-1].rstrip(",")
    if any("affirm" in it["flags"] for it in items) and not question and "not" not in words:
        words = ["yes,"] + words
    text = " ".join(words)
    if time_txt and not question:
        t = " ".join(time_txt)
        text = f"{t[0].upper() + t[1:]}, {text}" if text else t
    elif time_txt:
        text = f"{text} {' '.join(time_txt)}"
    text = text.strip()
    if not text:
        text = " ".join(it["text"] for it in items)
    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        text += "?" if question else "."
    return {
        "kind": "clause", "text": text, "ids": [i for it in items for i in it["ids"]],
        "gloss": [it["label"].upper() for it in items],
        "flags": sorted({k for it in items for k in it["flags"]}),
    }


# ---- public API ------------------------------------------------------------
def assemble(tokens: list, vocab: dict[str, dict]) -> dict:
    """tokens: sign ids, or {"id", "flags"} dicts. Returns {"text","parts","method"}."""
    items = _merge_runs(_merge_greetings(_normalise(tokens, vocab)))
    parts: list[dict] = []
    run: list[dict] = []

    def flush():
        nonlocal run
        if not run:
            return
        keep = {it["text"] for it in run if it.get("proper")}
        segs, conjs, cur = [], [], []
        for it in run:
            if it["pos"] == "conj":
                if cur:
                    segs.append(_clause(cur)); cur = []
                conjs.append(it)
            else:
                cur.append(it)
        if conjs and conjs[0]["text"].lower() in LEADING_CONJ and len(conjs) == 1 and len(segs) == 0:
            # "IF YOU STUDY YOU PASS": no marker between the clauses, so split where a new subject
            # follows the first predicate
            cut = None
            seen = False
            for k, it in enumerate(cur):
                if it["pos"] in ("verb", "adj"):
                    seen = True
                elif seen and it["pos"] in ("pron", "noun"):
                    cut = k; break
            if cut:
                segs.append(_clause(cur[:cut])); cur = cur[cut:]
                conjs.append({"text": ""})   # placeholder: second clause has no conjunction
        if cur:
            segs.append(_clause(cur))
        run = []
        if conjs and len(segs) >= 2 or (conjs and segs and conjs[0]["text"].lower() in LEADING_CONJ and len(segs) >= 2):
            parts.append(_join_clauses(segs, conjs, keep))
        else:
            parts.extend(segs)

    for it in items:
        if it["kind"] == "phrase":
            if [r["text"].lower() for r in run] in (["hello"], ["hi"]):
                # "HELLO HOW-ARE-YOU" -> "Hello, how are you?" (one utterance, not two)
                greet = run[0]
                run = []
                parts.append({"kind": "phrase", "text": f"{greet['text'].capitalize()}, {it['text'][0].lower()}{it['text'][1:]}",
                              "ids": greet["ids"] + list(it["ids"]), "gloss": [greet["label"].upper(), it["label"].upper()],
                              "flags": sorted(set(it["flags"]) | set(greet["flags"]))})
                continue
            flush()
            parts.append({"kind": "phrase", "text": it["text"], "ids": list(it["ids"]),
                          "gloss": [it["label"].upper()], "flags": sorted(it["flags"])})
        else:
            run.append(it)
    flush()
    return {"text": " ".join(p["text"] for p in parts), "parts": parts, "method": "rules"}


def _lower_first(text: str, keep: set[str]) -> str:
    first = text.split(" ", 1)[0].rstrip(",.?!")
    if first == "I" or first in keep or not text:
        return text
    return text[0].lower() + text[1:]


def _join_clauses(segs: list[dict], conjs: list[dict], keep: set[str]) -> dict:
    """Join clauses around conjunction signs: A and B / A, but B / If A, B."""
    strip = lambda t: t.rstrip(".?! ")
    if len(segs) == 1:
        return segs[0]
    text = strip(segs[0]["text"])
    lead = conjs[0]["text"].lower() in LEADING_CONJ
    if lead:
        text = f"{conjs[0]['text'].capitalize()} {_lower_first(text, keep)}"
    for i, seg in enumerate(segs[1:], start=0):
        c = None if lead else conjs[i]
        t = strip(seg["text"]) if i < len(segs) - 2 else seg["text"]
        if c is None:   # the main clause of a leading conjunction
            text += ", " + _lower_first(t, keep)
        else:
            sep = ", " if c["text"].lower() in ("but", "so", "although") else " "
            text += f"{sep}{c['text'].lower()} {_lower_first(t, keep)}"
    if text[-1] not in ".?!":
        text += "."
    return {"kind": "clause", "text": text, "ids": [i for g in segs for i in g["ids"]],
            "gloss": [x for g in segs for x in g["gloss"]], "flags": sorted({f for g in segs for f in g["flags"]})}
