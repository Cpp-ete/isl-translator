"""On-disk dataset: vocabulary of signs and the recorded landmark samples."""
from __future__ import annotations

import io
import json
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path

from . import config

DEFAULT_VOCAB = (
    [{"id": str(d), "label": str(d), "kind": "digit", "text": str(d)} for d in range(10)]
    + [
        {"id": "may_i_go_out", "label": "May I go out", "kind": "phrase", "text": "May I go out?"},
        {"id": "i_have_a_doubt", "label": "I have a doubt", "kind": "phrase", "text": "I have a doubt."},
        {"id": "please_repeat", "label": "Please repeat", "kind": "phrase", "text": "Please repeat that."},
        {"id": "thank_you", "label": "Thank you", "kind": "phrase", "text": "Thank you."},
        {"id": "yes", "label": "Yes", "kind": "phrase", "text": "Yes."},
        {"id": "no", "label": "No", "kind": "phrase", "text": "No."},
        {"id": "good_morning", "label": "Good morning", "kind": "phrase", "text": "Good morning."},
        {"id": "help_me", "label": "Please help me", "kind": "phrase", "text": "Please help me."},
        {"id": "i_understand", "label": "I understand", "kind": "phrase", "text": "I understand."},
        {"id": "i_dont_understand", "label": "I do not understand", "kind": "phrase", "text": "I do not understand."},
        {"id": "may_i_come_in", "label": "May I come in", "kind": "phrase", "text": "May I come in?"},
        {"id": "wait", "label": "Please wait", "kind": "phrase", "text": "Please wait."},
    ]
)

KINDS = ("digit", "word", "phrase", "letter")
POS = ("pron", "noun", "verb", "adj", "time", "wh", "neg", "modal", "conj", "prep", "other")

# (label, spoken text, part of speech). Wh-words mark questions.
_WORDS = [
    ("I", "I", "pron"), ("You", "you", "pron"), ("We", "we", "pron"), ("He", "he", "pron"), ("She", "she", "pron"),
    ("Teacher", "teacher", "noun"), ("Student", "student", "noun"), ("Friend", "friend", "noun"), ("Name", "name", "noun"),
    ("Book", "book", "noun"), ("Pen", "pen", "noun"), ("Water", "water", "noun"), ("Food", "food", "noun"),
    ("Home", "home", "noun"), ("School", "school", "noun"), ("Class", "class", "noun"), ("Doubt", "doubt", "noun"),
    ("Write", "write", "verb"), ("Read", "read", "verb"), ("Learn", "learn", "verb"), ("Understand", "understand", "verb"),
    ("Know", "know", "verb"), ("Help", "help", "verb"), ("Want", "want", "verb"), ("Need", "need", "verb"),
    ("Go", "go", "verb"), ("Come", "come", "verb"), ("Sit", "sit", "verb"), ("Stand", "stand", "verb"),
    ("Eat", "eat", "verb"), ("Drink", "drink", "verb"), ("Have", "have", "verb"), ("Like", "like", "verb"),
    ("Good", "good", "adj"), ("Bad", "bad", "adj"), ("Happy", "happy", "adj"), ("Sad", "sad", "adj"),
    ("Big", "big", "adj"), ("Small", "small", "adj"),
    ("Today", "today", "time"), ("Tomorrow", "tomorrow", "time"), ("Yesterday", "yesterday", "time"), ("Now", "now", "time"),
    ("What", "what", "wh"), ("Why", "why", "wh"), ("Where", "where", "wh"), ("When", "when", "wh"),
    ("Who", "who", "wh"), ("How", "how", "wh"),
    ("Not", "not", "neg"),
    ("Please", "please", "other"), ("Sorry", "sorry", "other"), ("Thanks", "thanks", "other"), ("Again", "again", "other"),
]


_GRAMMAR = [
    ("Can", "can", "modal"), ("Must", "must", "modal"), ("Should", "should", "modal"), ("Will", "will", "modal"),
    ("And", "and", "conj"), ("But", "but", "conj"), ("Because", "because", "conj"), ("If", "if", "conj"),
    ("Or", "or", "conj"), ("So", "so", "conj"),
    ("To", "to", "prep"), ("In", "in", "prep"), ("On", "on", "prep"), ("At", "at", "prep"),
    ("With", "with", "prep"), ("From", "from", "prep"), ("For", "for", "prep"),
]
_PEOPLE_PLACES = [
    ("Mother", "mother", "noun"), ("Father", "father", "noun"), ("Brother", "brother", "noun"), ("Sister", "sister", "noun"),
    ("Family", "family", "noun"), ("Principal", "principal", "noun"), ("Doctor", "doctor", "noun"), ("Boy", "boy", "noun"),
    ("Girl", "girl", "noun"), ("College", "college", "noun"), ("Library", "library", "noun"), ("Hospital", "hospital", "noun"),
    ("Market", "market", "noun"), ("Office", "office", "noun"), ("Hostel", "hostel", "noun"), ("Canteen", "canteen", "noun"),
    ("Exam", "exam", "noun"), ("Homework", "homework", "noun"), ("Question", "question", "noun"), ("Answer", "answer", "noun"),
    ("Money", "money", "noun"), ("Phone", "phone", "noun"), ("Bus", "bus", "noun"), ("City", "city", "noun"),
    ("Here", "here", "other"), ("There", "there", "other"),
]
_ACTIONS = [
    ("Give", "give", "verb"), ("Take", "take", "verb"), ("See", "see", "verb"), ("Say", "say", "verb"), ("Ask", "ask", "verb"),
    ("Answer (verb)", "answer", "verb"), ("Walk", "walk", "verb"), ("Run", "run", "verb"), ("Play", "play", "verb"),
    ("Work", "work", "verb"), ("Study", "study", "verb"), ("Buy", "buy", "verb"), ("Wait", "wait", "verb"), ("Open", "open", "verb"),
    ("Close", "close", "verb"), ("Meet", "meet", "verb"), ("Call", "call", "verb"), ("Think", "think", "verb"),
    ("Remember", "remember", "verb"), ("Forget", "forget", "verb"), ("Finish", "finish", "verb"), ("Start", "start", "verb"),
    ("Stop", "stop", "verb"), ("Try", "try", "verb"), ("Sleep", "sleep", "verb"), ("Speak", "speak", "verb"),
    ("Tired", "tired", "adj"), ("Hungry", "hungry", "adj"), ("Busy", "busy", "adj"), ("Easy", "easy", "adj"),
    ("Difficult", "difficult", "adj"), ("Late", "late", "adj"), ("Ready", "ready", "adj"), ("Sick", "sick", "adj"),
]
_TIME = [
    (d, d, "time") for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
] + [
    ("Morning", "morning", "time"), ("Afternoon", "afternoon", "time"), ("Evening", "evening", "time"),
    ("Night", "night", "time"), ("Week", "week", "time"), ("Month", "month", "time"), ("Later", "later", "time"),
]


_FOOD_BODY = [(w.capitalize(), w, "noun") for w in (
    "rice roti bread milk tea coffee juice egg fruit vegetable apple banana mango sugar salt breakfast lunch dinner "
    "head face eye ear nose mouth tooth hand finger leg foot heart stomach hair body").split()]
_COLOURS_NUMBERS = [(w.capitalize(), w, "adj") for w in "red blue green yellow black white orange pink brown grey".split()] + [
    (w.capitalize(), w, "other") for w in "ten twenty thirty forty fifty hundred thousand first second last half zero".split()]
_MORE_VERBS = [(w.capitalize(), w, "verb") for w in (
    "bring send receive show teach explain choose pick put keep lose find look listen hear feel love hate hope "
    "believe agree refuse allow stay leave arrive return begin end win fail pass practice join invite pay sell "
    "cook wash clean wear carry push pull throw catch climb swim sing dance draw paint cut break fix build").split()]
_MORE_NOUNS_ADJ = [(w.capitalize(), w, "noun") for w in (
    "paper notebook bag table chair door window board computer laptop internet email message class subject "
    "course lecture marks result fee form certificate project group team job work holiday festival birthday "
    "problem idea reason help rule law government village road station train ticket doctor nurse police shop "
    "temple hospital room kitchen garden weather rain sun cold hot").split()] + [(w.capitalize(), w, "adj") for w in (
    "new old young beautiful ugly clean dirty rich poor strong weak fast slow tall short heavy light dark "
    "important free expensive cheap safe dangerous angry afraid lonely proud same different right wrong true").split()]
_PHRASES = [
    ("How are you", "How are you?", True), ("I am fine", "I am fine.", False), ("Nice to meet you", "Nice to meet you.", False),
    ("What is your name", "What is your name?", True), ("My name is", "My name is", False), ("Good afternoon", "Good afternoon.", False),
    ("Good night", "Good night.", False), ("Excuse me", "Excuse me.", False), ("I am sorry", "I am sorry.", False),
    ("Where is the toilet", "Where is the toilet?", True), ("I am hungry", "I am hungry.", False),
    ("I need water", "I need water.", False), ("Call the doctor", "Please call a doctor.", False),
    ("I am lost", "I am lost.", False), ("I do not know", "I do not know.", False), ("Slowly please", "Please sign slowly.", False),
    ("Write it down", "Please write it down.", False), ("Open the door", "Please open the door.", False),
    ("What time is it", "What time is it?", True), ("See you tomorrow", "See you tomorrow.", False),
    ("Can you help me", "Can you help me?", True), ("I agree", "I agree.", False), ("I disagree", "I disagree.", False),
    ("Welcome", "Welcome.", False), ("Congratulations", "Congratulations.", False),
]


def _phrases(entries) -> list[dict]:
    return [
        {"id": f"p_{slugify(label)}", "label": label, "kind": "phrase", "text": text, **({"question": True} if q else {})}
        for label, text, q in entries
    ]


def _pack(entries) -> list[dict]:
    return [
        {"id": f"w_{slugify(label)}", "label": label, "kind": "word", "text": text, "pos": pos,
         **({"question": True} if pos == "wh" else {})}
        for label, text, pos in entries
    ]


_PROPER = {w.lower() for w in """Agra Ahemedabad Allah Amritsar Andhra Pradesh Angel Antarctica April August Assam Asia Africa Australia Banaras Bangalore Bangladesh
Bengali Bhopal Bible Bihar Buddha Chandigarh Chennai China Cochin Coimbatore Christian Christmas Darwin Dasara December Delhi Dhobi Diwali Dubai Easter
England Europe February France Friday Ganapathi Germany Goa Gujarati Gujarat Guwahati Hanuman Haryana Himachal Hindi Hindu Holi Hyderabad Idd India Israel
Jain January Jammu Kashmir Jesus Jew July June Jupiter Kannada Kanpur Karnataka Kerala Kolkata Krishna Lucknow Madhya Maharashtra Mahavir Malayalam Marathi
March Mars Mary May Mercury Monday Mumbai Muslim Mysore Nepal Neptune North America November Ooty Oriya October Pakistan Parsi Patna Pluto Pongal Punjab Pune
Quran Rajasthan Ram Ramzan Russia Saturday Saturn September Shiva Sikh Simla Singapore South Sri Lanka Sunday Surat Tamil Nadu Telugu Thursday Tuesday Uranus
Urdu Uttar Pradesh Varanasi Vadodara Venus Wednesday West Bengal Indies Zone""".split()}
_DICT_FILE = Path(__file__).with_name("dictionary_words.txt")


def dictionary_packs(chunk: int = 400) -> dict[str, list[dict]]:
    """Words from the Indian Sign Language portal's dictionary, as empty (no video) vocabulary entries.
    They are only labels: the model learns a sign when you add recordings or import videos for it."""
    try:
        words = [w.strip() for w in _DICT_FILE.read_text(encoding="utf-8").splitlines() if w.strip()]
    except OSError:
        return {}
    items = []
    for w in words:
        base = re.sub(r"\s*\(.*?\)", "", w).strip() or w
        proper = all(x.lower() in _PROPER for x in re.split(r"\s+", base))
        items.append({"id": f"w_{slugify(w)}", "label": w, "kind": "word", "text": w if proper else w.lower()})
    out: dict[str, list[dict]] = {}
    for i in range(0, len(items), chunk):
        part = items[i:i + chunk]
        out[f"dictionary_{part[0]['label'][0].lower()}_{part[-1]['label'][0].lower()}_{i // chunk + 1}"] = part
    return out


def starter_packs() -> dict[str, list[dict]]:
    letters = [
        {"id": f"letter_{c.lower()}", "label": c, "kind": "letter", "text": c} for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    ]
    words = [
        {"id": f"w_{slugify(label)}", "label": label, "kind": "word", "text": text, "pos": pos, **({"question": True} if pos == "wh" else {})}
        for label, text, pos in _WORDS
    ]
    packs = {
        "alphabet": letters, "classroom_words": words, "grammar_words": _pack(_GRAMMAR),
        "people_places": _pack(_PEOPLE_PLACES), "actions_feelings": _pack(_ACTIONS), "days_time": _pack(_TIME),
        "food_body": _pack(_FOOD_BODY), "colours_numbers": _pack(_COLOURS_NUMBERS), "more_verbs": _pack(_MORE_VERBS),
        "everyday_words": _pack(_MORE_NOUNS_ADJ), "common_phrases": _phrases(_PHRASES),
        **dictionary_packs(),
    }
    seen: set[str] = set()                      # a word that is in two packs belongs to the first
    for name, items in packs.items():
        packs[name] = [x for x in items if not (x["id"] in seen or seen.add(x["id"]))]
    return packs


UNKNOWN_LICENCE = "unknown - check before commercial use"


def datasets() -> dict[str, dict]:
    """Known sample sources and their licences (backend/datasets.json)."""
    try:
        return json.loads(Path(__file__).with_name("datasets.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def source_info(source: str | None) -> dict:
    """Registry entry for a sample's source tag ("dataset:include", "recording:own", ...)."""
    if not source:
        return {"title": "untagged", "licence": UNKNOWN_LICENCE}
    reg = datasets()
    key = source.split(":", 1)[1] if source.startswith("dataset:") else source
    return reg.get(key) or {"title": key, "licence": UNKNOWN_LICENCE}


def _label_key(v: dict) -> tuple[str, bool]:
    """Signs are the same when the label matches; a letter "I" and the word "I" stay different signs."""
    return v["label"].strip().lower(), v.get("kind") == "letter"


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:48] or "sign"


class Store:
    def __init__(self, data_dir: Path | None = None):
        self.dir = Path(data_dir or config.DATA_DIR)
        self.samples_dir = self.dir / "samples"
        self.models_dir = self.dir / "models"
        for d in (self.samples_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.vocab_path = self.dir / "vocab.json"
        self.history_path = self.dir / "history.json"
        self._lock = threading.RLock()
        if not self.vocab_path.exists():
            self._write_vocab(DEFAULT_VOCAB)

    # ---- vocabulary -------------------------------------------------------
    def _write_vocab(self, vocab: list[dict]) -> None:
        tmp = self.vocab_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.vocab_path)

    def vocab(self) -> list[dict]:
        with self._lock:
            return json.loads(self.vocab_path.read_text(encoding="utf-8"))

    def vocab_map(self) -> dict[str, dict]:
        return {v["id"]: v for v in self.vocab()}

    def add_sign(self, label: str, kind: str = "phrase", text: str | None = None,
                 question: bool = False, pos: str | None = None) -> dict:
        label = label.strip()
        if not label:
            raise ValueError("label is required")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        with self._lock:
            vocab = self.vocab()
            base = slugify(label)
            sid, n = base, 2
            ids = {v["id"] for v in vocab}
            while sid in ids:
                sid, n = f"{base}_{n}", n + 1
            if pos is not None and pos not in POS:
                raise ValueError(f"pos must be one of {POS}")
            entry = {"id": sid, "label": label, "kind": kind, "text": (text or label).strip()}
            if question:
                entry["question"] = True
            if pos:
                entry["pos"] = pos
            vocab.append(entry)
            self._write_vocab(vocab)
            return entry

    def update_sign(self, sid: str, label: str | None, kind: str | None, text: str | None,
                    question: bool | None = None, pos: str | None = None) -> dict:
        with self._lock:
            vocab = self.vocab()
            for v in vocab:
                if v["id"] == sid:
                    if label is not None and label.strip():
                        v["label"] = label.strip()
                    if kind is not None:
                        if kind not in KINDS:
                            raise ValueError(f"kind must be one of {KINDS}")
                        v["kind"] = kind
                    if text is not None and text.strip():
                        v["text"] = text.strip()
                    if question is not None:
                        if question:
                            v["question"] = True
                        else:
                            v.pop("question", None)
                    if pos is not None:
                        if pos and pos not in POS:
                            raise ValueError(f"pos must be one of {POS}")
                        if pos:
                            v["pos"] = pos
                        else:
                            v.pop("pos", None)
                    self._write_vocab(vocab)
                    return v
        raise KeyError(sid)

    def pack_info(self) -> list[dict]:
        have = {v["id"] for v in self.vocab()}
        return [
            {"name": n, "total": len(items), "added": sum(1 for i in items if i["id"] in have)}
            for n, items in starter_packs().items()
        ]

    def add_pack(self, name: str) -> int:
        packs = starter_packs()
        if name not in packs:
            raise KeyError(name)
        with self._lock:
            vocab = self.vocab()
            have = {v["id"] for v in vocab}
            labels = {_label_key(v) for v in vocab}            # e.g. an imported "Sunday" already exists
            new = [dict(i) for i in packs[name] if i["id"] not in have and _label_key(i) not in labels]
            self._write_vocab(vocab + new)
            return len(new)

    def find_or_adopt(self, label: str, letter: bool) -> dict | None:
        """The vocabulary entry for ``label`` (a letter or a non-letter sign), adding it from a starter
        pack when one has it, so a later "add pack" does not create a second sign with the same name."""
        key = (label.strip().lower(), letter)
        with self._lock:
            vocab = self.vocab()
            for v in vocab:
                if _label_key(v) == key:
                    return v
            for items in starter_packs().values():
                for i in items:
                    if _label_key(i) == key and i["id"] not in {v["id"] for v in vocab}:
                        self._write_vocab(vocab + [dict(i)])
                        return dict(i)
        return None

    def delete_sign(self, sid: str, delete_samples: bool = True) -> None:
        with self._lock:
            vocab = [v for v in self.vocab() if v["id"] != sid]
            self._write_vocab(vocab)
            if delete_samples:
                self.delete_label_samples(sid)

    # ---- conversation history --------------------------------------------
    def history(self, limit: int = 200) -> list[dict]:
        with self._lock:
            if not self.history_path.exists():
                return []
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
            except ValueError:
                return []
        return data[-limit:][::-1]          # newest first

    def add_history(self, text: str, gloss: list[str] | None = None, method: str = "rules") -> dict:
        text = text.strip()
        if not text:
            raise ValueError("text is required")
        entry = {"id": uuid.uuid4().hex[:10], "text": text[:1000], "gloss": (gloss or [])[:60],
                 "method": method, "ts": int(time.time() * 1000)}
        with self._lock:
            data = self.history(10_000)[::-1]
            data.append(entry)
            data = data[-2000:]
            tmp = self.history_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.history_path)
        return entry

    def clear_history(self) -> None:
        with self._lock:
            if self.history_path.exists():
                self.history_path.unlink()

    # ---- samples ----------------------------------------------------------
    def _label_dir(self, label: str) -> Path:
        if not re.fullmatch(r"[a-z0-9_]{1,60}", label):
            raise ValueError("invalid label id")
        return self.samples_dir / label

    # ---- sample provenance ----------------------------------------------------------------
    # samples/_meta.json maps "label/sample_id" -> {"source": ..., "signer": ..., "file": ...}
    #   source: "dataset:<key>" (an imported dataset, see backend/datasets.json), "recording:own"
    #           (recorded in Teach & Train), "recording:session" (a consented recording session) or
    #           "correction" (a "Fix & learn" correction); signer: a pseudonymous id or name; file: the
    #           dataset file a sample came from (lets a re-import skip what is already there).
    def _meta(self) -> dict[str, dict]:
        p = self.samples_dir / "_meta.json"
        if not p.exists():
            return self._migrate_meta()
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return {}

    def _write_meta(self, data: dict[str, dict]) -> None:
        p = self.samples_dir / "_meta.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def _migrate_meta(self) -> dict[str, dict]:
        """Build _meta.json from the older _signers.json / _sources.json files (kept, no longer written)."""
        data: dict[str, dict] = {}
        for name, field in (("_signers.json", "signer"), ("_sources.json", "file")):
            try:
                old = json.loads((self.samples_dir / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for k, v in old.items():
                data.setdefault(k, {})[field] = v
        if data:
            with self._lock:
                self._write_meta(data)
        return data

    def sample_meta(self) -> dict[str, dict]:
        """Provenance of every existing sample ("label/sample_id" -> record; {} when untagged)."""
        meta = self._meta()
        return {f"{label}/{sid}": meta.get(f"{label}/{sid}", {}) for label, sid in self.iter_sample_ids()}

    def set_source(self, keys: list[str], source: str) -> int:
        """Tag samples (e.g. imported before sources were recorded) with their source."""
        with self._lock:
            meta = self._meta()
            for k in keys:
                meta.setdefault(k, {})["source"] = source
            self._write_meta(meta)
        return len(keys)

    def signer_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for m in self.sample_meta().values():
            if m.get("signer"):
                out[m["signer"]] = out.get(m["signer"], 0) + 1
        return out

    def iter_samples_meta(self):
        meta = self._meta()
        for label, sid, frames in self.iter_samples():
            yield label, sid, frames, meta.get(f"{label}/{sid}", {}).get("signer")

    def imported_files(self, label: str) -> dict[str, str]:
        """Dataset file key -> "label/sample_id" for the existing imported samples of ``label``
        (a deleted sample can be imported again)."""
        d = self._label_dir(label)
        return {m["file"]: k for k, m in self._meta().items()
                if m.get("file") and k.startswith(f"{label}/") and (d / f"{k.split('/', 1)[1]}.json").exists()}

    def imported_sources(self, label: str) -> set[str]:
        return set(self.imported_files(label))

    def add_sample(self, label: str, frames: list[dict], signer: str | None = None, source: str | None = None,
                   file: str | None = None) -> str:
        if label not in self.vocab_map():
            raise KeyError(f"unknown sign '{label}'")
        d = self._label_dir(label)
        sid = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        compact = [
            {k: [round(float(x), 4) for x in v] for k, v in f.items() if k in ("l", "r", "p") and v}
            for f in frames
        ]
        rec = {k: v for k, v in (("source", source or "recording:own"), ("signer", (signer or "").strip()[:40]),
                                 ("file", file)) if v}
        with self._lock:
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{sid}.json").write_text(json.dumps(compact), encoding="utf-8")
            meta = self._meta()
            meta[f"{label}/{sid}"] = rec
            self._write_meta(meta)
        return sid

    def delete_signer_samples(self, signer: str) -> int:
        """Delete every sample recorded by ``signer`` (withdrawal of consent)."""
        n = 0
        with self._lock:
            meta = self._meta()
            for k in [k for k, m in meta.items() if m.get("signer") == signer]:
                label, sid = k.split("/", 1)
                p = self._label_dir(label) / f"{sid}.json"
                if p.exists():
                    p.unlink()
                    n += 1
                del meta[k]
            self._write_meta(meta)
            lp = self.samples_dir / "_signers.json"                 # the pre-1.1 copy must not keep the name
            if lp.exists():
                try:
                    old = json.loads(lp.read_text(encoding="utf-8"))
                    lp.write_text(json.dumps({k: v for k, v in old.items() if v != signer}), encoding="utf-8")
                except ValueError:
                    pass
        return n

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in self.vocab():
            d = self.samples_dir / v["id"]
            out[v["id"]] = len(list(d.glob("*.json"))) if d.exists() else 0
        return out

    def list_sample_ids(self, label: str) -> list[str]:
        d = self._label_dir(label)
        return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

    def representative_sample(self, label: str) -> str | None:
        """Id of the recording with the median length (a typical, not extreme, performance)."""
        d = self._label_dir(label)
        files = sorted(d.glob("*.json"), key=lambda p: p.stat().st_size) if d.exists() else []
        return files[len(files) // 2].stem if files else None

    def load_sample(self, label: str, sid: str) -> list[dict]:
        if not re.fullmatch(r"[0-9]{1,20}_[0-9a-f]{1,32}", sid):
            raise ValueError("invalid sample id")
        return json.loads((self._label_dir(label) / f"{sid}.json").read_text(encoding="utf-8"))

    def iter_sample_ids(self):
        known = set(self.vocab_map())
        for d in sorted(self.samples_dir.iterdir()):
            if d.is_dir() and d.name in known:
                for p in sorted(d.glob("*.json")):
                    yield d.name, p.stem

    def iter_samples(self):
        for label, sid in self.iter_sample_ids():
            yield label, sid, json.loads((self.samples_dir / label / f"{sid}.json").read_text(encoding="utf-8"))

    def delete_sample(self, label: str, sid: str) -> bool:
        if not re.fullmatch(r"[0-9]{1,20}_[0-9a-f]{1,32}", sid):
            raise ValueError("invalid sample id")
        p = self._label_dir(label) / f"{sid}.json"
        with self._lock:
            if p.exists():
                p.unlink()
                return True
        return False

    def delete_label_samples(self, label: str) -> int:  # noqa: D401
        d = self._label_dir(label)
        n = 0
        with self._lock:
            if d.exists():
                for p in d.glob("*.json"):
                    p.unlink()
                    n += 1
        return n

    # ---- export / import --------------------------------------------------
    def export_zip(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("vocab.json", self.vocab_path.read_text(encoding="utf-8"))
            z.writestr("meta.json", json.dumps(self.sample_meta(), ensure_ascii=False))
            for label, sid, _ in self.iter_samples():
                z.write(self.samples_dir / label / f"{sid}.json", f"samples/{label}/{sid}.json")
        return buf.getvalue()

    def import_zip(self, data: bytes) -> dict:
        added, signs = 0, 0
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            if "vocab.json" not in names:
                raise ValueError("not a dataset export (vocab.json missing)")
            incoming = json.loads(z.read("vocab.json"))
            with self._lock:
                vocab = self.vocab()
                have = {v["id"] for v in vocab}
                for v in incoming:
                    if v.get("id") not in have and re.fullmatch(r"[a-z0-9_]{1,60}", str(v.get("id", ""))):
                        vocab.append({k: v[k] for k in ("id", "label", "kind", "text", "question", "pos") if k in v})
                        signs += 1
                self._write_vocab(vocab)
                known = {v["id"] for v in vocab}
                incoming_meta = json.loads(z.read("meta.json")) if "meta.json" in names else {}
                if "signers.json" in names:                           # exports from older versions
                    for k, who in json.loads(z.read("signers.json")).items():
                        incoming_meta.setdefault(k, {})["signer"] = who
                meta = self._meta()
                for n in names:
                    m = re.fullmatch(r"samples/([a-z0-9_]{1,60})/([0-9]{1,20}_[0-9a-f]{1,32})\.json", n)
                    if m and m.group(1) in known:
                        d = self._label_dir(m.group(1))
                        d.mkdir(parents=True, exist_ok=True)
                        target = d / f"{m.group(2)}.json"
                        if not target.exists():
                            target.write_bytes(z.read(n))
                            rec = incoming_meta.get(f"{m.group(1)}/{m.group(2)}") or {}
                            meta[f"{m.group(1)}/{m.group(2)}"] = {k: str(v)[:200] for k, v in rec.items()
                                                                 if k in ("source", "signer", "file") and v}
                            added += 1
                self._write_meta(meta)
        return {"samples_added": added, "signs_added": signs}
