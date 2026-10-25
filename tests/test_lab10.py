"""SE Lab 10 - designed test cases (black-box and white-box) for the ISL translator.

Every test is one documented test case (TC-xx) and names the design technique it uses:
  EP   equivalence partitioning          BVA  boundary value analysis
  DT   decision table                    ST   state transition
  PBT  property-based testing (Hypothesis generates hundreds of inputs per property)
  SEC  security / robustness             PERF performance
The same IDs are used in the Lab 10 report (reports/testing/LAB10_TEST_REPORT.md).
"""
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("ISL_DATA_DIR", str(Path(__file__).parent / "_tmp_data"))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.model import confidence_state  # noqa: E402
from backend.translator import assemble  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402

WORDS, LETTERS = ["alpha", "bravo", "charlie"], ["Q", "X", "Z"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """A server with a model trained on 3 synthetic word signs and 3 synthetic letter signs."""
    c = TestClient(create_app(tmp_path_factory.mktemp("lab10")))
    for v in c.get("/api/vocab").json():
        c.delete("/api/vocab/" + v["id"])
    specs = make_sign_specs(6)
    rng = np.random.default_rng(10)
    c.kind_of, c.ids = {}, []
    for spec, (label, kind) in zip(specs, [(w, "word") for w in WORDS] + [(x, "letter") for x in LETTERS]):
        sid = c.post("/api/vocab", json={"label": label, "kind": kind}).json()["id"]
        c.kind_of[sid] = kind
        c.ids.append(sid)
        for _ in range(8):
            assert c.post("/api/samples", json={"label": sid, "frames": make_sample(spec, rng)}).status_code == 200
    assert c.post("/api/train", json={"augment": 2}).status_code == 200
    t0 = time.time()
    while c.get("/api/train/status").json()["running"]:
        time.sleep(0.3)
        assert time.time() - t0 < 300
    c.specs, c.rng = specs, rng
    return c


def _frames(client, i=0):
    return make_sample(client.specs[i], client.rng)


# ---- /api/predict: top_k ----------------------------------------------------------------------------------
@pytest.mark.parametrize("tc,top_k,status", [
    ("TC-01 BVA below minimum", 0, 422),
    ("TC-02 BVA minimum", 1, 200),
    ("TC-03 EP typical", 3, 200),
    ("TC-04 BVA maximum", 10, 200),
    ("TC-05 BVA above maximum", 11, 422),
])
def test_predict_top_k_boundaries(client, tc, top_k, status):
    r = client.post("/api/predict", json={"frames": _frames(client), "top_k": top_k})
    assert r.status_code == status, tc
    if status == 200:
        assert 1 <= len(r.json()["predictions"]) <= top_k


# ---- /api/predict: recognition mode (the fix for "it only ever says letters and numbers") ---------------------
@pytest.mark.parametrize("tc,mode,allowed", [
    ("TC-06 EP words mode", "words", {"word"}),
    ("TC-07 EP spell mode", "spell", {"letter"}),
    ("TC-08 EP all mode", "all", {"word", "letter"}),
])
def test_predict_mode_partitions(client, tc, mode, allowed):
    for i in range(6):     # every synthetic sign, words and letters alike
        preds = client.post("/api/predict", json={"frames": _frames(client, i), "top_k": 6, "mode": mode}).json()["predictions"]
        assert preds, tc
        assert {p["kind"] for p in preds} <= allowed, (tc, preds)
        assert abs(sum(p["prob"] for p in preds) - 1.0) < 1e-3 or mode == "all", "kept probabilities renormalised"


def test_tc09_invalid_mode_rejected(client):
    """TC-09 EP invalid class: an unknown mode is a validation error, not a crash."""
    assert client.post("/api/predict", json={"frames": _frames(client), "mode": "sentences"}).status_code == 422


def test_tc10_words_mode_finds_the_word(client):
    """TC-10 EP valid: a word sign is recognised as that word in words mode."""
    hits = 0
    for i, sid in enumerate(client.ids[:3]):
        for _ in range(3):
            top = client.post("/api/predict", json={"frames": _frames(client, i), "mode": "words"}).json()["predictions"][0]
            hits += top["id"] == sid
    assert hits >= 7, f"{hits}/9 word signs recognised"


# ---- /api/predict: frame sequence length -----------------------------------------------------------------
@pytest.mark.parametrize("tc,n,status", [
    ("TC-11 BVA empty sequence", 0, 422),
    ("TC-12 BVA maximum length", config.MAX_FRAMES, 200),
    ("TC-13 BVA above maximum length", config.MAX_FRAMES + 1, 422),
])
def test_predict_sequence_length(client, tc, n, status):
    base = _frames(client)
    frames = (base * (n // len(base) + 1))[:n]
    assert client.post("/api/predict", json={"frames": frames}).status_code == status, tc


def test_tc14_no_hand_visible(client):
    """TC-14 EP invalid: frames without any hand -> 400 with a readable message."""
    r = client.post("/api/predict", json={"frames": [{"l": None, "r": None}] * 20})
    assert r.status_code == 400 and "hand" in r.json()["detail"]


def test_tc15_malformed_landmarks(client):
    """TC-15 EP invalid: a hand with the wrong number of coordinates, or a NaN/inf value."""
    assert client.post("/api/predict", json={"frames": [{"r": [0.1] * 62}]}).status_code == 422
    assert client.post("/api/predict", json={"frames": [{"r": [1e9] * 63}]}).status_code == 422


# ---- confidence states: decision table -------------------------------------------------------------------
TH = {"reject_prob": 0.3, "reject_novelty": 2.5, "confident_prob": 0.6, "confident_margin": 0.1, "confident_novelty": 1.5}


@pytest.mark.parametrize("tc,p1,p2,nov,expected", [
    # rule:                   prob<reject  novelty>reject  prob>=conf  margin>=m  novelty<=conf
    ("TC-16 DT R1", 0.20, 0.10, 0.5, "rejected"),    # Y           -               -           -          -
    ("TC-17 DT R2", 0.90, 0.05, 3.0, "rejected"),    # N           Y               -           -          -
    ("TC-18 DT R3", 0.90, 0.05, 1.0, "confident"),   # N           N               Y           Y          Y
    ("TC-19 DT R4", 0.65, 0.60, 1.0, "uncertain"),   # N           N               Y           N          Y
    ("TC-20 DT R5", 0.90, 0.05, 2.0, "uncertain"),   # N           N               Y           Y          N
    ("TC-21 DT R6", 0.45, 0.10, 1.0, "uncertain"),   # N           N               N           -          -
    ("TC-22 DT R7 BVA", 0.30, 0.10, 1.0, "uncertain"),   # exactly at the reject cut-off: not rejected
    ("TC-23 DT R8 BVA", 0.60, 0.50, 1.5, "confident"),   # exactly at every confident cut-off
])
def test_confidence_decision_table(tc, p1, p2, nov, expected):
    preds = [{"id": "a", "prob": p1, "novelty": nov}, {"id": "b", "prob": p2}]
    assert confidence_state(preds, TH) == expected, tc


def test_tc24_no_prediction_is_rejected():
    """TC-24 EP: an empty prediction list is 'not understood'."""
    assert confidence_state([], TH) == "rejected"


# ---- training: state transitions -------------------------------------------------------------------------
def test_tc25_training_state_machine(tmp_path):
    """TC-25 ST: no model --(train with too little data)--> error, still no model --(enough data)--> ready."""
    c = TestClient(create_app(tmp_path))
    assert c.post("/api/predict", json={"frames": [{"r": [0.1] * 63}]}).status_code == 409      # S0: no model
    for v in c.get("/api/vocab").json():
        c.delete("/api/vocab/" + v["id"])
    sid = c.post("/api/vocab", json={"label": "lonely", "kind": "word"}).json()["id"]
    spec = make_sign_specs(1)[0]
    rng = np.random.default_rng(0)
    for _ in range(3):
        c.post("/api/samples", json={"label": sid, "frames": make_sample(spec, rng)})
    c.post("/api/train", json={"augment": 1})
    while (s := c.get("/api/train/status").json())["running"]:
        time.sleep(0.2)
    assert s["error"] and "2 signs" in s["error"]                                                   # S1: error
    assert c.get("/api/model").json()["ready"] is False


# ---- translator: properties over generated sign sequences -------------------------------------------------
VOCAB = {
    "w_i": {"kind": "word", "text": "I", "pos": "pron"}, "w_you": {"kind": "word", "text": "you", "pos": "pron"},
    "w_she": {"kind": "word", "text": "she", "pos": "pron"}, "w_mother": {"kind": "word", "text": "mother", "pos": "noun"},
    "w_doctor": {"kind": "word", "text": "doctor", "pos": "noun"}, "w_bus": {"kind": "word", "text": "bus", "pos": "noun"},
    "w_school": {"kind": "word", "text": "school", "pos": "noun"}, "w_happy": {"kind": "word", "text": "happy", "pos": "adj"},
    "w_big": {"kind": "word", "text": "big", "pos": "adj"}, "w_go": {"kind": "word", "text": "go", "pos": "verb"},
    "w_yesterday": {"kind": "word", "text": "yesterday", "pos": "time"},
    "w_tomorrow": {"kind": "word", "text": "tomorrow", "pos": "time"},
    "w_not": {"kind": "word", "text": "not", "pos": "neg"}, "w_and": {"kind": "word", "text": "and", "pos": "conj"},
    "w_what": {"kind": "word", "text": "what", "pos": "wh"}, "hello": {"kind": "word", "text": "hello", "pos": "other"},
    "thanks": {"kind": "phrase", "text": "Thank you."}, "letter_r": {"kind": "letter", "text": "R"},
    "letter_a": {"kind": "letter", "text": "A"}, "1": {"kind": "digit", "text": "1"}, "2": {"kind": "digit", "text": "2"},
}
for _k, _v in VOCAB.items():
    _v.update(id=_k, label=_v["text"])

token = st.builds(lambda i, q, n: {"id": i, "flags": {"question": q, "negation": n}},
                  st.sampled_from(sorted(VOCAB) + ["unknown_sign"]), st.booleans(), st.booleans())


@settings(max_examples=400, deadline=None)
@given(st.lists(token, max_size=12))
def test_tc26_translation_is_always_a_sentence(tokens):
    """TC-26 PBT: for ANY sequence of signs the translator returns a capitalised sentence with end punctuation
    (or nothing, for nothing it knows) and never crashes."""
    out = assemble(tokens, VOCAB)
    known = [t for t in tokens if t["id"] in VOCAB]
    if not known:
        assert out["text"] == ""
        return
    for part in out["parts"]:
        assert part["text"][0].isupper() or part["text"][0].isdigit(), part
        assert part["text"][-1] in ".?!", part
    assert "  " not in out["text"]


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(["1", "2"]), min_size=1, max_size=9))
def test_tc27_digit_runs_become_one_number(digits):
    """TC-27 PBT: a run of digit signs is read as one number ("1","2","2" -> "122.")."""
    assert assemble(digits, VOCAB)["text"] == "".join(digits) + "."


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(sorted(VOCAB)), max_size=8))
def test_tc28_unknown_signs_are_ignored(ids):
    """TC-28 PBT: inserting signs the vocabulary does not know never changes the translation."""
    noisy = [x for i in ids for x in (i, "not_in_vocab")]
    assert assemble(noisy, VOCAB)["text"] == assemble(ids, VOCAB)["text"]


# ---- security / robustness ------------------------------------------------------------------------------
@pytest.mark.parametrize("tc,label", [
    ("TC-29 SEC path traversal", "../../etc/passwd"),
    ("TC-30 SEC over-long id", "a" * 500),
    ("TC-31 SEC Windows path", "..\\..\\x"),
])
def test_hostile_sign_ids(client, tc, label):
    r = client.post("/api/samples", json={"label": label, "frames": _frames(client)})
    assert 400 <= r.status_code < 500, tc
    assert client.get("/api/samples/" + label.replace("/", "%2F")).status_code in (400, 404, 422), tc


def test_tc32_oversized_body_rejected(client):
    """TC-32 SEC: a request body over the configured limit is refused before it is parsed."""
    huge = {"frames": [{"r": [0.123456789] * 63, "l": [0.123456789] * 63}] * 400, "pad": "x" * (config.MAX_JSON_KB * 1024)}
    assert client.post("/api/predict", json=huge).status_code == 413


# ---- performance ----------------------------------------------------------------------------------------
def test_tc33_predict_latency(client):
    """TC-33 PERF: median /api/predict latency stays well under the 300 ms a live conversation can tolerate."""
    frames = _frames(client)
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        assert client.post("/api/predict", json={"frames": frames, "mode": "words"}).status_code == 200
        times.append(time.perf_counter() - t0)
    assert statistics.median(times) < 0.3, f"median {statistics.median(times) * 1000:.0f} ms"


def test_tc34_translate_latency():
    """TC-34 PERF: a 12-sign sentence is translated in under 5 ms on average."""
    ids = ["w_yesterday", "w_i", "w_mother", "w_doctor", "w_and", "w_she", "w_happy", "letter_r", "letter_a", "1", "2", "thanks"]
    t0 = time.perf_counter()
    for _ in range(500):
        assemble(ids, VOCAB)
    assert (time.perf_counter() - t0) / 500 < 0.005


def test_tc46_demo_preset_uses_only_strong_word_signs(client):
    """TC-46 EP: the demo panel lists only word/phrase signs with cross-validated F1 >= 0.85, never letters."""
    d = client.get("/api/demo").json()
    rep = client.get("/api/model").json()["report"]
    assert d["min_f1"] == 0.85
    for w in d["words"]:
        assert client.kind_of[w["id"]] == "word"
        assert rep["per_sign"][w["id"]]["f1"] >= 0.85
    assert len(d["words"]) <= 12


def test_tc47_demo_preset_without_model(tmp_path):
    """TC-47 EP: with no trained model the demo preset is empty, not an error."""
    d = TestClient(create_app(tmp_path)).get("/api/demo").json()
    assert d["words"] == [] and d["sentences"] == []


def test_tc48_model_needing_a_missing_package_is_explained(tmp_path, monkeypatch):
    """TC-48 EP invalid: a saved CNN model on a machine without PyTorch -> no model, and a clear message."""
    from backend import model as model_mod
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "model.joblib").write_bytes(b"placeholder")

    def needs_torch(_path):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")
    monkeypatch.setattr(model_mod.SignModel, "load", staticmethod(needs_torch))
    c = TestClient(create_app(tmp_path))
    assert c.get("/api/model").json()["ready"] is False
    assert "torch" in c.get("/api/train/status").json()["error"]


@pytest.mark.parametrize("tc,make", [
    ("TC-49 SEC traversal to a folder without videos", lambda d: str(d / "a" / ".." / ".." / d.name / "empty")),
    ("TC-50 SEC path is a file, not a folder", lambda d: str(d / "secret.txt")),
    ("TC-51 SEC traversal to a missing folder", lambda d: str(d / ".." / "no_such_folder_xyz")),
])
def test_import_folder_hostile_paths(tmp_path, tc, make):
    """import-folder only reads video/photo files below the given folder and returns no file contents; hostile
    paths give a clear 400, never a 500 or an import of something else."""
    (tmp_path / "empty").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "secret.txt").write_text("not a video")
    c = TestClient(create_app(tmp_path / "data"))
    r = c.post("/api/import-folder", json={"path": make(tmp_path)})
    assert r.status_code == 400, (tc, r.status_code, r.text)
    assert "secret" not in r.text or "not a video" not in r.text


def test_tc52_demo_ranks_by_heldout_f1_when_available():
    """TC-52 DT: a held-out evaluation of the same model type wins over the optimistic cross-validation F1;
    one of another model type is ignored."""
    from backend import demo
    vocab = {"a": {"label": "A", "kind": "word", "text": "a"}, "b": {"label": "B", "kind": "word", "text": "b"},
             "q": {"label": "Q", "kind": "letter", "text": "Q"}}
    report = {"model": "cnn", "labels": ["a", "b", "q"],
              "per_sign": {"a": {"f1": 1.0}, "b": {"f1": 0.9}, "q": {"f1": 1.0}}}
    ev = {"model": "cnn", "by_split": {"session": {"per_sign": {"a": {"f1": 0.3, "support": 5},
                                                                "b": {"f1": 0.85, "support": 5},
                                                                "q": {"f1": 1.0, "support": 5}}}}}
    d = demo.preset(report, vocab, ev)
    assert d["measure"] == "held-out sessions" and [w["id"] for w in d["words"]] == ["b"]
    d = demo.preset(report, vocab, {**ev, "model": "svm"})
    assert d["measure"] == "cross-validation" and [w["id"] for w in d["words"]] == ["a", "b"]
