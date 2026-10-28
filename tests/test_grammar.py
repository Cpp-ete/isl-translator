"""Gloss -> English grammar layer, packs and the optional LLM refinement (mocked)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ISL_DATA_DIR", str(Path(__file__).parent / "_tmp_data"))

from fastapi.testclient import TestClient  # noqa: E402

from backend import llm  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.store import Store, starter_packs  # noqa: E402
from backend.translator import assemble  # noqa: E402


def _vocab(tmp_path):
    st = Store(tmp_path)
    st.add_pack("alphabet"); st.add_pack("classroom_words")
    return st.vocab_map()


def T(v, ids, **kw):
    return assemble(ids, v)["text"]


def test_rules(tmp_path):
    v = _vocab(tmp_path)
    assert T(v, ["w_i", "w_water", "w_drink"]) == "I drink water."
    assert T(v, ["w_i", "w_happy"]) == "I am happy."
    assert T(v, ["w_he", "w_go", "w_school"]) == "He goes to school."
    assert T(v, ["w_yesterday", "w_i", "w_go", "w_school"]).startswith("Yesterday, I went")
    assert T(v, ["w_tomorrow", "w_i", "w_come"]) == "Tomorrow, I will come."
    assert T(v, ["w_you", "w_name", "w_what"]) == "What is your name?"
    assert T(v, ["w_you", "w_where"]) == "Where are you?"
    assert T(v, ["w_i", "w_understand", "w_not"]) == "I do not understand."
    assert T(v, ["w_you", "w_want", "w_water"]) == "You want water."
    assert T(v, ["w_please", "w_help"]) == "Please help."
    assert T(v, ["w_i", "w_student"]) == "I am a student."


def test_flags(tmp_path):
    v = _vocab(tmp_path)
    q = assemble([{"id": "w_you", "flags": {}}, {"id": "w_happy", "flags": {"question": True}}], v)
    assert q["text"] == "Are you happy?"
    n = assemble([{"id": "w_i", "flags": {}}, {"id": "w_understand", "flags": {"negation": True}}], v)
    assert n["text"] == "I do not understand."
    q2 = assemble([{"id": "w_you", "flags": {"question": True}}, {"id": "w_eat", "flags": {}}], v)
    assert q2["text"] == "Do you eat?"


def test_fingerspelling_and_numbers(tmp_path):
    v = _vocab(tmp_path)
    r = assemble(["w_my" if "w_my" in v else "w_i", "letter_r", "letter_a", "letter_v", "letter_i"], v)
    assert "Ravi" in r["text"]
    assert assemble(["letter_r", "letter_a", "letter_v", "letter_i"], v)["text"] == "Ravi."
    assert T(v, ["1", "2", "5"]) == "125."
    assert T(v, ["w_i", "w_have", "2", "w_book"]).startswith("I have")


def test_phrase_passthrough(tmp_path):
    v = _vocab(tmp_path)
    t = T(v, ["w_i", "w_go", "thank_you"])
    assert t.endswith("Thank you.")


def test_packs_api(tmp_path):
    c = TestClient(create_app(tmp_path))
    names = {p["name"]: p for p in c.get("/api/packs").json()}
    assert names["alphabet"]["total"] == 26 and names["alphabet"]["added"] == 0
    assert c.post("/api/packs/alphabet").json()["added"] == 26
    assert c.post("/api/packs/alphabet").json()["added"] == 0
    assert c.post("/api/packs/nope").status_code == 404
    r = c.post("/api/vocab", json={"label": "Which", "kind": "word", "question": True, "pos": "wh"}).json()
    assert r["question"] is True and r["pos"] == "wh"
    assert c.post("/api/vocab", json={"label": "x", "kind": "word", "pos": "bogus"}).status_code == 400
    assert "llm" in c.get("/api/health").json()


def test_translate_api_with_tokens(tmp_path):
    c = TestClient(create_app(tmp_path))
    c.post("/api/packs/classroom_words")
    r = c.post("/api/translate", json={"tokens": [{"id": "w_you"}, {"id": "w_name"}, {"id": "w_what"}]}).json()
    assert r["text"] == "What is your name?" and r["method"] == "rules"


class FakeResp:
    def __init__(self, status, payload): self.status_code, self._p = status, payload
    def json(self): return self._p


class FakeClient:
    def __init__(self, resp): self.resp, self.calls = resp, []
    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json, headers)); return self.resp


def test_llm_refine(tmp_path, monkeypatch):
    v = _vocab(tmp_path)
    out = assemble(["w_yesterday", "w_i", "w_go", "w_school"], v)
    parts = out["parts"]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert not llm.available() and llm.refine(parts, out["text"]) is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    ok = FakeClient(FakeResp(200, {"content": [{"type": "text", "text": "Yesterday I went to school."}]}))
    assert llm.refine(parts, out["text"], client=ok) == "Yesterday I went to school."
    url, body, headers = ok.calls[0]
    assert url.endswith("/v1/messages") and headers["x-api-key"] == "k" and "YESTERDAY" in body["messages"][0]["content"]
    # invalid: changes a number
    n = assemble(["1", "2", "w_book"], v)
    bad = FakeClient(FakeResp(200, {"content": [{"type": "text", "text": "Page 13 book."}]}))
    assert llm.refine(n["parts"], n["text"], client=bad) is None
    # http error and exceptions fall back
    assert llm.refine(parts, out["text"], client=FakeClient(FakeResp(500, {}))) is None

    class Boom:
        def post(self, *a, **k): raise TimeoutError()
    assert llm.refine(parts, out["text"], client=Boom()) is None


def test_more_grammar(tmp_path):
    st = Store(tmp_path)
    for p in ("classroom_words", "grammar_words", "people_places", "actions_feelings", "days_time"):
        st.add_pack(p)
    v = st.vocab_map()
    t = lambda *ids: assemble(list(ids), v)["text"]
    assert t("w_i", "w_go", "w_school") == "I go to school."
    assert t("w_i", "w_go", "w_home") == "I go home."
    assert t("w_he", "w_go", "w_school") == "He goes to school."
    assert t("w_i", "w_book", "w_big", "w_read") == "I read big book."
    assert t("w_i", "w_happy", "w_and", "w_you", "w_sad") == "I am happy and you are sad."
    assert t("w_i", "w_happy", "w_but", "w_you", "w_sad") == "I am happy, but you are sad."
    assert t("w_if", "w_you", "w_study", "w_you", "w_pass" if "w_pass" in v else "w_go") .startswith("If you study, you")
    assert t("w_i", "w_can", "w_go") == "I can go."
    assert t("w_i", "w_can", "w_go", "w_not") == "I cannot go."
    assert t("w_i", "w_you", "w_book", "w_read") == "I read your book."
    assert t("w_monday", "w_i", "w_go", "w_school") == "Monday, I go to school."
    a = assemble([{"id": "w_i"}, {"id": "w_eat", "flags": {"affirm": True}}], v)["text"]
    assert a == "Yes, I eat."


def test_history_persists(tmp_path):
    c = TestClient(create_app(tmp_path))
    assert c.get("/api/history").json() == []
    for i in range(3):
        assert c.post("/api/history", json={"text": f"sentence {i}", "gloss": ["A"], "method": "rules"}).status_code == 200
    assert c.post("/api/history", json={"text": "  "}).status_code == 400
    h = c.get("/api/history").json()
    assert [x["text"] for x in h] == ["sentence 2", "sentence 1", "sentence 0"]    # newest first
    again = TestClient(create_app(tmp_path))                                       # "restart"
    assert [x["text"] for x in again.get("/api/history?limit=2").json()] == ["sentence 2", "sentence 1"]
    assert again.delete("/api/history").json() == {"ok": True}
    assert again.get("/api/history").json() == []


def test_new_packs(tmp_path):
    c = TestClient(create_app(tmp_path))
    names = {p["name"]: p["total"] for p in c.get("/api/packs").json()}
    assert {"alphabet", "classroom_words", "grammar_words", "people_places", "actions_feelings", "days_time"} <= set(names)
    added = sum(c.post(f"/api/packs/{n}").json()["added"] for n in names)
    vocab = c.get("/api/vocab").json()
    ids = [v["id"] for v in vocab]
    assert len(ids) == len(set(ids))      # no id collisions across packs
    assert sum(names.values()) == len(starter_packs() and [x for v in starter_packs().values() for x in v]) >= 380
    assert len(ids) == 22 + added
    keys = [(v["label"].lower(), v["kind"] == "letter") for v in vocab]
    assert len(keys) == len(set(keys))    # no two signs with the same name (e.g. the "Thank you" phrase and word)
    skipped = [x for v in starter_packs().values() for x in v if x["id"] not in set(ids)]
    assert len(skipped) == sum(names.values()) - added <= 5
    assert all((x["label"].lower(), x["kind"] == "letter") in set(keys) for x in skipped)


def test_text_to_sign_plan_and_api(tmp_path):
    from backend.reverse import plan
    st = Store(tmp_path)
    for p in ("classroom_words", "grammar_words", "people_places", "actions_feelings", "days_time", "alphabet"):
        st.add_pack(p)
    v = st.vocab_map()
    g = lambda t: plan(t, v)["gloss"]
    assert g("I drink water.") == "I WATER DRINK"
    assert g("What is your name?") == "YOU NAME WHAT"
    assert g("Yesterday I went to school.") == "YESTERDAY I SCHOOL GO"
    assert g("My name is Ravi") == "I NAME R-A-V-I"
    assert g("She likes the big book") == "SHE BIG BOOK LIKE"
    assert g("I do not want water") == "I WATER WANT NOT"
    assert plan("Where is the school?", v)["question"] is True
    c = TestClient(create_app(tmp_path))
    r = c.post("/api/text-to-sign", json={"text": "I drink water"}).json()
    assert [s["id"] for s in r["signs"]] == ["w_i", "w_water", "w_drink"] and r["playable"] == 0
    assert all(s["sample_id"] is None for s in r["signs"])


def test_text_to_sign_unknown_words_without_alphabet(tmp_path):
    from backend.reverse import plan
    st = Store(tmp_path)
    st.add_pack("classroom_words")
    r = plan("I drink chocolate", st.vocab_map())
    assert r["unknown"] == ["chocolate"] and r["gloss"] == "I DRINK"


def test_signer_tags_roundtrip_and_unseen_signer_eval(tmp_path):
    import sys as _s
    import numpy as np
    _s.path.insert(0, str(Path(__file__).resolve().parent))
    from synthetic import make_sample, make_sign_specs
    from backend import model as M

    c = TestClient(create_app(tmp_path / "a"))
    specs = make_sign_specs(6, seed=8)
    rng = np.random.default_rng(1)
    for sp in specs:
        c.post("/api/vocab", json={"label": sp["id"].upper(), "kind": "word"})
    ids = {sp["id"]: sp["id"] for sp in specs}
    samples = []
    for sp in specs:
        for who in ("amit", "priya"):
            for _ in range(5):
                fr = make_sample(sp, rng)
                assert c.post("/api/samples", json={"label": sp["id"], "frames": fr, "signer": who}).status_code == 200
                samples.append((sp["id"], fr, who))
    assert c.get("/api/signers").json() == {"signers": [], "other_tags": {"amit": 30, "priya": 30}}   # no consent records
    # export -> import keeps who recorded what
    blob = c.get("/api/export").content
    d = TestClient(create_app(tmp_path / "b"))
    d.post("/api/import", content=blob)
    assert d.get("/api/signers").json()["other_tags"] == {"amit": 30, "priya": 30}
    # unseen-signer evaluation is reported when 2+ signers exist, and absent otherwise
    _, rep = M.train(samples, augment=4)
    sc = rep["signer_cv"]
    assert sc and set(sc["per_signer"]) == {"amit", "priya"} and 0 <= sc["accuracy"] <= 1 and sc["n_test"] == 60
    _, rep1 = M.train([(a, b) for a, b, _ in samples], augment=4)
    assert rep1["signer_cv"] is None and rep1["signers"] == []


def test_diagnostics(tmp_path):
    c = TestClient(create_app(tmp_path))
    d = c.get("/api/diagnostics").json()
    assert d["data_dir_writable"] and d["model_ready"] is False and d["vocab"] == 22 and d["samples"] == 0
    assert set(d["models_local"]) == {"hand_landmarker.task", "pose_landmarker_lite.task", "face_landmarker.task"}
    assert d["version"] == c.get("/openapi.json").json()["info"]["version"]


# ---- sentence rules for the INCLUDE word vocabulary (people, places, adjectives) ---------------------
def _include_vocab():
    words = {"i": "pron", "you": "pron", "we": "pron", "he": "pron", "she": "pron", "you (plural)": "pron",
             "mother": "noun", "doctor": "noun", "teacher": "noun", "bus": "noun", "car": "noun", "hospital": "noun",
             "school": "noun", "market": "noun", "happy": "adj", "sick": "adj", "slow": "adj", "red": "adj",
             "big": "adj", "good": "adj", "expensive": "adj", "yesterday": "time", "tomorrow": "time",
             "hello": "other", "pleased": "other", "alright": "other", "morning": "time",
             "afternoon": "time", "evening": "time", "night": "time"}
    v = {}
    for t, pos in words.items():
        sid = "w_" + t.replace(" ", "_").replace("(", "").replace(")", "")
        v[sid] = {"id": sid, "label": t.title(), "kind": "word", "text": "I" if t == "i" else t, "pos": pos}
    v["letter_r"] = {"id": "letter_r", "label": "R", "kind": "letter", "text": "R"}
    v["letter_a"] = {"id": "letter_a", "label": "A", "kind": "letter", "text": "A"}
    return v


def S(ids, **flags):
    return assemble([{"id": i, "flags": flags} for i in ids], _include_vocab())["text"]


def test_copula_sentences_with_articles_and_possessives():
    assert S(["w_i", "w_mother", "w_doctor"]) == "My mother is a doctor."
    assert S(["w_mother", "w_doctor"]) == "Mother is a doctor."
    assert S(["w_bus", "w_slow"]) == "The bus is slow."
    assert S(["w_market", "w_expensive"]) == "The market is expensive."
    assert S(["w_you", "w_teacher"]) == "You are a teacher."
    assert S(["w_you_plural", "w_happy"]) == "You are happy."


def test_adjectives_attach_to_nouns_and_join_with_and():
    assert S(["w_she", "w_good", "w_teacher"]) == "She is a good teacher."
    assert S(["w_she", "w_teacher", "w_good"]) == "She is a good teacher."    # ISL noun-adjective order
    assert S(["w_car", "w_red", "w_big"]) == "The car is red and big."


def test_place_without_verb_means_going_there():
    assert S(["w_i", "w_school"]) == "I go to school."
    assert S(["w_tomorrow", "w_we", "w_hospital"]) == "Tomorrow, we will go to the hospital."
    assert S(["w_yesterday", "w_he", "w_hospital"]) == "Yesterday, he went to the hospital."
    assert S(["w_you", "w_hospital"], question=True) == "Do you go to the hospital?"


def test_greetings_tense_negation_and_questions():
    assert S(["w_hello"]) == "Hello."
    assert S(["w_hello", "w_i", "w_happy"]) == "Hello, I am happy."
    assert S(["w_pleased"]) == "Pleased to meet you."
    assert S(["w_you", "w_alright"], question=True) == "Are you alright?"
    assert S(["w_yesterday", "w_i", "w_sick"]) == "Yesterday, I was sick."
    assert S(["w_i", "w_mother", "w_sick"], negation=True) == "My mother is not sick."
    assert S(["w_you", "w_happy"], question=True) == "Are you happy?"


def test_fingerspelled_name_inside_a_sentence():
    assert S(["w_i", "letter_r", "letter_a"]) == "I am Ra."
    assert S(["w_hello", "w_i", "letter_r", "letter_a"]) == "Hello, I am Ra."


def test_demo_sentences_requested_for_lab10():
    """REQ-T4: the demo sentences give correct English."""
    v = _include_vocab()
    v["w_go"] = {"id": "w_go", "label": "Go", "kind": "word", "text": "go", "pos": "verb"}
    v["p_how_are_you"] = {"id": "p_how_are_you", "label": "How are you", "kind": "phrase", "text": "How are you?",
                          "question": True}
    v["thank_you"] = {"id": "thank_you", "label": "Thank you", "kind": "phrase", "text": "Thank you."}
    t = lambda *ids: assemble(list(ids), v)["text"]
    assert t("w_hello", "w_i", "w_happy") == "Hello, I am happy."
    assert t("w_tomorrow", "w_we", "w_hospital", "w_go") == "Tomorrow, we will go to the hospital."
    assert t("w_mother", "w_doctor") == "Mother is a doctor."
    assert t("w_car", "w_red", "w_big") == "The car is red and big."
    assert t("w_hello", "p_how_are_you") == "Hello, how are you?"
    assert t("thank_you") == "Thank you."


def test_words_without_part_of_speech():
    """Dictionary words carry no part of speech: colours and common things are guessed, anything else stays literal."""
    v = {"w_car": {"id": "w_car", "label": "Car", "kind": "word", "text": "car"},
         "w_red": {"id": "w_red", "label": "Red", "kind": "word", "text": "red"},
         "w_help": {"id": "w_help", "label": "Help", "kind": "word", "text": "help"}}
    assert assemble(["w_car", "w_red"], v)["text"] == "The car is red."
    assert assemble(["w_car", "w_help"], v)["text"] == "Car help."


def test_good_followed_by_a_time_of_day_is_the_greeting():
    # ISL often signs "Good morning" as GOOD + MORNING; it used to come out as "Morning, good."
    assert S(["w_good", "w_morning"]) == "Good morning."
    assert S(["w_good", "w_night"]) == "Good night."
    assert S(["w_hello", "w_good", "w_evening"]) == "Hello, good evening."
    assert S(["w_good", "w_afternoon", "w_i", "w_happy"]) == "Good afternoon. I am happy."
    assert S(["w_morning", "w_i", "w_happy"]) == "Morning, I am happy."      # MORNING alone stays a time word
    assert S(["w_i", "w_good"]) == "I am good."
