"""Shipped scenarios only use signs the pilot vocabulary has recordings for; unsignable phrases are reported."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, scenarios  # noqa: E402
from backend.store import Store  # noqa: E402

# Signs with recordings after importing INCLUDE (Greetings, Pronouns, Days_and_Time) and the Kaggle
# letters/digits photos, as listed in DATASET_REPORT.md.
INCLUDE = ["Hello", "How are you", "Alright", "Good Morning", "Good afternoon", "Good evening", "Good night",
           "Thank you", "Pleased", "I", "You", "He", "She", "It", "We", "You (plural)", "They", "Sunday", "Monday",
           "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Today", "Tomorrow", "Yesterday", "Week",
           "Month", "Year", "Hour", "Minute", "Second", "Morning", "Afternoon", "Evening", "Night", "Time"]


@pytest.fixture
def pilot(tmp_path):
    store = Store(tmp_path / "data")
    store.add_pack("alphabet")
    ids = [store.find_or_adopt(l, False)["id"] if store.find_or_adopt(l, False) else store.add_sign(l, "word")["id"]
           for l in INCLUDE]
    ids += [f"letter_{c}" for c in "abcdefghijklmnopqrstuvwxyz"] + [str(d) for d in range(1, 10)]
    for i in ids:
        store.add_sample(i, [{"r": [0.0] * 63}])
    return store


def test_shipped_scenarios_are_fully_signable(pilot):
    shipped = scenarios.load(config.SCENARIO_DIR)
    assert {s["id"] for s in shipped} == {"hospital_desk", "bank", "college_office"}
    checked = scenarios.check(shipped, pilot.vocab_map(), pilot.counts())
    bad = [(s["id"], p["text"], p["missing"]) for s in checked for p in s["phrases"] if p["status"] != "ok"]
    assert bad == []
    assert all(len(s["phrases"]) >= 10 for s in checked)


def test_unsignable_phrases_are_listed(pilot):
    st = scenarios.phrase_status("Where does it hurt?", pilot.vocab_map(), pilot.counts())
    assert st["status"] == "spelled" and "hurt" in st["spelled"]                  # fingerspelled, not a sign
    st = scenarios.phrase_status("Room 10", pilot.vocab_map(), pilot.counts())
    assert st["status"] == "missing" and "0" in st["missing"]                     # digit 0 has no recording
    st = scenarios.phrase_status("Good morning, how are you?", pilot.vocab_map(), pilot.counts())
    assert st["status"] == "ok" and st["gloss"] == "GOOD MORNING HOW ARE YOU"


def test_scenarios_endpoint_reports_status(tmp_path):
    from fastapi.testclient import TestClient
    from backend.app import create_app

    c = TestClient(create_app(tmp_path / "data"))
    got = c.get("/api/scenarios").json()
    assert {s["id"] for s in got} == {"hospital_desk", "bank", "college_office"}
    # a fresh install has no recordings, so nothing can be signed yet - and the API says so per phrase
    assert all(p["status"] == "missing" and p["missing"] for s in got for p in s["phrases"])
