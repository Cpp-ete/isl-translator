import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.features import frames_to_vector, parse_frames, vector_length  # noqa: E402
from backend.translator import assemble  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402


def test_feature_vector_shape_and_idle_trimming():
    rng = np.random.default_rng(0)
    spec = make_sign_specs(4)[1]
    a = make_sample(spec, rng, n_idle=(0, 1))
    pad = [{"l": None, "r": None, "p": a[0]["p"]}] * 15
    v1 = frames_to_vector(a)
    v2 = frames_to_vector(pad + a + pad)
    assert v1.shape == v2.shape == (vector_length(),)
    assert np.allclose(v1, v2, atol=1e-5), "idle frames must not change the features"


def test_translation_invariance():
    rng = np.random.default_rng(1)
    frames = make_sample(make_sign_specs(4)[2], rng)
    shifted = []
    for f in frames:
        g = {}
        for k, v in f.items():
            if v is None:
                g[k] = None
                continue
            arr = np.array(v).reshape(-1, 3)
            arr[:, 0] += 0.2
            arr[:, 1] -= 0.07
            g[k] = arr.reshape(-1).tolist()
        shifted.append(g)
    d = np.abs(frames_to_vector(frames) - frames_to_vector(shifted)).max()
    assert d < 1e-3


def test_no_hands_rejected():
    with pytest.raises(ValueError):
        frames_to_vector([{"l": None, "r": None, "p": None}] * 10)
    with pytest.raises(ValueError):
        parse_frames([])


def test_translator_rules():
    vocab = {
        "1": {"kind": "digit", "text": "1"}, "2": {"kind": "digit", "text": "2"},
        "5": {"kind": "digit", "text": "5"},
        "thanks": {"kind": "phrase", "text": "Thank you."},
        "go": {"kind": "phrase", "text": "May I go out?"},
        "teacher": {"kind": "word", "text": "teacher"}, "help": {"kind": "word", "text": "help"},
    }
    assert assemble(["1", "2", "5"], vocab)["text"] == "125."
    assert assemble(["go", "thanks"], vocab)["text"] == "May I go out? Thank you."
    assert assemble(["teacher", "help", "1", "2"], vocab)["text"] == "Teacher help 12."
    assert assemble(["1", "thanks", "2"], vocab)["text"] == "1. Thank you. 2."
    assert assemble(["unknown"], vocab)["text"] == ""


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("data")
    c = TestClient(create_app(data_dir))
    c.data_dir = data_dir
    return c


N_SIGNS, PER_SIGN, TEST_PER_SIGN = 12, 14, 6


def test_full_api_flow(client):
    # predicting before training is a clear error, not a crash
    r = client.post("/api/predict", json={"frames": [{"l": None, "r": None}]})
    assert r.status_code == 409

    specs = make_sign_specs(N_SIGNS)
    rng = np.random.default_rng(42)
    for s in specs:  # custom vocabulary
        client.delete("/api/vocab/" + s["id"])
    vocab_ids = {}
    for s in specs:
        r = client.post("/api/vocab", json={"label": f"sign {s['id']}", "kind": "word"})
        assert r.status_code == 200
        vocab_ids[s["id"]] = r.json()["id"]
    # remove the default vocab so training only sees the synthetic signs
    for v in client.get("/api/vocab").json():
        if v["id"] not in vocab_ids.values():
            client.delete("/api/vocab/" + v["id"])

    for s in specs:
        for _ in range(PER_SIGN):
            r = client.post("/api/samples", json={"label": vocab_ids[s["id"]], "frames": make_sample(s, rng)})
            assert r.status_code == 200, r.text

    # bad samples are rejected
    bad = client.post("/api/samples", json={"label": vocab_ids["s0"], "frames": [{"l": None, "r": None}] * 12})
    assert bad.status_code == 400
    assert client.post("/api/samples", json={"label": "nope", "frames": make_sample(specs[0], rng)}).status_code == 404

    t0 = time.time()
    assert client.post("/api/train", json={"augment": 8}).status_code == 200
    while True:
        st = client.get("/api/train/status").json()
        if not st["running"]:
            break
        time.sleep(0.5)
        assert time.time() - t0 < 600, "training too slow"
    assert st["error"] is None, st["error"]
    rep = st["report"]
    print("\nTRAIN SECONDS", rep["seconds"], "MODEL", rep["model"], "CV", rep["cv_accuracy_by_model"])
    assert rep["cv_accuracy"] > 0.9
    # F1 metrics: per sign, macro and weighted
    ps = rep["per_sign"]
    assert set(ps) == set(rep["labels"])
    assert all(0 <= v["f1"] <= 1 and v["support"] == PER_SIGN for v in ps.values())
    assert abs(rep["macro_f1"] - sum(v["f1"] for v in ps.values()) / len(ps)) < 1e-6
    assert rep["macro_f1"] > 0.9 and rep["weighted_f1"] > 0.9

    # held-out fresh samples from a different RNG stream
    rng2 = np.random.default_rng(999)
    correct = total = 0
    for s in specs:
        for _ in range(TEST_PER_SIGN):
            r = client.post("/api/predict", json={"frames": make_sample(s, rng2)})
            assert r.status_code == 200
            top = r.json()["predictions"][0]
            correct += top["id"] == vocab_ids[s["id"]]
            total += 1
    acc = correct / total
    print("HELD-OUT ACCURACY", acc)
    assert acc > 0.9

    # no-hand sequences give a clean 400
    r = client.post("/api/predict", json={"frames": [{"l": None, "r": None}] * 10})
    assert r.status_code == 400

    # translation endpoint
    r = client.post("/api/translate", json={"ids": [vocab_ids["s0"], vocab_ids["s1"]]})
    assert r.json()["text"] == "Sign s0 sign s1."

    # export -> import round trip into a fresh app
    blob = client.get("/api/export").content
    assert zipfile.ZipFile(io.BytesIO(blob)).namelist()
    fresh = TestClient(create_app(Path(__import__("tempfile").mkdtemp())))
    r = fresh.post("/api/import", content=blob)
    assert r.status_code == 200
    assert r.json()["samples_added"] == N_SIGNS * PER_SIGN
    counts = {v["id"]: v["samples"] for v in fresh.get("/api/vocab").json()}
    assert counts[vocab_ids["s3"]] == PER_SIGN

    # restart: a new app on the same data dir loads the trained model from disk
    restarted = TestClient(create_app(client.data_dir))
    assert restarted.get("/api/model").json()["ready"] is True
    r = restarted.post("/api/predict", json={"frames": make_sample(specs[4], np.random.default_rng(5))})
    assert r.status_code == 200 and r.json()["predictions"][0]["id"] == vocab_ids["s4"]
