"""Access control, limits, input fuzzing, consent/withdrawal, failure log, backups, confidence states."""
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import config  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.backup import list_backups, make_backup, restore_backup  # noqa: E402
from backend.model import confidence_state  # noqa: E402
from backend.people import CONSENT_VERSION  # noqa: E402
from backend.store import Store  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402

TH = dict(config.DEFAULT_THRESHOLDS)


def _client(tmp_path, codes=None):
    app = create_app(tmp_path / "data", access_codes=codes)
    return app, TestClient(app)


def _wait_training(c):
    for _ in range(600):
        st = c.get("/api/train/status").json()
        if not st["running"]:
            return st
        time.sleep(0.1)
    raise AssertionError("training never finished")


# ---- access control --------------------------------------------------------------------------
def test_open_without_codes(tmp_path):
    _, c = _client(tmp_path)
    assert c.get("/api/vocab").status_code == 200
    assert c.post("/api/login", json={"code": "x"}).json() == {"ok": True, "required": False}


def test_access_code_required_and_checked(tmp_path):
    _, c = _client(tmp_path, ["s3cret-code"])
    assert c.get("/api/health").status_code == 200                       # always open
    assert c.get("/api/vocab").status_code == 401
    assert c.get("/api/vocab", headers={"X-Access-Code": "wrong"}).status_code == 401
    assert c.get("/api/vocab", headers={"X-Access-Code": "s3cret-code"}).status_code == 200
    assert c.get("/").status_code == 200                                  # the app shell itself is public
    r = c.post("/api/login", json={"code": "s3cret-code"})
    assert r.status_code == 200 and "isl_access" in r.cookies
    assert c.get("/api/vocab").status_code == 200                         # cookie from /api/login


def test_per_user_tokens_and_lockout(tmp_path):
    app, c = _client(tmp_path, ["tok-alice", "tok-bob"])
    assert c.get("/api/vocab", headers={"X-Access-Code": "tok-bob"}).status_code == 200
    for _ in range(config.AUTH_MAX_FAILURES):
        assert c.post("/api/login", json={"code": "guess"}).status_code == 401
    r = c.get("/api/vocab", headers={"X-Access-Code": "tok-alice"})
    assert r.status_code == 429 and "Retry-After" in r.headers          # locked even with the right code
    assert c.post("/api/login", json={"code": "tok-alice"}).status_code == 429
    app.state.limiter.reset("testclient")
    assert c.get("/api/vocab", headers={"X-Access-Code": "tok-alice"}).status_code == 200


# ---- limits and fuzzing -------------------------------------------------------------------------
def test_body_size_limit(tmp_path):
    _, c = _client(tmp_path)
    big = "x" * (config.MAX_JSON_KB * 1024 + 10)
    r = c.post("/api/history", content=json.dumps({"text": big}), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def _train_small(c, n_signs=3, per=4, signer=None):
    specs = make_sign_specs(n_signs, seed=3)
    rng = np.random.default_rng(1)
    ids = []
    for i, spec in enumerate(specs):
        sid = c.post("/api/vocab", json={"label": f"Sign {i}", "kind": "word"}).json()["id"]
        ids.append(sid)
        for _ in range(per):
            assert c.post("/api/samples", json={"label": sid, "frames": make_sample(spec, rng), "signer": signer}).status_code == 200
    assert c.post("/api/train", json={"augment": 2}).status_code == 200
    assert _wait_training(c)["error"] is None
    return ids, specs


def test_fuzz_predict_and_samples_never_500(tmp_path):
    _, c = _client(tmp_path)
    ids, specs = _train_small(c)
    good = make_sample(specs[0], np.random.default_rng(5))
    rnd = random.Random(0)
    junk_values = [None, "x", 1, -1, 1e308, [], {}, [1] * 63, ["a"] * 63, [float("nan")] * 63, [1e9] * 63,
                   [0.1] * 62, [0.1] * 64, [[0.1]] * 63, True]
    bodies = [b"", b"not json", b"[]", b"{}", b'{"frames": null}', b'{"frames": []}', b'{"frames": "abc"}',
              b'{"frames": [1,2,3]}', b'{"frames": [{"l": NaN}]}', json.dumps({"frames": good * 3}).encode()]
    for _ in range(150):
        frames = []
        for f in good[: rnd.randint(1, len(good))]:
            f = dict(f)
            for k in rnd.sample(["l", "r", "p", "t", "zz"], rnd.randint(0, 3)):
                f[k] = rnd.choice(junk_values)
            frames.append(f)
        bodies.append(json.dumps({"frames": frames, "top_k": rnd.choice([1, 3, 0, 99, "a"])}).encode())
    for body in bodies:
        for url, extra in (("/api/predict", {}), ("/api/samples", {"label": ids[0]})):
            payload = body
            if extra and body.startswith(b"{") and b"frames" in body:
                try:
                    payload = json.dumps({**json.loads(body), **extra}).encode()
                except ValueError:
                    pass
            r = c.post(url, content=payload, headers={"Content-Type": "application/json"})
            assert r.status_code < 500, (url, payload[:200], r.text[:200])
    for label in ("../etc", "A B", "x" * 500, "%2e%2e"):
        assert c.post("/api/samples", json={"label": label, "frames": good}).status_code in (404, 422)
        assert c.get(f"/api/samples/{label}").status_code < 500


# ---- confidence states -----------------------------------------------------------------------------
def test_confidence_states():
    assert confidence_state([], TH) == "rejected"
    assert confidence_state([{"prob": 0.9, "novelty": 0.8}, {"prob": 0.05}], TH) == "confident"
    assert confidence_state([{"prob": 0.9, "novelty": 3.0}, {"prob": 0.05}], TH) == "rejected"   # unlike anything taught
    assert confidence_state([{"prob": 0.2}, {"prob": 0.1}], TH) == "rejected"
    assert confidence_state([{"prob": 0.5}, {"prob": 0.45}], TH) == "uncertain"                 # ambiguous
    assert confidence_state([{"prob": 0.9, "novelty": 2.0}, {"prob": 0.05}], TH) == "uncertain"


def test_predict_returns_state_and_calibrated_thresholds(tmp_path):
    app, c = _client(tmp_path)
    _, specs = _train_small(c)
    frames = make_sample(specs[1], np.random.default_rng(9))
    r = c.post("/api/predict", json={"frames": frames}).json()
    assert r["state"] in ("confident", "uncertain", "rejected") and r["thresholds"]["calibrated"] is False
    th = {**TH, "confident_prob": 1.01, "calibrated": True}
    (app.state.trainer.thresholds_path).write_text(json.dumps(th))
    r = c.post("/api/predict", json={"frames": frames}).json()
    assert r["state"] != "confident" and r["thresholds"]["calibrated"] is True
    assert c.get("/api/model").json()["thresholds"]["confident_prob"] == 1.01


# ---- consent, sessions, withdrawal ---------------------------------------------------------------------
def test_consent_required(tmp_path):
    _, c = _client(tmp_path)
    t = c.get("/api/consent").json()
    assert t["version"] == CONSENT_VERSION and "No video" in t["text"] and "withdraw" in t["text"].lower()
    assert c.post("/api/signers", json={"consent": False, "consent_version": CONSENT_VERSION}).status_code == 400
    assert c.post("/api/signers", json={"consent": True, "consent_version": "0.1"}).status_code == 400
    assert c.post("/api/signers", json={"consent": True, "consent_version": CONSENT_VERSION,
                                        "age_band": "under 18"}).status_code == 400   # needs guardian consent
    s = c.post("/api/signers", json={"consent": True, "consent_version": CONSENT_VERSION, "age_band": "18-29",
                                     "dominant_hand": "left", "region": "Jaipur <script>"}).json()
    assert s["id"].startswith("S-") and s["consented_at"] and s["region"] == "Jaipur script"
    assert c.post("/api/sessions", json={"signer": "S-000000", "signs": ["1"], "takes": 2}).status_code == 403


def test_session_resume_accept_reject(tmp_path):
    _, c = _client(tmp_path)
    signer = c.post("/api/signers", json={"consent": True, "consent_version": CONSENT_VERSION}).json()["id"]
    sess = c.post("/api/sessions", json={"signer": signer, "signs": ["1", "2"], "takes": 2}).json()
    frames = make_sample(make_sign_specs(2, seed=4)[0], np.random.default_rng(2))
    sid = sess["id"]
    r = c.post(f"/api/sessions/{sid}/takes", json={"sign": "1", "accepted": False}).json()
    assert r["sample_id"] is None and r["session"]["rejected"] == {"1": 1}
    for _ in range(2):
        r = c.post(f"/api/sessions/{sid}/takes", json={"sign": "1", "accepted": True, "frames": frames}).json()
    assert r["session"]["index"] == 1 and not r["session"]["done"]                        # moved on to "2"
    assert c.post(f"/api/sessions/{sid}/takes", json={"sign": "1", "accepted": True}).status_code == 400
    # an interrupted session is listed and resumes where it stopped
    again = [s for s in c.get("/api/sessions").json() if s["id"] == sid][0]
    assert again["index"] == 1 and again["accepted"] == {"1": 2}
    meta = [m for m in c.app.state.store.sample_meta().values() if m.get("signer") == signer]
    assert len(meta) == 2 and all(m["source"] == "recording:session" for m in meta)


def test_withdraw_deletes_everything_and_retrains_without_it(tmp_path):
    app, c = _client(tmp_path)
    signer = c.post("/api/signers", json={"consent": True, "consent_version": CONSENT_VERSION}).json()["id"]
    ids, specs = _train_small(c, n_signs=3, per=4)                                        # own recordings
    sess = c.post("/api/sessions", json={"signer": signer, "signs": ids, "takes": 3}).json()
    rng = np.random.default_rng(7)
    for i, sid in enumerate(ids):
        for _ in range(3):
            c.post(f"/api/sessions/{sess['id']}/takes", json={"sign": sid, "accepted": True, "frames": make_sample(specs[i], rng)})
    c.post("/api/failures", json={"frames": make_sample(specs[0], rng), "state": "rejected"})
    people = app.state.store.dir
    with open(people / "failures" / next(p.name for p in (people / "failures").glob("*.jsonl")), "a") as f:
        f.write(json.dumps({"ts": "2026-01-01T00:00:00", "signer": signer, "state": "rejected"}) + "\n")
    assert c.post("/api/train", json={"augment": 2}).status_code == 200
    rep = _wait_training(c)["report"]
    assert rep["n_real_samples"] == 21 and signer in rep["signers"]

    r = c.delete(f"/api/signers/{signer}").json()
    assert r["samples_deleted"] == 9 and r["sessions_deleted"] == 1 and r["failures_deleted"] == 1 and r["known"]
    assert r["retraining"] is True
    rep = _wait_training(c)["report"]
    assert rep["n_real_samples"] == 12 and signer not in rep["signers"]                   # gone from the next training run
    on_disk = " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in people.rglob("*") if p.is_file()
                       and p.suffix in (".json", ".jsonl", ".log"))
    assert signer not in on_disk                                                           # gone from storage
    assert all(s["id"] != signer for s in c.get("/api/signers").json()["signers"])
    assert c.delete("/api/signers/not-an-id").status_code == 400


# ---- failure log -----------------------------------------------------------------------------------------
def test_failure_log_is_landmarks_only(tmp_path):
    app, c = _client(tmp_path)
    frames = make_sample(make_sign_specs(1)[0], np.random.default_rng(1))
    r = c.post("/api/failures", json={"frames": frames, "state": "uncertain", "note": "I signed water",
                                      "predictions": [{"id": "1", "label": "1", "prob": 0.4, "novelty": 1.2}],
                                      "video": "data:video/webm;base64,AAAA"})
    assert r.status_code == 200
    d = app.state.store.dir / "failures"
    line = json.loads(next(d.glob("*.jsonl")).read_text().splitlines()[0])
    assert set(line) == {"ts", "state", "note", "frames", "predictions"}                   # extra "video" dropped
    assert "uncertain" in (d / "failures.log").read_text() and "1 40%" in (d / "failures.log").read_text()
    assert c.get("/api/failures").json()[0]["note"] == "I signed water"
    assert c.delete("/api/failures").json() == {"deleted": 1}
    assert c.get("/api/failures").json() == []


# ---- provenance ------------------------------------------------------------------------------------------
def test_provenance_and_legacy_migration(tmp_path):
    store = Store(tmp_path / "data")
    d = store.samples_dir / "1"
    d.mkdir(parents=True)
    (d / "1_aa.json").write_text("[]")
    (store.samples_dir / "_signers.json").write_text(json.dumps({"1/1_aa": "Asha"}))
    (store.samples_dir / "_sources.json").write_text(json.dumps({"1/1_aa": "5. one/x.MOV:10"}))
    assert store.sample_meta() == {"1/1_aa": {"signer": "Asha", "file": "5. one/x.MOV:10"}}  # migrated, untagged
    assert store.imported_sources("1") == {"5. one/x.MOV:10"}
    store.set_source(["1/1_aa"], "dataset:include")
    _, c = _client(tmp_path)
    assert c.get("/api/provenance").json() == [{"source": "dataset:include", "samples": 1, "licence": "CC BY 4.0",
                                                "title": c.get("/api/provenance").json()[0]["title"]}]


# ---- backups -----------------------------------------------------------------------------------------------
def test_backup_wipe_restore(tmp_path):
    import shutil

    _, c = _client(tmp_path)
    ids, _ = _train_small(c)
    data, backups = tmp_path / "data", tmp_path / "backups"
    before = {p.relative_to(data).as_posix(): p.read_bytes() for p in data.rglob("*") if p.is_file()}
    assert "models/model.joblib" in before
    for _ in range(9):
        make_backup(data, backups, keep=7)
    assert len(list_backups(backups)) == 7                                                  # rotated
    shutil.rmtree(data)                                                                     # wipe
    n, safety = restore_backup(list_backups(backups)[-1], data, backups)
    after = {p.relative_to(data).as_posix(): p.read_bytes() for p in data.rglob("*") if p.is_file()}
    assert after == before and n == len(before) and safety is None
    # restoring over existing data keeps a safety copy and empties the folder in place (Docker mount point)
    (data / "junk.txt").write_text("x")
    inode = data.stat().st_ino
    n, safety = restore_backup(list_backups(backups)[0], data, backups)
    assert safety is not None and "junk.txt" in zipfile.ZipFile(safety).namelist()
    assert not (data / "junk.txt").exists() and data.stat().st_ino == inode
    _, c2 = _client(tmp_path)
    assert c2.get("/api/model").json()["ready"] and sum(v["samples"] for v in c2.get("/api/vocab").json()) == 12
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("vocab.json", "[]")
        z.writestr("../outside.txt", "x")
    with pytest.raises(ValueError):
        restore_backup(evil, tmp_path / "data2")


def test_daily_backup_due(tmp_path):
    from backend.backup import DailyBackup

    _client(tmp_path)
    b = DailyBackup(tmp_path / "data", tmp_path / "bk", keep=7)
    assert b.run_once() is not None and b.run_once() is None                               # once a day


def test_overlong_ids_rejected_before_touching_the_disk(tmp_path):
    """Regression (found by CI on Linux): a 500-character sign id reached the file system and raised
    "File name too long" -> HTTP 500. Ids are now length-checked first, on every OS."""
    _, c = _client(tmp_path)
    long_label, long_sid = "x" * 500, "1" * 30 + "_" + "a" * 40
    for method, url in (("GET", f"/api/samples/{long_label}"), ("DELETE", f"/api/samples/{long_label}"),
                        ("GET", f"/api/samples/1/{long_sid}"), ("DELETE", f"/api/samples/1/{long_sid}"),
                        ("GET", f"/api/samples/{long_label}/1_aa")):
        r = c.request(method, url)
        assert 400 <= r.status_code < 500, (method, url[:40], r.status_code)
    store = Store(tmp_path / "data2")
    with pytest.raises(ValueError):
        store.list_sample_ids("x" * 61)
    assert store.list_sample_ids("x" * 60) == []                                       # longest allowed id
