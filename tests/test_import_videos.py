"""Dataset importer: label/category parsing, evenly spaced selection, wire-format frames, import flow."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import import_videos as iv  # noqa: E402
from backend.features import frames_to_vector, vector_length  # noqa: E402
from backend.store import Store  # noqa: E402
from synthetic import make_sample, make_sign_specs  # noqa: E402


def test_labels_and_categories(tmp_path):
    (tmp_path / "Adjectives" / "12. loud").mkdir(parents=True)
    (tmp_path / "Adjectives" / "12. loud" / "a.mp4").write_bytes(b"x")
    (tmp_path / "Days_and_Time" / "3. Monday").mkdir(parents=True)
    (tmp_path / "Days_and_Time" / "3. Monday" / "b.MOV").write_bytes(b"x")
    (tmp_path / "water").mkdir()
    (tmp_path / "water" / "c.avi").write_bytes(b"x")
    (tmp_path / "stray.mp4").write_bytes(b"x")                       # no label folder: ignored
    (tmp_path / "water" / "notes.txt").write_text("x")
    g = iv.find_videos(tmp_path)
    assert set(g) == {("Loud", "adj"), ("Monday", "time"), ("Water", None)}
    assert iv.clean_label("007_ big_cat ") == "Big cat"


def test_pick_evenly():
    assert iv.pick_evenly(list(range(10)), 4) == [0, 2, 5, 7]
    assert iv.pick_evenly([1, 2], 5) == [1, 2]


def lm(x, y, z=0.0):
    return NS(x=x, y=y, z=z)


def test_build_frame_matches_browser_format():
    hand = [lm(0.5 + i * 0.01, 0.4 + i * 0.005) for i in range(21)]
    pose = [lm(0.1 * i, 0.02 * i) for i in range(33)]
    f = iv.build_frame([hand, hand], ["Right", "Right"], pose, aspect=2.0)    # duplicate label -> other hand
    assert len(f["r"]) == 63 and len(f["l"]) == 63 and len(f["p"]) == 21
    assert abs(f["r"][3] - 2 * 0.51) < 1e-3                                   # x scaled by aspect
    assert f["p"][3] == round(2.0 * 0.1 * 11, 4)                              # left shoulder = pose[11]
    assert iv.build_frame([], [], None, 1.0) == {}


class FakeExtractor:
    """Stands in for MediaPipe: returns a synthetic signer's frames per video file."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.specs = {}

    def frames(self, path):
        spec = self.specs.setdefault(path.parent.name, make_sign_specs(8, seed=len(self.specs) + 1)[len(self.specs)])
        if path.name.startswith("bad"):
            return [{"p": [0.0] * 21}] * 12                                  # no hands visible
        return make_sample(spec, self.rng)


def test_import_flow(tmp_path):
    root = tmp_path / "ds"
    for cat, sign, n in [("People", "1. teacher", 5), ("Adjectives", "2. loud", 3), ("Pronouns", "3. you", 2)]:
        d = root / cat / sign
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"v{i}.mp4").write_bytes(b"x")
    (root / "Adjectives" / "2. loud" / "bad1.mp4").write_bytes(b"x")
    store = Store(tmp_path / "data")
    store.add_pack("classroom_words")                                         # "You" already exists
    before = len(store.vocab())
    assert iv.run(root, store, None, dry_run=True, log=lambda *_: None)["signs"] == 3
    assert len(store.vocab()) == before                                       # dry run changes nothing

    stats = iv.run(root, store, FakeExtractor(), max_per_sign=4, log=lambda *_: None)
    assert {k: stats[k] for k in ("signs", "samples", "skipped_videos", "already_imported")} == {
        "signs": 3, "samples": 4 + 3 + 2, "skipped_videos": 1, "already_imported": 0}
    assert stats["categories"]["Adjectives"] == {"signs": 1, "samples": 3, "skipped": 1}
    v = {x["label"]: x for x in store.vocab()}
    assert v["Loud"]["pos"] == "adj" and v["Loud"]["kind"] == "word"
    counts = store.counts()
    assert counts["w_teacher"] == 4 and counts["w_you"] == 2                                               # merged into the existing sign
    assert counts[v["Loud"]["id"]] == 3
    # imported samples go through the same feature pipeline as live ones
    _, _, frames = next(store.iter_samples())
    assert frames_to_vector(frames).shape[0] == vector_length()


class FakeImageExtractor:
    """One hand photo -> IMAGE_REPEAT identical frames, like MediaPipeExtractor.image_frames."""

    def frames(self, path):
        import zlib

        rng = np.random.default_rng(zlib.crc32((path.parent.name + path.stem).encode()))
        spec = dict(make_sign_specs(4)[0], hand="r", two_hands=False)
        one = next(f for f in make_sample(spec, rng, n_idle=(0, 1)) if f.get("r"))     # a frame with a visible hand
        return [dict(one) for _ in range(iv.IMAGE_REPEAT)]


def test_import_letter_and_digit_photos(tmp_path):
    root = tmp_path / "letters"
    for lab in ["A", "B", "3", "Z"]:
        d = root / lab
        d.mkdir(parents=True)
        for i in range(4):
            (d / f"img{i}.jpg").write_bytes(b"x")
    store = Store(tmp_path / "data")
    stats = iv.run(root, store, FakeImageExtractor(), max_per_sign=3, log=lambda *_: None)
    assert stats["samples"] == 12 and stats["signs"] == 4
    v = {x["label"]: x for x in store.vocab()}
    assert v["A"]["kind"] == "letter" and v["A"]["id"] == "letter_a"       # alphabet pack added, not duplicated words
    assert v["3"]["kind"] == "digit" and store.counts()["3"] == 3          # merged into the built-in digit
    assert store.counts()["letter_z"] == 3
    _, _, frames = next(store.iter_samples())
    assert frames_to_vector(frames).shape[0] == vector_length()


def test_import_folder_api(tmp_path):
    import time
    from fastapi.testclient import TestClient
    from backend.app import create_app

    root = tmp_path / "my data set"                                                  # Windows path with spaces
    for sign, n in [("1. teacher", 4), ("2. loud", 3)]:
        d = root / "Cat" / sign
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"v{i}.mp4").write_bytes(b"x")
    app = create_app(tmp_path / "data")
    c = TestClient(app)
    app.state.importer.extractor_factory = FakeExtractor

    assert c.post("/api/import-folder", json={"path": str(tmp_path / "nope")}).status_code == 400
    (tmp_path / "empty").mkdir()
    assert c.post("/api/import-folder", json={"path": str(tmp_path / "empty")}).status_code == 400
    (tmp_path / "Greetings_1of2.zip").write_bytes(b"PK")
    r = c.post("/api/import-folder", json={"path": str(tmp_path / "Greetings_1of2.zip")})
    assert r.status_code == 400 and "Unzip it first" in r.json()["detail"]                 # not "does not exist"
    flat = tmp_path / "flat"                                                         # clips without sign folders
    flat.mkdir()
    (flat / "MVI_0001.MOV").write_bytes(b"x")
    r = c.post("/api/import-folder", json={"path": str(flat)})
    assert r.status_code == 400 and "own folder" in r.json()["detail"]

    def wait():
        for _ in range(200):
            st = c.get("/api/import-folder/status").json()
            if not st["running"]:
                return st
            time.sleep(0.05)
        raise AssertionError("import never finished")

    assert c.post("/api/import-folder", json={"path": str(root), "dry_run": True}).status_code == 200
    st = wait()
    assert st["error"] is None and st["result"]["dry_run"] and st["result"]["signs"] == 2
    n_before = len(c.get("/api/vocab").json())

    assert c.post("/api/import-folder", json={"path": f'"{root}"', "max_per_sign": 4}).status_code == 200
    st = wait()
    assert st["error"] is None and st["result"]["samples"] == 7 and st["done"] == st["total"] == 2
    assert len(c.get("/api/vocab").json()) == n_before + 2
    # the same folder again (single quotes this time): nothing is duplicated
    assert c.post("/api/import-folder", json={"path": f"'{root}'", "max_per_sign": 4}).status_code == 200
    st = wait()
    assert st["error"] is None and st["result"]["samples"] == 0 and st["result"]["already_imported"] == 7
    assert sum(v["samples"] for v in c.get("/api/vocab").json()) == 7


def test_import_folder_reports_missing_libs(tmp_path):
    import time
    from fastapi.testclient import TestClient
    from backend.app import create_app

    d = tmp_path / "ds" / "Hello"
    d.mkdir(parents=True)
    (d / "a.mp4").write_bytes(b"x")
    app = create_app(tmp_path / "data")

    def boom():
        raise ImportError("no cv2", name="cv2")

    app.state.importer.extractor_factory = boom
    c = TestClient(app)
    assert c.post("/api/import-folder", json={"path": str(tmp_path / "ds")}).status_code == 200
    for _ in range(100):
        st = c.get("/api/import-folder/status").json()
        if not st["running"]:
            break
        time.sleep(0.05)
    assert "requirements-import.txt" in st["error"]


def _clips(root, rel, n, prefix="v"):
    d = root.joinpath(*rel.split("/"))
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (d / f"{prefix}{i}.mp4").write_bytes(b"x" * (i + 1))


def test_reimport_does_not_duplicate_and_tops_up(tmp_path):
    root = tmp_path / "ds"
    _clips(root, "Greetings/48. Hello", 6)
    store = Store(tmp_path / "data")
    quiet = lambda *_: None  # noqa: E731
    first = iv.run(root, store, FakeExtractor(), max_per_sign=3, log=quiet)
    sid = next(v["id"] for v in store.vocab() if v["label"] == "Hello")
    assert first["samples"] == 3 and store.counts()[sid] == 3
    again = iv.run(root, store, FakeExtractor(), max_per_sign=3, log=quiet)
    assert again["samples"] == 0 and again["already_imported"] == 3 and store.counts()[sid] == 3
    more = iv.run(root, store, FakeExtractor(), max_per_sign=5, log=quiet)       # tops up with unused clips
    assert more["samples"] == 2 and store.counts()[sid] == 5
    assert len(store.imported_sources(sid)) == 5
    assert [v["label"] for v in store.vocab()].count("Hello") == 1


def test_bad_clip_is_replaced_by_a_spare(tmp_path):
    root = tmp_path / "ds"
    _clips(root, "Greetings/1. Hello", 4)
    _clips(root, "Greetings/1. Hello", 2, prefix="bad")
    stats = iv.run(root, Store(tmp_path / "data"), FakeExtractor(), max_per_sign=5, log=lambda *_: None)
    assert stats["samples"] == 4 and stats["skipped_videos"] == 2                  # every good clip used


def test_pronoun_i_and_letter_i_stay_separate(tmp_path):
    words, letters = tmp_path / "include", tmp_path / "letters"
    _clips(words, "Pronouns/40. I", 3)
    for lab in ("I", "a"):                                                          # lower-case folder too
        d = letters / lab
        d.mkdir(parents=True)
        for i in range(3):
            (d / f"img{i}.jpg").write_bytes(b"x" * (i + 1))
    store = Store(tmp_path / "data")
    iv.run(words, store, FakeExtractor(), log=lambda *_: None)
    iv.run(letters, store, FakeImageExtractor(), log=lambda *_: None)
    counts, v = store.counts(), {x["id"]: x for x in store.vocab()}
    assert counts["w_i"] == 3 and v["w_i"]["pos"] == "pron"                         # the classroom pack's word "I"
    assert counts["letter_i"] == 3 and counts["letter_a"] == 3
    assert [x["label"] for x in store.vocab()].count("I") == 2                      # one letter, one word


def test_imported_signs_reuse_pack_entries(tmp_path):
    root = tmp_path / "ds"
    _clips(root, "Days_and_Time/66. Sunday", 3)
    _clips(root, "Greetings/53. Good evening", 3)
    store = Store(tmp_path / "data")
    iv.run(root, store, FakeExtractor(), log=lambda *_: None)
    assert store.counts()["w_sunday"] == 3                                          # days_time pack's own id
    from backend.store import starter_packs

    for name in starter_packs():                                                    # incl. the dictionary packs
        store.add_pack(name)
    labels = [x["label"].lower() for x in store.vocab() if x["kind"] != "letter"]
    assert labels.count("sunday") == 1 and labels.count("good evening") == 1 and labels.count("thank you") == 1


def test_split_folders_are_not_signs(tmp_path):
    root = tmp_path / "letters"
    for rel in ("train/A", "test/A", "train/B"):
        d = root.joinpath(*rel.split("/"))
        d.mkdir(parents=True)
        (d / f"{rel.replace('/', '_')}.jpg").write_bytes(b"x")
    (root / "train" / "stray.jpg").write_bytes(b"x")                                # not inside a sign folder
    g = iv.find_videos(root)
    assert set(g) == {("A", None), ("B", None)} and len(g[("A", None)]) == 2       # train + test merged


def test_merge_parts(tmp_path):
    import zipfile
    import merge_parts

    z = tmp_path / "Greetings_1of2.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Greetings/48. Hello/a.MOV", b"aaa")
        f.writestr("Greetings/49. How are you/b.MOV", b"bb")
        f.writestr("../evil/x.MOV", b"x")                                           # path traversal: ignored
    part2 = tmp_path / "Greetings_2of2" / "Greetings" / "48. Hello"
    part2.mkdir(parents=True)
    (part2 / "a.MOV").write_bytes(b"aaa")                                           # same clip in both parts
    (part2.parent / "48. Hello" / "c.MOV").write_bytes(b"c")
    (tmp_path / "Greetings_2of2" / "Greetings" / "49. How are you").mkdir()
    (tmp_path / "Greetings_2of2" / "Greetings" / "49. How are you" / "b.MOV").write_bytes(b"different")
    out = tmp_path / "merged"
    s = merge_parts.merge(out, [z, tmp_path / "Greetings_2of2"], log=lambda *_: None)
    assert s == {"files": 4, "duplicates": 1, "renamed": 1}
    assert sorted(p.name for p in (out / "Greetings" / "48. Hello").iterdir()) == ["a.MOV", "c.MOV"]
    assert sorted(p.name for p in (out / "Greetings" / "49. How are you").iterdir()) == ["b.MOV", "b__2.MOV"]
    assert not (tmp_path / "evil").exists()
    assert (part2 / "a.MOV").read_bytes() == b"aaa"                                 # originals untouched
    flat = merge_parts.merge(tmp_path / "flat", [z], strip=1, log=lambda *_: None)
    assert flat["files"] == 2 and (tmp_path / "flat" / "48. Hello" / "a.MOV").exists()


def test_import_workers_can_be_capped(monkeypatch):
    monkeypatch.setenv("ISL_IMPORT_WORKERS", "1")
    assert iv.default_workers() == 1
    monkeypatch.setenv("ISL_IMPORT_WORKERS", "nonsense")
    assert 1 <= iv.default_workers() <= 6
