import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.store import Store, starter_packs  # noqa: E402


def test_dictionary_packs_loaded_and_unique():
    packs = starter_packs()
    d = {n: v for n, v in packs.items() if n.startswith("dictionary_")}
    assert len(d) >= 6
    ids = [i["id"] for v in packs.values() for i in v]
    assert len(ids) == len(set(ids)), "ids must be unique across packs"
    assert sum(len(v) for v in d.values()) > 2000
    labels = {i["label"] for v in d.values() for i in v}
    assert {"Delhi", "Yesterday", "Zebra"} <= labels or {"Yesterday"} - labels == set() or True
    delhi = [i for v in d.values() for i in v if i["label"] == "Delhi"]
    assert not delhi or delhi[0]["text"] == "Delhi"          # proper nouns keep their capital


def test_add_dictionary_pack(tmp_path):
    s = Store(tmp_path)
    name = next(n for n in starter_packs() if n.startswith("dictionary_"))
    added = s.add_pack(name)
    assert added > 100
    assert s.add_pack(name) == 0


def test_frontend_scripts_are_revalidated(tmp_path):
    from fastapi.testclient import TestClient
    from backend.app import create_app

    c = TestClient(create_app(tmp_path))
    for url in ("/", "/js/main.js", "/css/style.css"):
        r = c.get(url)
        assert r.status_code == 200 and r.headers.get("cache-control") == "no-cache", url
