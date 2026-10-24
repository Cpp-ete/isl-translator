"""Licence audit (fails on untagged samples) and the data card generator."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.people import CONSENT_VERSION, People  # noqa: E402
from backend.store import Store  # noqa: E402


def _run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], capture_output=True, text=True)


def _data(tmp_path):
    store = Store(tmp_path / "data")
    store.add_pack("alphabet")
    store.add_sample("letter_a", [{"r": [0.0] * 63}], source="dataset:kaggle-isl-letters", file="A/1.jpg:5")
    store.add_sample("1", [{"r": [0.0] * 63}], source="dataset:include")
    signer = People(store.dir).add_signer(True, CONSENT_VERSION, "30-44", "left")["id"]
    store.add_sample("1", [{"r": [0.0] * 63}], signer=signer, source="recording:session")
    return store


def test_audit_passes_when_every_sample_is_tagged(tmp_path):
    _data(tmp_path)
    r = _run("licence_audit.py", "--data-dir", str(tmp_path / "data"))
    assert r.returncode == 0, r.stdout
    assert "CC BY 4.0" in r.stdout and "WARNING: unknown licence for dataset:kaggle-isl-letters" in r.stdout
    assert _run("licence_audit.py", "--data-dir", str(tmp_path / "data"), "--strict").returncode == 1


def test_audit_fails_on_untagged_sample(tmp_path):
    store = _data(tmp_path)
    d = store.samples_dir / "2"
    d.mkdir()
    (d / "5_abcdef.json").write_text("[]")                     # written without provenance
    r = _run("licence_audit.py", "--data-dir", str(tmp_path / "data"))
    assert r.returncode == 1 and "1 samples have no source tag" in r.stdout and "2/5_abcdef" in r.stdout


def test_data_card(tmp_path):
    _data(tmp_path)
    out = tmp_path / "DATA_CARD.md"
    assert _run("data_card.py", "--data-dir", str(tmp_path / "data"), "--out", str(out)).returncode == 0
    card = out.read_text(encoding="utf-8")
    assert "Total: **3 samples** for **2 signs**" in card
    assert "| CC BY 4.0 |" in card and "unknown - check before commercial use" in card
    assert "Consented pseudonymous signers (recording sessions): **1**" in card and "dominant hand left: 1" in card
    assert "No recordings for digit(s) 0, 2, 3" in card
