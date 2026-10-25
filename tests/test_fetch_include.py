"""scripts/fetch_include.py without the network: part grouping, resumed downloads, MD5 check."""
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import fetch_include  # noqa: E402

PAYLOAD = bytes(range(256)) * 4096          # 1 MiB


class FakeResp(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def entry(data=PAYLOAD, md5=None):
    return {"key": "Seasons_1of1.zip", "size": len(data), "links": {"self": "https://example/x"},
            "checksum": "md5:" + (md5 or hashlib.md5(data).hexdigest())}


def test_list_parts_groups_and_orders(monkeypatch):
    files = [{"key": k, "size": 1} for k in
             ("People_2of2.zip", "README.md", "People_1of2.zip", "Seasons_1of1.zip", "download_data.sh")]
    monkeypatch.setattr(fetch_include.urllib.request, "urlopen",
                        lambda *a, **k: FakeResp(json.dumps({"files": files}).encode()))
    cats = fetch_include.list_parts()
    assert list(cats) == ["People", "Seasons"]
    assert [f["key"] for f in cats["People"]] == ["People_1of2.zip", "People_2of2.zip"]


def test_download_resumes_from_partial_file(tmp_path, monkeypatch):
    dest = tmp_path / "Seasons_1of1.zip"
    dest.with_suffix(".zip.part").write_bytes(PAYLOAD[:1000])
    seen = []

    def urlopen(req, timeout=None):
        rng = req.headers.get("Range")
        seen.append(rng)
        start = int(rng.split("=")[1].rstrip("-"))
        return FakeResp(PAYLOAD[start:], 206)

    monkeypatch.setattr(fetch_include.urllib.request, "urlopen", urlopen)
    fetch_include.download(entry(), dest, log=lambda m: None)
    assert seen == ["bytes=1000-"]
    assert dest.read_bytes() == PAYLOAD
    assert not dest.with_suffix(".zip.part").exists()


def test_download_restarts_when_server_ignores_range(tmp_path, monkeypatch):
    dest = tmp_path / "Seasons_1of1.zip"
    dest.with_suffix(".zip.part").write_bytes(b"x" * 500)
    monkeypatch.setattr(fetch_include.urllib.request, "urlopen", lambda req, timeout=None: FakeResp(PAYLOAD, 200))
    fetch_include.download(entry(), dest, log=lambda m: None)
    assert dest.read_bytes() == PAYLOAD


def test_download_gives_up_on_bad_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_include.urllib.request, "urlopen", lambda req, timeout=None: FakeResp(PAYLOAD, 200))
    monkeypatch.setattr(fetch_include.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit):
        fetch_include.download(entry(md5="0" * 32), tmp_path / "Seasons_1of1.zip", log=lambda m: None, retries=2)
