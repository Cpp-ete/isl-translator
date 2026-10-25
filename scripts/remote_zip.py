"""Read members of a remote .zip over HTTP Range requests, without downloading the whole archive.

INCLUDE is published on Zenodo as zips of 1-2 GB each; the app only needs a dozen clips per sign, so
``scripts/fetch_include_subset.py`` lists each archive's central directory and fetches just those clips.
"""
from __future__ import annotations

import http.client
import io
import shutil
import struct
import subprocess  # nosec B404 - curl with a fixed argument list, see _curl
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor


def _https(url: str) -> str:
    if not url.startswith("https://"):      # never file:// or other schemes from a manipulated index
        raise ValueError(f"only https:// URLs are fetched, not {url[:40]!r}")
    return url


def _get(url: str, start: int, end: int, retries: int = 8) -> bytes:
    _https(url)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310 - scheme checked by _https
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except (OSError, http.client.HTTPException):   # dropped connection, short read
            pass
        time.sleep(min(30, 2 * (attempt + 1)))
    raise OSError(f"range {start}-{end} of {url} failed after {retries} attempts")


def get_range(url: str, start: int, end: int, chunk: int = 2 << 20, workers: int = 8) -> bytes:
    """Bytes [start, end] (inclusive), fetched as parallel chunks."""
    spans = [(s, min(end, s + chunk - 1)) for s in range(start, end + 1, chunk)]
    if len(spans) == 1:
        return _get(url, *spans[0])
    with ThreadPoolExecutor(min(workers, len(spans))) as ex:
        return b"".join(ex.map(lambda sp: _get(url, *sp), spans))


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP; reads are cached in blocks so zipfile's small reads stay cheap."""

    def __init__(self, url: str, size: int, block: int = 1 << 16):
        self.url, self.size, self.block, self.pos, self._cache = url, size, block, 0, {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def prefetch(self, start: int, end: int) -> None:
        """Load [start, end) into the cache with parallel requests (used before reading a big member)."""
        b0, b1 = start // self.block, (min(end, self.size) - 1) // self.block
        need = [b for b in range(b0, b1 + 1) if b not in self._cache]
        if not need:
            return
        lo, hi = need[0] * self.block, min(self.size, (need[-1] + 1) * self.block) - 1
        data = get_range(self.url, lo, hi)
        for b in range(need[0], need[-1] + 1):
            self._cache[b] = data[(b - need[0]) * self.block:(b - need[0] + 1) * self.block]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if not n:
            return b""
        self.prefetch(self.pos, self.pos + n)
        out = bytearray()
        p = self.pos
        while len(out) < n:
            b, o = divmod(p, self.block)
            piece = self._cache[b][o:o + n - len(out)]
            out += piece; p += len(piece)
        self.pos = p
        return bytes(out)

    def drop_cache(self) -> None:
        self._cache.clear()


def open_remote_zip(url: str, size: int) -> tuple[zipfile.ZipFile, RemoteFile]:
    f = RemoteFile(url, size)
    f.prefetch(max(0, size - (256 << 10)), size)   # central directory lives at the end
    return zipfile.ZipFile(f), f


def extract_member(zf: zipfile.ZipFile, f: RemoteFile, info: zipfile.ZipInfo, dest) -> None:
    """Fetch one member with parallel ranges and write it to ``dest``."""
    start = info.header_offset
    f.prefetch(start, start + 30 + len(info.filename.encode()) + len(info.extra) + info.compress_size + 1024)
    with zf.open(info) as src, open(dest, "wb") as out:
        while chunk := src.read(1 << 20):
            out.write(chunk)
    f.drop_cache()


# ---- faster path: curl ------------------------------------------------------------------------------
# On slow links Zenodo gives each connection only a few dozen KB/s, so throughput comes from many parallel
# range requests; curl processes reach that much better than urllib threads.
def _curl(url: str, start: int, end: int, retries: int = 8) -> bytes:
    _https(url)
    for attempt in range(retries):
        # nosec B603 B607: fixed argument list (no shell), https URL checked above
        r = subprocess.run(["curl", "-sfL", "--max-time", "300", "-r", f"{start}-{end}", url],
                           capture_output=True)
        if r.returncode == 0 and len(r.stdout) == end - start + 1:
            return r.stdout
        time.sleep(min(30, 2 * (attempt + 1)))
    raise OSError(f"curl range {start}-{end} of {url} failed after {retries} attempts")


def curl_member(url: str, info: zipfile.ZipInfo, dest, chunk: int = 1 << 20, conns: int = 8) -> None:
    """Download one zip member with ``conns`` parallel curl range requests and write it, decompressed, to dest."""
    head = _curl(url, info.header_offset, info.header_offset + 29)
    if head[:4] != b"PK\x03\x04":
        raise OSError(f"no local header for {info.filename}")
    n, m = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + n + m
    end = start + info.compress_size - 1
    spans = [(s, min(end, s + chunk - 1)) for s in range(start, end + 1, chunk)]
    with ThreadPoolExecutor(conns) as ex:
        data = b"".join(ex.map(lambda sp: _curl(url, *sp), spans))
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(data)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise OSError(f"unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(data) != info.CRC:
        raise OSError(f"CRC mismatch for {info.filename}")
    with open(dest, "wb") as out:
        out.write(data)


def have_curl() -> bool:
    return shutil.which("curl") is not None
