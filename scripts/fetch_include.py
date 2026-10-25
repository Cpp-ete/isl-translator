"""Download every INCLUDE category from Zenodo and import it, one category at a time.

    python scripts/fetch_include.py                                  # all 15 categories
    python scripts/fetch_include.py --categories Adjectives Colours  # some of them
    python scripts/fetch_include.py --local "%USERPROFILE%\\Downloads"  # reuse zips already downloaded there

For each category: download its zip parts (resumable, MD5-checked against Zenodo), merge them into one
folder, extract landmarks with scripts/import_videos.py (up to --max-per-sign clips per sign), then delete the
merged videos and the zips this script downloaded. Only landmarks are kept, so the whole dataset (about 57 GB)
never has to be on disk at once. Finished categories are recorded in <work>/done.json and skipped on a rerun.
Afterwards press "Train model" in the app (or run scripts/evaluate.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RECORD = "https://zenodo.org/api/records/4010759"
PART = re.compile(r"^(?P<cat>.+)_(?P<i>\d+)of(?P<n>\d+)\.zip$")


def list_parts() -> dict[str, list[dict]]:
    """{category: [file entries from the Zenodo API, in part order]}"""
    with urllib.request.urlopen(RECORD, timeout=60) as r:  # nosec B310 - constant https URL
        files = json.load(r)["files"]
    cats: dict[str, list[dict]] = {}
    for f in files:
        m = PART.match(f["key"])
        if m:
            cats.setdefault(m["cat"], []).append({**f, "i": int(m["i"])})
    return {c: sorted(v, key=lambda f: f["i"]) for c, v in sorted(cats.items())}


def md5_of(path: Path) -> str:
    # Zenodo publishes MD5 checksums: this detects corrupted downloads, it is not a security check
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(entry: dict, dest: Path, log=print, retries: int = 20) -> None:
    """Resumable download (HTTP Range) of one Zenodo file, checked against its MD5."""
    url, size, want = entry["links"]["self"], entry["size"], entry["checksum"].split(":", 1)[1]
    if not url.startswith("https://"):        # the URL comes from the Zenodo API response
        raise ValueError(f"refusing non-https download URL {url!r}")
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as out:  # nosec B310
                    if have and r.status != 206:              # server ignored the range: start again
                        out.truncate(0); have = 0
                    start, t0, last = have, time.time(), time.time()
                    while chunk := r.read(1 << 20):
                        out.write(chunk); have += len(chunk)
                        if time.time() - last > 30:
                            last = time.time()
                            rate = (have - start) / max(1.0, last - t0) / 1e6
                            log(f"    {entry['key']}: {have / size:5.1%} of {size / 1e9:.2f} GB, {rate:.1f} MB/s")
            except OSError as e:
                log(f"    {entry['key']}: connection dropped ({e}); retry {attempt + 1}/{retries}")
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
        if part.stat().st_size >= size:
            got = md5_of(part)
            if got == want:
                part.replace(dest)
                return
            log(f"    {entry['key']}: MD5 mismatch, downloading again")
            part.unlink()
    raise SystemExit(f"could not download {entry['key']} after {retries} attempts")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "Downloads" / "include_work",
                    help="scratch folder for zips and merged videos (default: ~/Downloads/include_work)")
    ap.add_argument("--local", type=Path, action="append", default=[],
                    help="folder with zips already downloaded (used in place, never deleted); repeatable")
    ap.add_argument("--categories", nargs="*", help="category names, e.g. Adjectives People (default: all)")
    ap.add_argument("--max-per-sign", type=int, default=12)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--keep-zips", action="store_true", help="do not delete zips this script downloaded")
    a = ap.parse_args()

    import import_videos
    from merge_parts import merge
    from backend.store import Store

    a.work.mkdir(parents=True, exist_ok=True)
    done_file = a.work / "done.json"
    done = json.loads(done_file.read_text()) if done_file.exists() else {}
    cats = list_parts()
    wanted = [c for c in cats if not a.categories or c.lower() in {x.lower() for x in a.categories}]
    store = Store(a.data_dir)
    extractor = import_videos.make_extractor(ROOT / "frontend" / "models", a.workers)
    try:
        for n, cat in enumerate(wanted, 1):
            if cat in done:
                print(f"[{n}/{len(wanted)}] {cat}: already imported ({done[cat]['samples']} samples), skipped")
                continue
            print(f"[{n}/{len(wanted)}] {cat}: {len(cats[cat])} parts")
            zips, ours = [], []
            for entry in cats[cat]:
                local = next((d / entry["key"] for d in a.local if (d / entry["key"]).exists()
                              and (d / entry["key"]).stat().st_size == entry["size"]), None)
                if local is None:
                    local = a.work / entry["key"]
                    if not local.exists():
                        print(f"  downloading {entry['key']} ({entry['size'] / 1e9:.2f} GB)")
                        download(entry, local)
                    ours.append(local)
                zips.append(local)
            merged = a.work / f"merged_{cat}"
            shutil.rmtree(merged, ignore_errors=True)
            merge(merged, zips, log=lambda m: print("  " + m))
            t0 = time.time()
            s = import_videos.run(merged, store, extractor, a.max_per_sign, dataset="include",
                                  log=lambda m: print("  " + m))
            print(f"  {cat}: +{s['samples']} samples for {s['signs']} signs ({s['new_signs']} new), "
                  f"{s['skipped_videos']} clips skipped, {time.time() - t0:.0f}s")
            done[cat] = {"samples": s["samples"], "signs": s["signs"], "new_signs": s["new_signs"],
                         "skipped": s["skipped_videos"], "already": s["already_imported"]}
            done_file.write_text(json.dumps(done, indent=1))
            shutil.rmtree(merged, ignore_errors=True)
            if not a.keep_zips:
                for z in ours:
                    z.unlink(missing_ok=True)
    finally:
        if hasattr(extractor, "close"):
            extractor.close()
    total = sum(d["samples"] for d in done.values())
    print(f"\nDone: {len(done)} categories, {total} samples added. Now press 'Train model' in the app.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
