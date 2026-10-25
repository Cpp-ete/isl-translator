"""Import chosen INCLUDE signs without downloading whole category zips.

    python scripts/fetch_include_subset.py                       # the default sentence vocabulary (WORDS below)
    python scripts/fetch_include_subset.py --signs Happy Doctor  # just these signs
    python scripts/fetch_include_subset.py --list                # every sign in INCLUDE, by category

INCLUDE (https://zenodo.org/records/4010759, CC BY 4.0) is about 57 GB of 1-2 GB zips, but the app only needs
a few clips per sign. This script reads each zip's central directory over HTTP Range requests
(scripts/remote_zip.py), downloads only ``--per-sign`` clips per wanted sign (spread over the recording
sessions, so different signers/days are mixed), extracts landmarks with scripts/import_videos.py and deletes the
videos. Signs already imported are topped up, never duplicated. Progress is kept in <work>/subset_done.json.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from remote_zip import RemoteFile, curl_member, extract_member, have_curl, open_remote_zip  # noqa: E402

RECORD = "https://zenodo.org/api/records/4010759"
VIDEO = re.compile(r"\.(mov|mp4|avi)$", re.I)

# Signs that let the translator build everyday sentences ("My mother is a doctor.", "The bus is slow.",
# "Is the shop expensive?"), grouped by INCLUDE category. Names are matched case-insensitively against the
# INCLUDE folder names without their number ("83. big large" -> "big large").
WORDS = {
    "Adjectives": ["loud", "quiet", "happy", "sad", "beautiful", "deaf", "blind", "rich", "poor", "expensive",
                   "cheap", "strong", "weak", "clean", "dirty", "heavy", "long", "short", "tall", "big large",
                   "small little", "slow", "fast", "hot", "cold", "new", "old", "young", "good", "bad", "sick",
                   "healthy", "nice"],
    "People": ["son", "daughter", "mother", "father", "brother", "sister", "friend", "man", "woman", "boy",
               "girl", "child", "baby", "husband", "wife", "parent", "family", "grandfather", "grandmother",
               "neighbour"],
    "Places": ["school", "hospital", "house", "office", "bank", "market", "store or shop", "restaurant",
               "library", "court", "temple", "train station", "university", "park", "city", "street or road",
               "india"],
    "Jobs": ["teacher", "student", "lawyer", "doctor", "patient", "police", "manager", "waiter", "soldier",
             "actor", "reporter"],
    "Home": ["table", "chair", "bed", "door", "window", "kitchen", "book", "pen", "key", "bag", "paper",
             "telephone", "gift"],
    "Means_of_Transportation": ["bus", "car", "train", "bicycle", "plane", "boat", "truck", "train ticket"],
    "Electronics": ["cell phone", "computer", "laptop", "television", "camera", "clock"],
    "Animals": ["dog", "cat", "bird", "cow", "fish", "horse"],
    "Colours": ["red", "green", "blue", "yellow", "black", "white"],
    "Clothes": ["shirt", "shoes", "dress"],
    "Society": ["money", "medicine", "marriage", "price", "newspaper", "sport", "god", "peace"],
    "Seasons": ["summer", "winter"],
}


# INCLUDE folder names that are not good English words for the translator: label -> (new label, text, pos)
TIDY = {"big large": ("Big", "big", "adj"), "small little": ("Small", "small", "adj"),
        "store or shop": ("Shop", "shop", "noun"), "street or road": ("Road", "road", "noun"),
        "cell phone": ("Phone", "phone", "noun"), "train ticket": ("Train ticket", "train ticket", "noun"),
        "india": ("India", "India", "noun"), "god": ("God", "God", "noun")}


def tidy_labels(store) -> int:
    """Give compound INCLUDE labels ("Big large") a single English word; returns how many changed."""
    n = 0
    for v in store.vocab():
        want = TIDY.get(v["label"].strip().lower())
        if want and v.get("kind") == "word" and (v["label"], v["text"], v.get("pos")) != want:
            store.update_sign(v["id"], want[0], None, want[1], pos=want[2])
            n += 1
    return n


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"^\s*\d+\s*[.)_-]\s*", "", name)).strip().lower()


def list_include(cache: Path | None = None, log=print) -> dict:
    """{zip key: {"url", "size", "signs": {folder: [[member, size], ...]}}}; cached in ``cache``."""
    index = json.loads(cache.read_text()) if cache and cache.exists() else {}
    with urllib.request.urlopen(RECORD, timeout=60) as r:  # nosec B310 - constant https URL
        files = [f for f in json.load(r)["files"] if f["key"].endswith(".zip")]
    for f in sorted(files, key=lambda f: f["key"]):
        if f["key"] in index:
            continue
        zf, _ = open_remote_zip(f["links"]["self"], f["size"])
        signs: dict[str, list] = {}
        for info in zf.infolist():
            parts = info.filename.split("/")
            if not info.is_dir() and VIDEO.search(info.filename) and len(parts) >= 2:
                signs.setdefault(parts[-2], []).append([info.filename, info.compress_size])
        index[f["key"]] = {"url": f["links"]["self"], "size": f["size"], "signs": signs}
        log(f"  listed {f['key']}: {len(signs)} signs")
        if cache:
            cache.write_text(json.dumps(index))
    return index


def category_of(key: str) -> str:
    return re.sub(r"_\d+of\d+\.zip$", "", key)


def plan(index: dict, wanted: dict[str, list[str]] | list[str], per_sign: int) -> list[dict]:
    """Clips to fetch: [{"zip", "url", "size", "member", "category", "sign"}], ``per_sign`` per sign."""
    flat = None if isinstance(wanted, dict) else {norm(w) for w in wanted}
    by_sign: dict[tuple[str, str], list[dict]] = {}
    for key, z in index.items():
        cat = category_of(key)
        want = flat if flat is not None else {norm(w) for w in wanted.get(cat, [])}
        for folder, members in z["signs"].items():
            if norm(folder) in want:
                for name, _size in members:
                    by_sign.setdefault((cat, folder), []).append(
                        {"zip": key, "url": z["url"], "size": z["size"], "member": name, "category": cat,
                         "sign": folder})
    out = []
    for (_cat, _folder), clips in sorted(by_sign.items()):
        clips.sort(key=lambda c: c["member"])
        if len(clips) <= per_sign:
            out += clips
        else:   # spread evenly: INCLUDE files are numbered by recording session
            step = len(clips) / per_sign
            out += [clips[int(i * step)] for i in range(per_sign)]
    return out


def download(clips: list[dict], dest: Path, workers: int = 6, log=print) -> list[Path]:
    """Fetch the clips into dest/<category>/<sign>/<file>; returns the local paths that worked."""
    zips: dict[str, tuple] = {}
    lock = threading.Lock()

    def one(c):
        out = dest / c["category"] / c["sign"] / Path(c["member"]).name
        if out.exists() and out.stat().st_size > 0:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with lock:
                    if c["zip"] not in zips:
                        zips[c["zip"]] = open_remote_zip(c["url"], c["size"])
                tmp = out.with_suffix(out.suffix + ".part")
                if have_curl():
                    curl_member(c["url"], zips[c["zip"]][0].getinfo(c["member"]), tmp)
                else:
                    # each thread gets its own file object (the block cache is not thread-safe), seeded with
                    # the central directory already read once
                    f = RemoteFile(c["url"], c["size"])
                    f._cache = dict(zips[c["zip"]][1]._cache)
                    local_zf = zipfile.ZipFile(f)
                    extract_member(local_zf, f, local_zf.getinfo(c["member"]), tmp)
                tmp.replace(out)
                return out
            except Exception as e:   # noqa: BLE001 - network errors of every kind: retry, then give up
                log(f"    retry {attempt + 1}/3 {c['member']}: {e}")
                time.sleep(5 * (attempt + 1))
        return None

    got: list[Path] = []
    t0, done_bytes = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        for n, p in enumerate(ex.map(one, clips), 1):
            if p is not None:
                got.append(p)
                done_bytes += p.stat().st_size
            if n % 5 == 0 or n == len(clips):
                log(f"    downloaded {n}/{len(clips)} clips, {done_bytes / 1e6:.0f} MB, "
                    f"{done_bytes / 1e6 / max(1.0, time.time() - t0):.2f} MB/s")
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "Downloads" / "include_work")
    ap.add_argument("--signs", nargs="*", help="sign names (default: the WORDS list in this script)")
    ap.add_argument("--categories", nargs="*", help="only these categories of WORDS, e.g. People Places")
    ap.add_argument("--per-sign", type=int, default=6)
    ap.add_argument("--download-workers", type=int, default=12)
    ap.add_argument("--workers", type=int, default=None, help="landmark extraction processes")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--list", action="store_true", help="print every INCLUDE sign by category and stop")
    ap.add_argument("--keep-videos", action="store_true")
    ap.add_argument("--tidy-only", action="store_true", help="only fix compound INCLUDE labels and stop")
    a = ap.parse_args()

    a.work.mkdir(parents=True, exist_ok=True)
    if a.tidy_only:
        from backend.store import Store
        print(f"Tidied {tidy_labels(Store(a.data_dir))} labels.")
        return 0
    print("Reading the INCLUDE archive directories (cached after the first run)...")
    index = list_include(a.work / "include_index.json")
    if a.list:
        cats: dict[str, list[str]] = {}
        for key, z in index.items():
            cats.setdefault(category_of(key), []).extend(norm(s) for s in z["signs"])
        for c, s in sorted(cats.items()):
            print(f"{c} ({len(s)}): {', '.join(sorted(set(s)))}")
        return 0

    wanted = a.signs or {c: w for c, w in WORDS.items() if not a.categories or c in a.categories}
    clips = plan(index, wanted, a.per_sign)
    signs = sorted({(c["category"], norm(c["sign"])) for c in clips})
    print(f"{len(signs)} signs, {len(clips)} clips to fetch")
    missing = sorted({norm(w) for ws in (wanted.values() if isinstance(wanted, dict) else [wanted]) for w in ws}
                     - {s for _, s in signs})
    if missing:
        print(f"not found in INCLUDE (skipped): {', '.join(missing)}")

    import import_videos
    from backend.store import Store

    store = Store(a.data_dir)
    extractor = import_videos.make_extractor(ROOT / "frontend" / "models", a.workers)
    done_file = a.work / "subset_done.json"
    done = json.loads(done_file.read_text()) if done_file.exists() else {}
    order = list(WORDS) if isinstance(wanted, dict) else []   # most useful categories first
    cats = sorted({c["category"] for c in clips}, key=lambda c: (order.index(c) if c in order else 99, c))

    def import_category(cat: str, dest: Path, todo: list[dict]) -> None:
        t0 = time.time()
        s = import_videos.run(dest, store, extractor, a.per_sign, dataset="include",
                              log=lambda m: print("  " + m, flush=True))
        print(f"[{cat}] +{s['samples']} samples for {s['signs']} signs ({s['new_signs']} new), "
              f"{s['skipped_videos']} skipped, {time.time() - t0:.0f}s", flush=True)
        for c in todo:
            done[c["member"]] = cat
        done_file.write_text(json.dumps(done, indent=1))
        if not a.keep_videos:
            shutil.rmtree(dest, ignore_errors=True)

    # landmark extraction of one category runs while the next one downloads
    importer = ThreadPoolExecutor(1)
    pending = []
    try:
        for cat in cats:
            todo = [c for c in clips if c["category"] == cat and c["member"] not in done]
            if not todo:
                continue
            dest = a.work / "subset" / cat        # dest/<category>/<sign>/<clip>: the importer reads the
            print(f"[{cat}] downloading {len(todo)} clips", flush=True)   # category folder for the part of speech
            download(todo, dest, a.download_workers, log=lambda m: print(m, flush=True))
            pending.append(importer.submit(import_category, cat, dest, todo))
        for f in pending:
            f.result()
    finally:
        importer.shutdown(wait=True)
        if hasattr(extractor, "close"):
            extractor.close()
    print(f"Tidied {tidy_labels(store)} labels.")
    print("Done. Now train the model (Teach & Train -> Train model, or scripts/evaluate.py).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
