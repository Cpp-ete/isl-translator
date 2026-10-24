"""Create one empty folder per dictionary word, ready to receive that sign's videos.

    python scripts/make_dictionary_folders.py my_dataset --pack dictionary_a_c_1
    python scripts/make_dictionary_folders.py my_dataset --pack all
    python scripts/make_dictionary_folders.py --list

Put video files (mp4/mov/webm...) of the sign into its folder, then run
    python scripts/import_videos.py my_dataset
The importer reads each folder name as the sign's name, so the words already added to the app from
the same pack get the samples. A list of words is NOT training data: a sign is learned only from videos or
recordings. Only use videos you have the right to use (check the source's terms; record or get permission).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.store import starter_packs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", help="dataset folder to create")
    ap.add_argument("--pack", default="all", help="pack name, or 'all' dictionary packs (default)")
    ap.add_argument("--list", action="store_true", help="list pack names and sizes")
    a = ap.parse_args()
    packs = starter_packs()
    if a.list or not a.out:
        for n, items in packs.items():
            print(f"{n:24s} {len(items)}")
        return
    names = [n for n in packs if n.startswith("dictionary_")] if a.pack == "all" else [a.pack]
    for n in names:
        if n not in packs:
            sys.exit(f"unknown pack {n!r}; use --list")
    out, made = Path(a.out), 0
    for n in names:
        for item in packs[n]:
            folder = out / re.sub(r'[\\/:*?"<>|]+', " ", item["label"]).strip()
            if not folder.exists():
                folder.mkdir(parents=True)
                made += 1
    print(f"created {made} folders in {out}")


if __name__ == "__main__":
    main()
