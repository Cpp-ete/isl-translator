"""Merge a dataset that was split into parts (e.g. INCLUDE's Greetings_1of2.zip + Greetings_2of2.zip) into one folder tree.

    python scripts/merge_parts.py C:\\data\\include_merged Greetings_1of2.zip Greetings_2of2.zip Pronouns_1of2 ...
    python scripts/merge_parts.py C:\\data\\letters archive.zip --strip 1      # archive/Indian/A/x.jpg -> letters/A/x.jpg

Each part may be a .zip file or an already extracted folder; the originals are only read, never changed.
Files with the same relative path in two parts are stored once when they are identical (same size); a
different file under the same name is kept as "<name>__2.<ext>", so clips of a sign split across parts are combined.
Folders are copied as hard links when possible (no extra disk space), otherwise copied.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath


def _target(out: Path, rel: PurePosixPath, size: int, stats: dict) -> Path | None:
    """Where to write a file of ``size`` bytes, or None when an identical one is already there."""
    dest = out.joinpath(*rel.parts)
    n = 2
    while dest.exists():
        if dest.stat().st_size == size:
            stats["duplicates"] += 1
            return None
        dest = dest.with_name(f"{Path(rel.name).stem}__{n}{Path(rel.name).suffix}")
        n += 1
    if n > 2:
        stats["renamed"] += 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _strip(parts: tuple[str, ...], n: int) -> PurePosixPath | None:
    return PurePosixPath(*parts[n:]) if len(parts) > n + 1 else None   # keep at least <folder>/<file>


def merge(out: Path, parts: list[Path], strip: int = 0, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    stats = {"files": 0, "duplicates": 0, "renamed": 0}
    for part in parts:
        before = stats["files"]
        if part.is_dir():
            for p in sorted(part.rglob("*")):
                rel = _strip(p.relative_to(part).parts, strip) if p.is_file() else None
                if rel is None:
                    continue
                dest = _target(out, rel, p.stat().st_size, stats)
                if dest:
                    try:
                        os.link(p, dest)
                    except OSError:
                        shutil.copy2(p, dest)
                    stats["files"] += 1
        elif zipfile.is_zipfile(part):
            with zipfile.ZipFile(part) as z:
                for info in z.infolist():
                    name = PurePosixPath(info.filename.replace("\\", "/"))
                    if info.is_dir() or name.is_absolute() or ".." in name.parts:
                        continue                                   # directories, and unsafe paths
                    rel = _strip(name.parts, strip)
                    if rel is None:
                        continue
                    dest = _target(out, rel, info.file_size, stats)
                    if dest:
                        with z.open(info) as src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
                        stats["files"] += 1
        else:
            raise SystemExit(f"not a folder or .zip file: {part}")
        log(f"{part.name}: {stats['files'] - before} files")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="merged output folder (created)")
    ap.add_argument("parts", type=Path, nargs="+", help="part folders or .zip files")
    ap.add_argument("--strip", type=int, default=0, help="drop this many leading folders from every path")
    a = ap.parse_args()
    s = merge(a.out, a.parts, a.strip)
    print(f"\nDone: {s['files']} files in {a.out} ({s['duplicates']} identical duplicates skipped, "
          f"{s['renamed']} same-name different files kept under a new name).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
