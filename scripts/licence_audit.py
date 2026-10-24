"""Licence audit: every sample must say where it came from, and every source must have a known licence.

    python scripts/licence_audit.py                    # the app's data folder (ISL_DATA_DIR or ./data)
    python scripts/licence_audit.py --data-dir D:\\isl-data --strict

Exit code 1 when any sample has no source tag. With --strict, also when a source's licence is unknown
(for example the Kaggle letters photos: "unknown - check before commercial use").
Tag old imports by re-running the importer on the same folder with --dataset NAME (nothing is re-imported).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config  # noqa: E402
from backend.store import UNKNOWN_LICENCE, Store, source_info  # noqa: E402


def audit(store: Store) -> dict:
    meta = store.sample_meta()
    untagged = sorted(k for k, m in meta.items() if not m.get("source"))
    by_source = Counter(m["source"] for m in meta.values() if m.get("source"))
    sources = {s: {"samples": n, **source_info(s)} for s, n in sorted(by_source.items())}
    unknown = sorted(s for s, i in sources.items() if i.get("licence") == UNKNOWN_LICENCE)
    return {"samples": len(meta), "untagged": untagged, "sources": sources, "unknown_licence": unknown}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--strict", action="store_true", help="also fail on sources whose licence is unknown")
    a = ap.parse_args()
    r = audit(Store(a.data_dir))
    print(f"{r['samples']} samples in {a.data_dir}")
    for s, i in r["sources"].items():
        print(f"  {s:28s} {i['samples']:6d} samples   licence: {i['licence']}")
    if r["untagged"]:
        print(f"FAIL: {len(r['untagged'])} samples have no source tag, e.g. {', '.join(r['untagged'][:5])}")
    if r["unknown_licence"]:
        print(f"{'FAIL' if a.strict else 'WARNING'}: unknown licence for {', '.join(r['unknown_licence'])} "
              "- check before commercial use")
    ok = not r["untagged"] and not (a.strict and r["unknown_licence"])
    print("OK" if ok else "Audit failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
