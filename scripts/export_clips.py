"""Export the landmark frames of imported video clips (not photos) as one JSON file, e.g. for
scripts/segment_eval.mjs.   python scripts/export_clips.py clips.json [--source dataset:include]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.store import Store  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", default="dataset:include")
    ap.add_argument("--data-dir", type=Path, default=None)
    a = ap.parse_args()
    st = Store(a.data_dir)
    meta = st._meta()
    clips = [{"label": label, "frames": frames} for label, sid, frames in st.iter_samples()
             if meta.get(f"{label}/{sid}", {}).get("source") == a.source]
    a.out.write_text(json.dumps(clips), encoding="utf-8")
    print(f"{len(clips)} clips -> {a.out}")
