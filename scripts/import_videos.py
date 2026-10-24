"""Import a labelled video or image dataset (e.g. INCLUDE word videos, a letters/digits photo set) as ready-made signs.

    python scripts/download_models.py                       # once: hand + pose models
    python scripts/import_videos.py /path/to/dataset --max-per-sign 16

Images (.jpg/.png...) work too: one photo = one sample of a held hand shape, which suits letters and digits.
    python scripts/import_videos.py /path/to/letters --max-per-sign 40
Folder layout (either works; the folder just above each video or image is the sign's name):
    dataset/<Category>/<N. Sign name>/video1.mp4        <- INCLUDE style
    dataset/<Sign name>/video1.mp4                       <- flat

For every video it runs the same MediaPipe hand + pose models the browser uses, builds the same
landmark frames the app records from the camera, and stores them as samples of that sign. Signs
whose name matches one already in your vocabulary (case-insensitive) get the samples added to it;
others are created as words (part of speech guessed from the category folder). Video never leaves
your machine. Afterwards open the app and press "Train model".

Check the dataset's licence/terms of use before using or redistributing it.
Requires: pip install mediapipe opencv-python
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_REPEAT = 12                                  # a photo becomes this many identical frames (a held shape)
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]           # nose, shoulders, elbows, wrists (as in the browser)
CATEGORY_POS = {
    "adjectives": "adj", "pronouns": "pron", "days_and_time": "time", "time": "time", "seasons": "time",
    "animals": "noun", "clothes": "noun", "electronics": "noun", "home": "noun", "jobs": "noun",
    "means_of_transportation": "noun", "people": "noun", "places": "noun", "society": "noun", "colours": "adj",
    "colors": "adj", "greetings": "other",
}


def clean_label(name: str) -> str:
    s = re.sub(r"^\s*\d+\s*[.)_-]\s*", "", name)          # "12. loud" -> "loud"
    s = re.sub(r"[_]+", " ", s).strip()
    return s[:1].upper() + s[1:] if s else s


NOT_A_SIGN = {"train", "test", "val", "valid", "validation", "data", "dataset", "images", "videos", "all"}


def label_and_pos(video: Path, root: Path) -> tuple[str, str | None]:
    parts = video.relative_to(root).parts[:-1]
    if not parts:
        raise ValueError("video directly in the dataset root has no label folder")
    if parts[-1].strip().lower() in NOT_A_SIGN:
        raise ValueError(f"'{parts[-1]}' is a dataset split folder, not a sign name")
    label = clean_label(parts[-1])
    pos = CATEGORY_POS.get(re.sub(r"[^a-z]+", "_", parts[-2].lower()).strip("_")) if len(parts) >= 2 else None
    return label, pos


def find_videos(root: Path) -> dict[tuple[str, str | None], list[Path]]:
    groups: dict[tuple[str, str | None], list[Path]] = {}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in VIDEO_EXT | IMAGE_EXT and p.is_file():
            try:
                groups.setdefault(label_and_pos(p, root), []).append(p)
            except ValueError:
                continue
    return groups


def pick_evenly(items: list, n: int) -> list:
    if n <= 0 or len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def build_frame(hands, handed, pose, aspect: float) -> dict:
    """Same wire format as frontend/js/tracker.js: {l, r, p}; x and z are scaled by the aspect ratio.

    hands: list of landmark lists; handed: list of 'Left'/'Right' labels (same order, best first);
    pose: list of 33 landmarks or None.
    """
    flat = lambda lms: [round(float(v), 4) for p in lms for v in (p.x * aspect, p.y, p.z * aspect)]
    out = {"l": None, "r": None, "p": None}
    wr = None
    if pose:
        wr = {"l": (pose[15].x * aspect, pose[15].y), "r": (pose[16].x * aspect, pose[16].y)}
    items = [(flat(lms), name, (lms[0].x * aspect, lms[0].y)) for lms, name in zip(hands, handed)]

    def d(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def by_label():
        for fl, name, _ in items:
            key = "l" if name == "Left" else "r"
            if out[key]:
                key = "r" if key == "l" else "l"             # two detections with the same label
            if not out[key]:
                out[key] = fl

    if wr and len(items) == 1:
        dl, dr = d(items[0][2], wr["l"]), d(items[0][2], wr["r"])
        span = max(d(wr["l"], wr["r"]), 0.2)
        if min(dl, dr) < 0.8 * max(dl, dr) and min(dl, dr) < span:
            out["l" if dl < dr else "r"] = items[0][0]
        else:
            by_label()
    elif wr and len(items) >= 2:
        (fa, _, pa), (fb, _, pb) = items[0], items[1]
        straight, swapped = d(pa, wr["l"]) + d(pb, wr["r"]), d(pa, wr["r"]) + d(pb, wr["l"])
        if abs(straight - swapped) < 0.05 * max(d(wr["l"], wr["r"]), 0.2):
            by_label()
        elif straight < swapped:
            out["l"], out["r"] = fa, fb
        else:
            out["l"], out["r"] = fb, fa
    else:
        by_label()
    if pose:
        out["p"] = [round(float(v), 4) for i in POSE_IDX for v in (pose[i].x * aspect, pose[i].y, pose[i].z * aspect)]
    return {k: v for k, v in out.items() if v}


class MediaPipeExtractor:
    """Landmark frames from a video file using the MediaPipe Tasks models in frontend/models/."""

    def __init__(self, models_dir: Path, max_width: int = 640, fps_cap: float = 30.0):
        import cv2  # noqa: F401
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.vision = mp, vision
        hand_m, pose_m = models_dir / "hand_landmarker.task", models_dir / "pose_landmarker_lite.task"
        for m in (hand_m, pose_m):
            if not m.exists():
                raise SystemExit(f"Missing {m.name}. Run: python scripts/download_models.py")
        # 0.3 rather than the browser's 0.5: in full-body dataset videos the hands are small, and at 0.5 the
        # palm detector misses most frames of some INCLUDE clips (e.g. "Second": 5/48 frames vs 47/48)
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_m)), running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.3))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_m)), running_mode=vision.RunningMode.VIDEO, num_poses=1))
        self.max_width, self.fps_cap = max_width, fps_cap
        self.models_dir = models_dir
        self._img = None
        self._t = 0                                         # timestamps must keep increasing across videos

    def _image_models(self):
        if getattr(self, "_img", None) is None:
            from mediapipe.tasks.python import BaseOptions

            v = self.vision
            hand = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.models_dir / "hand_landmarker.task")),
                running_mode=v.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.3))
            pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.models_dir / "pose_landmarker_lite.task")),
                running_mode=v.RunningMode.IMAGE, num_poses=1))
            self._img = (hand, pose)
        return self._img

    def image_frames(self, path: Path) -> list[dict]:
        import cv2

        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError("could not read the image")
        h, w = bgr.shape[:2]
        if w > self.max_width:
            bgr = cv2.resize(bgr, (self.max_width, int(h * self.max_width / w)))
            h, w = bgr.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        hand, pose = self._image_models()
        hr, pr = hand.detect(img), pose.detect(img)
        names = [(c[0].category_name if c else None) for c in (hr.handedness or [])]
        frame = build_frame(hr.hand_landmarks or [], names, pr.pose_landmarks[0] if pr.pose_landmarks else None, w / h)
        return [dict(frame) for _ in range(IMAGE_REPEAT)]

    def frames(self, path: Path) -> list[dict]:
        import cv2

        if path.suffix.lower() in IMAGE_EXT:
            return self.image_frames(path)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        skip = max(1, round(fps / self.fps_cap))
        out, i = [], 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            i += 1
            if (i - 1) % skip:
                continue
            h, w = bgr.shape[:2]
            if w > self.max_width:
                bgr = cv2.resize(bgr, (self.max_width, int(h * self.max_width / w)))
                h, w = bgr.shape[:2]
            self._t += int(1000 * skip / fps) + 1
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            hr = self.hand.detect_for_video(img, self._t)
            pr = self.pose.detect_for_video(img, self._t)
            names = [(c[0].category_name if c else None) for c in (hr.handedness or [])]
            out.append(build_frame(hr.hand_landmarks or [], names, pr.pose_landmarks[0] if pr.pose_landmarks else None, w / h))
        cap.release()
        self._t += 500
        return out


_worker = None


def _init_worker(models_dir: str) -> None:
    global _worker
    _worker = MediaPipeExtractor(Path(models_dir))


def _extract(path: str):
    try:
        return _worker.frames(Path(path)), None
    except Exception as e:                                   # noqa: BLE001
        return None, str(e) or type(e).__name__


class ParallelExtractor:
    """MediaPipeExtractor in several processes: landmark extraction is CPU-bound, about 0.2 s per video frame."""

    def __init__(self, models_dir: Path, workers: int):
        from concurrent.futures import ProcessPoolExecutor

        import cv2  # noqa: F401  (fail here, with a clear ImportError, rather than inside a worker)
        import mediapipe  # noqa: F401

        for m in ("hand_landmarker.task", "pose_landmarker_lite.task"):
            if not (models_dir / m).exists():
                raise SystemExit(f"Missing {m}. Run: python scripts/download_models.py")
        self.pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(models_dir),))

    def frames_many(self, paths: list[Path]) -> list[tuple[list[dict] | None, str | None]]:
        return list(self.pool.map(_extract, [str(p) for p in paths]))

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)


def default_workers() -> int:
    """CPUs - 2 (max 6); ISL_IMPORT_WORKERS overrides it, e.g. 1-2 on a machine short of memory
    (each worker holds its own MediaPipe models, about 300 MB)."""
    import os

    try:
        return max(1, int(os.environ["ISL_IMPORT_WORKERS"]))
    except (KeyError, ValueError):
        return max(1, min(6, (os.cpu_count() or 2) - 2))


def make_extractor(models_dir: Path, workers: int | None = None):
    workers = default_workers() if workers is None else workers
    return ParallelExtractor(models_dir, workers) if workers > 1 else MediaPipeExtractor(models_dir)


def _extract_all(extractor, paths: list[Path]) -> list[tuple[list[dict] | None, str | None]]:
    if hasattr(extractor, "frames_many"):
        return extractor.frames_many(paths)
    out = []
    for p in paths:
        try:
            out.append((extractor.frames(p), None))
        except Exception as e:                               # noqa: BLE001
            out.append((None, str(e) or type(e).__name__))
    return out


def is_letter(label: str, pos: str | None) -> bool:
    """A single letter outside a word category (e.g. letters/A/x.jpg) is a fingerspelling letter;
    "I" inside Pronouns/ is the word."""
    return len(label) == 1 and label.isalpha() and label.isascii() and pos is None


def source_key(path: Path) -> str:
    """Identifies a dataset file across imports (also when the dataset was moved or merged differently)."""
    return f"{path.parent.name}/{path.name}:{path.stat().st_size}"


def dataset_key(root: Path) -> str:
    """Default dataset tag: the folder name as a slug ("include_merged" -> "include-merged")."""
    return re.sub(r"[^a-z0-9]+", "-", root.resolve().name.lower()).strip("-") or "dataset"


def run(root: Path, store, extractor, max_per_sign: int = 16, only: set[str] | None = None,
        dry_run: bool = False, log=print, on_progress=None, dataset: str | None = None) -> dict:
    """Import up to ``max_per_sign`` clips per sign. Clips imported before (same file) are never added
    twice: running it again only tops a sign up to ``max_per_sign`` with clips not used yet.
    Every sample is tagged with its source ("dataset:<dataset>") for the licence audit and data card."""
    from backend.features import parse_frames, trim

    source = f"dataset:{dataset or dataset_key(root)}"
    groups = find_videos(root)
    if any(is_letter(l, p) for l, p in groups) and not dry_run:
        store.add_pack("alphabet")                           # single letters belong to the fingerspelling alphabet
    stats = {"signs": 0, "samples": 0, "skipped_videos": 0, "new_signs": 0, "already_imported": 0, "categories": {}}
    todo = [(k, v) for k, v in sorted(groups.items()) if not (only and k[0].lower() not in only)]
    known = {(v["label"].strip().lower(), v.get("kind") == "letter"): v for v in store.vocab()}
    packs = None
    for n_done, ((label, pos), vids) in enumerate(todo):
        if on_progress:
            on_progress(n_done, len(todo), label)
        letter = is_letter(label, pos)
        rel = vids[0].relative_to(root).parts
        cat = stats["categories"].setdefault(rel[-3] if len(rel) >= 3 else "", {"signs": 0, "samples": 0, "skipped": 0})
        entry = known.get((label.lower(), letter))
        done = store.imported_files(entry["id"]) if entry else {}
        fresh = [v for v in vids if source_key(v) not in done]
        if not dry_run and len(fresh) < len(vids):                # tag samples imported before sources were kept
            meta = store.sample_meta()
            old = [done[source_key(v)] for v in vids if source_key(v) in done]
            store.set_source([k for k in old if not meta.get(k, {}).get("source")], source)
        need = max(0, max_per_sign - (len(vids) - len(fresh)))
        stats["already_imported"] += len(vids) - len(fresh)
        chosen = pick_evenly(fresh, need)
        if dry_run:
            if packs is None:
                from backend.store import starter_packs

                packs = {(i["label"].lower(), i.get("kind") == "letter"): f"{i['id']} (from pack {n})"
                         for n, items in reversed(starter_packs().items()) for i in items}
            target = entry["id"] if entry else packs.get((label.lower(), letter), "new sign")
            log(f"{label:30s} {len(chosen):3d}/{len(vids)} clips  pos={pos}  -> {target}"
                + (f"  ({len(vids) - len(fresh)} already imported)" if len(fresh) < len(vids) else ""))
            stats["signs"] += 1
            cat["signs"] += 1
            continue
        queue = chosen + [v for v in fresh if v not in chosen]   # spares replace clips without a visible hand
        added = 0
        while added < need and queue:
            batch, queue = queue[:need - added], queue[need - added:]
            for v, (frames, err) in zip(batch, _extract_all(extractor, batch)):
                if err is None:
                    try:
                        trim(*parse_frames(frames))         # needs a visible hand
                    except ValueError as e:
                        err = str(e)
                if err is not None:
                    stats["skipped_videos"] += 1
                    cat["skipped"] += 1
                    log(f"  skip {v.parent.name}/{v.name}: {err}")
                    continue
                added += _store(store, v, frames, label, pos, letter, known, stats, source)
        entry = known.get((label.lower(), letter))
        if added:
            stats["signs"] += 1
            stats["samples"] += added
            cat["signs"] += 1
            cat["samples"] += added
        log(f"{label:30s} +{added} samples" + (f"  -> {entry['id']}" if entry else ""))
    return stats


def _store(store, v: Path, frames: list[dict], label: str, pos: str | None, letter: bool, known: dict, stats: dict,
           source: str) -> int:
    """Save one extracted clip as a sample of ``label``, creating or adopting the sign on first use."""
    entry = known.get((label.lower(), letter))
    if entry is None:
        entry = store.find_or_adopt(label, letter)           # same sign as in a starter pack
        if entry is None:
            kind = "letter" if letter else "digit" if label.isdigit() and len(label) == 1 else "word"
            entry = store.add_sign(label, kind, label.lower() if kind == "word" else label,
                                   pos=pos if kind == "word" else None)
            stats["new_signs"] += 1
        elif pos and entry.get("kind") == "word" and not entry.get("pos"):
            entry = store.update_sign(entry["id"], None, None, None, pos=pos)
        known[(label.lower(), letter)] = entry
    store.add_sample(entry["id"], frames, source=source, file=source_key(v))
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="dataset folder")
    ap.add_argument("--data-dir", type=Path, default=None, help="app data dir (default: ./data or $ISL_DATA_DIR)")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "frontend" / "models")
    ap.add_argument("--max-per-sign", type=int, default=16, help="videos used per sign (default 16)")
    ap.add_argument("--only", nargs="*", help="only import these sign names")
    ap.add_argument("--dry-run", action="store_true", help="list what would be imported, process nothing")
    ap.add_argument("--dataset", help="source tag stored with every sample, e.g. include (default: the folder name); "
                    "its licence is looked up in backend/datasets.json")
    ap.add_argument("--workers", type=int, default=None, help="parallel extraction processes (default: CPUs - 2, max 6)")
    a = ap.parse_args()
    if not a.root.is_dir():
        print(f"not a folder: {a.root}")
        return 1
    from backend.store import Store

    store = Store(a.data_dir)
    extractor = None if a.dry_run else make_extractor(a.models_dir, a.workers)
    try:
        s = run(a.root, store, extractor, a.max_per_sign, {x.lower() for x in a.only} if a.only else None, a.dry_run,
                dataset=a.dataset)
    finally:
        if hasattr(extractor, "close"):
            extractor.close()
    print(f"\n{'category':24s} {'signs':>6s} {'samples':>8s} {'skipped':>8s}")
    for name, c in sorted(s["categories"].items()):
        print(f"{name or '(none)':24s} {c['signs']:6d} {c['samples']:8d} {c['skipped']:8d}")
    print(f"\nDone: {s['samples']} samples for {s['signs']} signs ({s['new_signs']} new), {s['skipped_videos']} videos skipped, "
          f"{s['already_imported']} already imported before.")
    print("Open the app, check the Teach tab, then press 'Train model' (large vocabularies take several minutes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
