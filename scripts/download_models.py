"""Download the MediaPipe files once so the app works fully offline.

    python scripts/download_models.py

Fetches the three landmark models (Google's model storage) and the two WebAssembly runtime files of
@mediapipe/tasks-vision 1.1.0 (the version of frontend/vendor/mediapipe/vision_bundle.mjs) from the
npm CDN. The runtime files are checked against their SHA-256. They are not kept in the repository because
they are large (12-13 MB each). Without them, the camera cannot start; without the models, the browser
fetches them from Google's CDN on the first "Start camera" (needs internet only for that first load).
MediaPipe and its models are Apache-2.0 licensed (Google).
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

FRONT = Path(__file__).resolve().parent.parent / "frontend"
DEST = FRONT / "models"
FILES = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}
WASM_VERSION = "1.1.0"
WASM_DIR = FRONT / "vendor" / "mediapipe" / "wasm"
WASM = {   # file -> SHA-256 of the copy the app was tested with
    "vision_wasm_internal.wasm": "782eda3ec1f414fdb4f1d66a8b59093eb4d5ab437e06117796abf05962d68eef",
    "vision_wasm_nosimd_internal.wasm": "b802041d105876865d6a0806f2ff7c4419a7f1b80bc01340fe36e759c2030011",
}
WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{v}/wasm/{name}"


def wasm_missing() -> list[str]:
    return [n for n in WASM if not (WASM_DIR / n).exists()]


def _get(url: str, timeout: int) -> bytes:
    if not url.startswith("https://"):        # only the fixed https model/CDN URLs above, never file:// etc.
        raise ValueError(f"refusing non-https URL {url!r}")
    with urllib.request.urlopen(url, timeout=timeout) as r:  # nosec B310 - scheme checked above
        return r.read()


def fetch_wasm(timeout: int = 120, quiet: bool = False) -> bool:
    """Download the WebAssembly runtime files if missing. Returns True when both are present."""
    say = (lambda *a, **k: None) if quiet else print
    WASM_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, sha in WASM.items():
        target = WASM_DIR / name
        if target.exists():
            say(f"ok      {name} (already present)")
            continue
        say(f"fetch   {name} ...", end=" ", flush=True)
        try:
            data = _get(WASM_URL.format(v=WASM_VERSION, name=name), timeout)
        except Exception as e:  # noqa: BLE001
            say(f"FAILED\n  {e}")
            ok = False
            continue
        if hashlib.sha256(data).hexdigest() != sha:
            say("FAILED (checksum does not match - not saved)")
            ok = False
            continue
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        say(f"{len(data) / 1e6:.1f} MB, checksum ok")
    return ok


def fetch_all(dest: Path = DEST, timeout: int = 60, quiet: bool = False) -> bool:
    """Download any missing model or runtime file. Returns True when all are present."""
    say = (lambda *a, **k: None) if quiet else print
    dest.mkdir(parents=True, exist_ok=True)
    ok = fetch_wasm(max(timeout, 120), quiet)
    for name, url in FILES.items():
        target = dest / name
        if target.exists() and target.stat().st_size > 1_000_000:
            say(f"ok      {name} (already present)")
            continue
        say(f"fetch   {name} ...", end=" ", flush=True)
        try:
            data = _get(url, timeout)
        except Exception as e:  # noqa: BLE001
            say(f"FAILED\n  {e}")
            ok = False
            continue
        if len(data) < 1_000_000:
            say("FAILED (file too small, download corrupted)")
            ok = False
            continue
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        say(f"{len(data) / 1e6:.1f} MB")
    return ok


def main() -> int:
    ok = fetch_all()
    if ok:
        print("\nDone. The app now loads MediaPipe from frontend/ (no internet needed).")
    else:
        print("\nSome files could not be downloaded. Check your internet connection and try again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
