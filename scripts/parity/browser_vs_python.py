"""Landmark parity: the same video through the browser pipeline (frontend/js/tracker.js, MediaPipe Tasks for the
web, Chromium fake camera) and through the importer (scripts/import_videos.py, MediaPipe Tasks for Python).

Each clip is resized once to 960x540 (the app's camera size) and padded with 1.5 s of its first/last frame. The
importer reads these frames from a lossless .avi; the browser path gets the identical frames as PNG images. Reported per clip: frames per second actually processed, hand presence,
left/right assignment, mirroring (signer's right wrist is left of the left wrist in an unmirrored image), mean
landmark distance between time-matched frames, cosine similarity of the final feature vectors, and the deployed
model's top-3 for each path.

    python scripts/parity/browser_vs_python.py <video> [<video> ...] --out reports/audit/browser_vs_python.json
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess  # nosec B404 - starts the app's own server
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

W, H, PAD_S = 960, 540, 1.5


def write_padded(src: Path, avi: Path) -> tuple[float, list[bytes]]:
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    pad = int(round(PAD_S * fps))
    seq = [frames[0]] * pad + frames + [frames[-1]] * pad
    vw = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"FFV1"), fps, (W, H))
    if not vw.isOpened():                                   # FFV1 not available: near-lossless MJPG
        vw = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for bgr in seq:
        vw.write(bgr)
    vw.release()
    return fps, [cv2.imencode(".png", bgr)[1].tobytes() for bgr in seq]


def python_frames(avi: Path) -> list[dict]:
    import import_videos
    ex = import_videos.MediaPipeExtractor(ROOT / "frontend" / "models")
    return ex.frames(avi)


def browser_frames(frames_png: list[bytes], fps: float, base: str) -> tuple[list[dict], dict]:
    """Every frame through the browser path: the app's Tracker (same MediaPipe web models, same _build and hand
    assignment), fed one decoded frame at a time with timestamps 1/fps apart. Headless Chromium has no GPU and
    runs the models far below real time, so a live capture would drop most frames; this compares the models and
    the frame building, not the speed of this machine."""
    import base64
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"])
        page = b.new_page()
        page.goto(base + "/?nocam=1")
        page.evaluate("""async () => {
          const { Tracker } = await import('/js/tracker.js');
          const canvas = document.createElement('canvas');
          const t = new Tracker({ videoWidth: 960, videoHeight: 540 }, canvas, { onFrame: () => {}, onStatus: () => {},
            getRaiseLine: () => 0.6, showSkeleton: () => false, getUseFace: () => false });
          await t.init();
          window.__t = t; window.__out = []; window.__ms = 0;
        }""")
        for i, png in enumerate(frames_png):
            page.evaluate("""async ([b64, ts]) => {
              const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
              const bmp = await createImageBitmap(new Blob([bin], { type: 'image/png' }));
              const t0 = performance.now();
              const hr = window.__t.hand.detectForVideo(bmp, ts);
              const pr = window.__t.pose ? window.__t.pose.detectForVideo(bmp, ts) : null;
              window.__ms += performance.now() - t0;
              const f = window.__t._build(hr, pr, ts);
              window.__out.push({ l: f.l, r: f.r, p: f.p });
            }""", [base64.b64encode(png).decode(), 1000 + i * 1000.0 / fps])
        out = page.evaluate("window.__out")
        ms = page.evaluate("window.__ms")
        b.close()
    return out, {"model_ms_per_frame": round(ms / max(1, len(out)), 1)}


def stats(frames: list[dict]) -> dict:
    n = len(frames)
    hand = sum(1 for f in frames if f.get("l") or f.get("r"))
    both = sum(1 for f in frames if f.get("l") and f.get("r"))
    only_l = sum(1 for f in frames if f.get("l") and not f.get("r"))
    only_r = sum(1 for f in frames if f.get("r") and not f.get("l"))
    pose = [f["p"] for f in frames if f.get("p")]
    # unmirrored camera image: the signer's right wrist (pose point 6) appears LEFT of the left wrist (point 5)
    right_on_left = float(np.mean([p[18] < p[15] for p in pose])) if pose else None
    return {"frames": n, "hand_frames": hand, "both": both, "only_left": only_l, "only_right": only_r,
            "pose_frames": len(pose), "right_wrist_left_of_left_wrist": right_on_left}


def match_distance(a: list[dict], b: list[dict]) -> dict:
    """Mean wrist and fingertip distance (in image heights) between the two paths after aligning their timelines
    by the right/left wrist height trajectory (best shift of one sequence against the other)."""
    def wrist_y(fr, k):
        return np.array([f[k][1] if f.get(k) else np.nan for f in fr], dtype=float)
    ta = np.linspace(0, 1, len(a)); tb = np.linspace(0, 1, len(b))
    out = {}
    for k in ("l", "r"):
        ya, yb = wrist_y(a, k), wrist_y(b, k)
        yb_on_a = np.interp(ta, tb, np.nan_to_num(yb, nan=np.nanmean(yb) if np.isfinite(yb).any() else 0))
        m = np.isfinite(ya) & np.isfinite(np.interp(ta, tb, yb))
        if m.sum() < 3:
            out[k] = None
            continue
        pts = []
        for i in np.flatnonzero(m):
            j = int(round(ta[i] * (len(b) - 1)))
            if a[i].get(k) and b[j].get(k):
                pa, pb = np.array(a[i][k]).reshape(21, 3), np.array(b[j][k]).reshape(21, 3)
                pts.append(np.linalg.norm(pa[:, :2] - pb[:, :2], axis=1).mean())
        out[k] = {"matched_frames": len(pts), "mean_point_distance": round(float(np.mean(pts)), 4) if pts else None,
                  "wrist_height_corr": round(float(np.corrcoef(ya[m], yb_on_a[m])[0, 1]), 3) if m.sum() > 3 else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from backend.features import frames_to_vector
    from backend.model import SignModel
    mdl = SignModel.load(ROOT / "data" / "models" / "model.joblib")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port), "--no-download"], cwd=ROOT,  # nosec B603
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    results = []
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1); break  # nosec B310 - fixed http://127.0.0.1 URL
            except Exception:  # noqa: BLE001 - server still starting
                time.sleep(0.3)
        for v in a.videos:
            with tempfile.TemporaryDirectory() as d:
                avi = Path(d) / "clip.avi"
                fps, pngs = write_padded(v, avi)
                py = python_frames(avi)
            br, timing = browser_frames(pngs, fps, base)
            rec = {"video": f"{v.parent.name}/{v.name}", "source_fps": fps, "frames_in_video": len(pngs),
                   "python": stats(py), "browser": {**stats(br), **timing},
                   "landmark_distance": match_distance(py, br)}
            try:
                vp, vb = frames_to_vector(py, mdl.feature_set), frames_to_vector(br, mdl.feature_set)
                rec["feature_cosine"] = round(float(vp @ vb / (np.linalg.norm(vp) * np.linalg.norm(vb))), 4)
                rec["feature_rel_distance"] = round(float(np.linalg.norm(vp - vb) / np.linalg.norm(vp)), 4)
                rec["python_top3"] = [(p["id"], round(p["prob"], 3)) for p in mdl.predict(py, top_k=3)]
                rec["browser_top3"] = [(p["id"], round(p["prob"], 3)) for p in mdl.predict(br, top_k=3)]
            except ValueError as e:                       # e.g. one path found no hand at all
                rec["feature_error"] = str(e)
            results.append(rec)
            print(json.dumps(rec), flush=True)
    finally:
        srv.kill(); srv.wait(10)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
