"""Records a narrated demonstration video of the ISL Translator (docs/demo/ISL_Translator_demo.webm/.mp4).

The real app and the real trained model run in Chromium; there is no camera, so RECORDED landmark data of real
signs (data/samples, INCLUDE clips and letter photos) is replayed through the same pipeline the live camera feeds
(the app's ?nocam test hook). Captions on screen say what is shown. A demo with a person signing live must be
recorded separately (see docs/demo/LIVE_DEMO_SCRIPT.md).

    python tests/record_demo.py
"""
from __future__ import annotations

import json
import socket
import subprocess  # nosec B404 - starts the app's own server
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "demo"
SAMPLES = ROOT / "data" / "samples"

CAPTION = """(text) => {
  let b = document.getElementById('__cap');
  if (!b) { b = document.createElement('div'); b.id = '__cap';
    b.style.cssText = 'position:fixed;left:50%;bottom:58px;transform:translateX(-50%);z-index:9999;max-width:1100px;'
      + 'background:rgba(15,23,42,.92);color:#fff;font:600 22px system-ui;padding:12px 22px;border-radius:12px;'
      + 'box-shadow:0 6px 24px #0008;text-align:center;line-height:1.35';
    document.body.appendChild(b); }
  b.innerHTML = text;
}"""


def clip(sid: str, k: int = -1) -> list:
    return json.loads(sorted((SAMPLES / sid).glob("*.json"))[k].read_text())


def held(sid: str, n: int = 20) -> list:
    """A fingerspelled letter: one recorded handshape held still for ~0.7 s."""
    f = clip(sid)[0]
    return [{"l": f.get("l"), "r": f.get("r"), "p": f.get("p")} for _ in range(n)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port), "--no-download"], cwd=ROOT,  # nosec B603
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1); break
            except Exception:  # noqa: BLE001 - server still starting
                time.sleep(0.3)
        demo = json.loads(urllib.request.urlopen(base + "/api/demo", timeout=10).read())  # nosec B310 - local server
        sentences = [x["ids"] for x in demo["sentences"]][:2] or [["hello", "p_how_are_you"]]
        with sync_playwright() as p:
            b = p.chromium.launch()
            ctx = b.new_context(viewport={"width": 1280, "height": 800}, record_video_dir=str(OUT / "_raw"),
                                record_video_size={"width": 1280, "height": 800})
            ctx.add_init_script("localStorage.setItem('isl.onboarded', '1')")
            page = ctx.new_page()
            page.goto(base + "/?nocam=1")
            page.wait_for_function("window.islApp && islApp.state.model && islApp.state.model.ready", timeout=30000)
            cap = lambda t, ms=3500: (page.evaluate(CAPTION, t), page.wait_for_timeout(ms))  # noqa: E731
            cap("<b>ISL Translator 2.2</b> - a limited-vocabulary Indian Sign Language word and sentence translator."
                "<br><small>Demo: recorded landmark data of real signs is replayed through the app (no live camera).</small>", 5000)
            page.evaluate("islApp.state.settings.gapMs = 60000")
            for ids in sentences:
                page.evaluate("islApp.state.tokens = []")
                cap("<b>Words &amp; sentences mode</b>: each sign is recognised and the grammar builds an English sentence."
                    f"<br><small>Signing: {' '.join(i.replace('w_', '').replace('p_', '').upper() for i in ids)}</small>", 2500)
                for sid in ids:
                    page.evaluate("f => islApp.feed(f)", clip(sid))
                    page.wait_for_timeout(1200)
                cap("Confident signs are shown and spoken; uncertain ones get a \"?\" and are not spoken.", 4000)
            page.evaluate("document.getElementById('setDebug') && (document.getElementById('setDebug').checked = true)")
            page.evaluate("islApp.state.settings.debug = true")
            page.evaluate("islApp.state.tokens = []")
            cap("<b>Debug view</b>: what the model was given - frames, hands, novelty, margin - and its top 3 guesses.", 1500)
            page.evaluate("f => islApp.feed(f)", clip(sentences[0][0]))
            page.locator("#lastResult").scroll_into_view_if_needed()
            page.wait_for_timeout(4500)
            page.evaluate("window.scrollTo(0, 0)")
            page.evaluate("islApp.state.settings.debug = false")
            page.check("#modeSpell", force=True)
            page.evaluate("islApp.state.tokens = []")
            cap("<b>Fingerspell mode</b>: letters and digits are read from a handshape held still - here R, A, V, I.", 2500)
            for sid in ("letter_r", "letter_a", "letter_v", "letter_i"):
                page.evaluate("f => islApp.feed(f)", held(sid))
                page.wait_for_timeout(900)
            page.wait_for_timeout(2500)
            page.check("#modeWords", force=True)
            page.click("#t-sign")
            cap("<b>Text to Sign</b>: an English sentence is put into ISL order and replayed from recordings.", 1500)
            page.fill("#signText", "Hello, how are you?")
            page.press("#signText", "Enter")
            page.wait_for_timeout(7000)
            page.click("#t-vocab")
            cap("<b>Vocabulary</b>: exactly the 106 signs the model knows - anything else is not recognised.", 4000)
            page.click("#t-teach")
            cap("<b>Teach &amp; Train</b>: add signs, record or import examples, train and see per-sign results.", 4000)
            page.click("#t-translate")
            page.locator("#demoCard").scroll_into_view_if_needed()
            cap("<b>Demo words</b>: the signs this model recognises best on recording sessions it never saw.", 5000)
            cap("Assistive aid only - not an interpreter. Real-camera accuracy: run tests/webcam_check.py.", 4000)
            video = page.video.path()
            ctx.close(); b.close()
        raw = Path(video)
        webm = OUT / "ISL_Translator_demo.webm"
        raw.replace(webm)
        for f in (OUT / "_raw").glob("*"):
            f.unlink()
        (OUT / "_raw").rmdir()
        mp4 = to_mp4(webm)
        print("wrote", webm, "and", mp4 or "(no mp4: codec unavailable)")
    finally:
        srv.kill(); srv.wait(10)
    return 0


def to_mp4(webm: Path) -> Path | None:
    """Re-encode to .mp4 with OpenCV (plays in Windows Media Player / PowerPoint)."""
    import cv2
    cap = cv2.VideoCapture(str(webm))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (0 < fps < 120):
        fps = 25.0
    out = webm.with_suffix(".mp4")
    w = None
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if w is None:
            h, wd = frame.shape[:2]
            w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (wd, h))
            if not w.isOpened():
                return None
        w.write(frame); n += 1
    cap.release()
    if w is None:
        return None
    w.release()
    return out if n else None


if __name__ == "__main__":
    sys.exit(main())
