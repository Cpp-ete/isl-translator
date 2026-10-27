"""SE Lab 10: capture the app screenshots for the test record (real server, real trained model).

Starts the server on the app's own data folder, opens the UI in headless Chromium (?nocam test mode) and replays
RECORDED landmark data of demo-word signs (data/samples) through the same pipeline the live camera feeds, so the
recognitions and confidence states on screen are the model's real output. Saves PNGs to docs/lab10/screenshots/.

    python tests/lab10_screenshots.py [ids ...]     # default: HELLO I HAPPY, then THANK-YOU
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("ISL_SCREENSHOT_DIR") or ROOT / "docs" / "lab10" / "screenshots")
SAMPLES = ROOT / "data" / "samples"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def held_out_sample(sid: str, k: int = -1) -> list:
    """One recorded clip of the sign (the last file: a real INCLUDE recording of that sign)."""
    files = sorted((SAMPLES / sid).glob("*.json"))
    return json.loads(files[k].read_text())


def main(sentences):
    OUT.mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = {**os.environ, "ISL_BACKUP_DAILY": "0"}
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port), "--no-download"], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1); break
            except Exception:
                time.sleep(0.3)
        with sync_playwright() as p:
            b = p.chromium.launch()
            page = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1)
            page.goto(base + "/?nocam=1")
            page.wait_for_function("window.islApp && islApp.state.model && islApp.state.model.ready", timeout=30000)
            page.evaluate("islApp.state.settings.gapMs = 60000")            # keep the sentence on screen
            log = []
            for ids in sentences:
                page.evaluate("islApp.state.tokens = []")
                for sid in ids:
                    page.evaluate("f => islApp.feed(f)", held_out_sample(sid))
                toks = page.evaluate("islApp.state.tokens.map(t => [t.id, t.state, Math.round(t.prob * 100)])")
                page.wait_for_timeout(600)
                live = page.locator("#sentenceLive").inner_text()
                log.append({"signed": ids, "recognised": toks, "sentence": live})
                print("signed", ids, "->", toks, "->", live)
            page.wait_for_timeout(4600)                                     # let the toasts fade out
            page.evaluate("window.scrollTo(0, 0)")
            top = page.locator("#tab-translate .card:not(.hidden)").first.bounding_box()
            demo = page.locator("#demoCard").bounding_box()
            y0 = max(0, top["y"] - 70)
            page.screenshot(path=str(OUT / "d_translate_words_mode.png"), full_page=True,
                            clip={"x": 0, "y": y0, "width": 1280, "height": demo["y"] + demo["height"] - y0 + 10})
            page.click("#t-sign")
            page.fill("#signText", "Hello, how are you?")
            page.press("#signText", "Enter")
            page.wait_for_timeout(1800)
            page.wait_for_timeout(1500)
            box = page.locator("#tab-sign").bounding_box()
            page.screenshot(path=str(OUT / "e_text_to_sign.png"), full_page=True,
                            clip={"x": 0, "y": max(0, box["y"] - 70), "width": 1280, "height": min(box["height"], 640) + 70})
            (OUT / "screenshots_log.json").write_text(json.dumps(log, indent=1))
            b.close()
    finally:
        srv.kill()
        srv.wait(10)


if __name__ == "__main__":
    main([sys.argv[1:]] if len(sys.argv) > 1 else [["hello", "w_i", "w_happy"], ["thank_you"]])
