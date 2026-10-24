"""Camera lifecycle test in real Chromium with a fake camera: start -> stop -> start (x4), no leaked loops.

Run:  python tests/e2e_camera.py
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    port = free_port()
    env = {**os.environ, "ISL_DATA_DIR": tempfile.mkdtemp(prefix="isl-cam-"), "ISL_BACKUP_DAILY": "0"}
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    results = []

    def check(name, cond, extra=""):
        results.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))

    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1); break
            except Exception:
                time.sleep(0.3)
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--no-sandbox"])
            ctx = b.new_context(permissions=["camera"])
            ctx.add_init_script("localStorage.setItem('isl.onboarded', '1')")    # returning user: no first-run introduction
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base + "/")
            res = page.evaluate("""async () => {
              const { Tracker } = await import('/js/tracker.js');
              const video = document.getElementById('video'), canvas = document.getElementById('overlay');
              let frames = 0, detects = 0;
              const t = new Tracker(video, canvas, { onFrame: () => { frames++; }, onStatus: () => {}, getRaiseLine: () => 0.6, showSkeleton: () => false, getUseFace: () => false });
              t.hand = { detectForVideo: () => { detects++; return { landmarks: [], handedness: [] }; } };
              t.pose = null;
              const out = [];
              for (let round = 0; round < 4; round++) {
                await t.startCamera();
                const live = video.srcObject && video.srcObject.getTracks().every((k) => k.readyState === 'live');
                const f0 = frames; await new Promise((r) => setTimeout(r, 700));
                const gained = frames - f0;
                const stream = video.srcObject;
                t.stop();
                out.push({ round, running_after_start: true, live, gained, stoppedTracks: stream.getTracks().every((k) => k.readyState === 'ended'), srcNull: video.srcObject === null, runningFlag: t.running });
                const f1 = frames; await new Promise((r) => setTimeout(r, 300));
                out[out.length - 1].framesAfterStop = frames - f1;
              }
              // rapid stop/start must not leave two loops running
              await t.startCamera(); t.stop(); await t.startCamera();
              const a = frames; await new Promise((r) => setTimeout(r, 1000)); const one = frames - a;
              t.stop();
              const b2 = frames;
              await t.startCamera(); await new Promise((r) => setTimeout(r, 1000)); const two = frames - b2;
              t.stop();
              return { out, rapid: one, single: two };
            }""")
            for r in res["out"]:
                n = r["round"] + 1
                check(f"start #{n}: camera live and frames flow", r["live"] and r["gained"] > 3, f"frames {r['gained']}")
                check(f"stop #{n}: tracks ended, video released, loop stopped",
                      r["stoppedTracks"] and r["srcNull"] and not r["runningFlag"] and r["framesAfterStop"] == 0)
            check("rapid stop/start leaves a single loop", res["rapid"] <= res["single"] * 1.4 + 3, f"{res['rapid']} vs {res['single']}")
            # ---- the real app buttons: Start camera / Stop camera / Start camera ... ----
            page2 = ctx.new_page()
            errors2 = []
            page2.on("pageerror", lambda e: errors2.append(str(e)))
            page2.goto(base + "/")
            page2.evaluate("""async () => {
              const { Tracker } = await import('/js/tracker.js');
              window.__inits = 0;
              Tracker.prototype.init = async function () { window.__inits++; this.hand = { detectForVideo: () => ({ landmarks: [], handedness: [] }) }; this.pose = null; };
            }""")
            btn = page2.locator("#btnCamera")
            seq = []
            for i in range(4):
                btn.click()
                page2.wait_for_function("document.getElementById('btnCamera').textContent.trim() === 'Stop camera'", timeout=8000)
                seq.append(("on", page2.locator("#pillCam").inner_text(), page2.evaluate("document.getElementById('video').srcObject !== null")))
                page2.wait_for_timeout(400)
                btn.click()
                page2.wait_for_function("document.getElementById('btnCamera').textContent.trim() === 'Start camera'", timeout=8000)
                seq.append(("off", page2.locator("#pillCam").inner_text(), page2.evaluate("document.getElementById('video').srcObject === null")))
            check("app: 4 x start/stop all work", all(x[2] for x in seq), str(seq[:2]))
            check("app: models loaded once, not on every restart", page2.evaluate("window.__inits") == 1, str(page2.evaluate("window.__inits")))
            check("app: no camera error shown", page2.locator("#camError").is_hidden())
            check("app: End sign button present and harmless with no sign", page2.locator("#btnEndSign").count() == 1)
            page2.locator("#btnEndSign").click()
            page2.keyboard.press("Space")
            # ---- the reported bug: recording must stop by itself after the sign, even with the hand left up ----
            import math
            page3 = ctx.new_page()
            errors3 = []
            page3.on("pageerror", lambda e: errors3.append(str(e)))
            page3.goto(base + "/?nocam=1")
            page3.wait_for_function("window.islApp && islApp.state.vocab.length > 0", timeout=15000)
            POSE = [0.9, 0.25, 0, 0.73, 0.5, 0, 1.07, 0.5, 0, 0.7, 0.7, 0, 1.1, 0.7, 0, 0.7, 0.9, 0, 1.1, 0.9, 0]

            def hand(x, y):
                a = [0.9] * 63
                a[0], a[1], a[27], a[28] = x, y, x, y - 0.11
                return a

            def moving(n, t0=0):
                return [{"l": None, "r": hand(0.9 + 0.08 * math.sin((t0 + i) / 4), 0.40 + 0.05 * math.cos((t0 + i) / 3)), "p": POSE} for i in range(n)]

            def holding(n):
                return [{"l": None, "r": hand(0.9, 0.40), "p": POSE}] * n

            page3.evaluate("islApp.state.settings.raiseLine = 0.6; islApp.segmenter.opts.raiseLine = 0.6")
            page3.evaluate("id => islApp.startRecording(id)", "1")
            page3.wait_for_function("islApp.state.rec && islApp.state.rec.armed", timeout=5000)
            for take in range(3):
                # sign (1.2 s), then the hand stays up and still for 2.5 s: no lowering at all
                page3.evaluate("f => islApp.feed(f, { tail: 0 })", moving(36, take * 50) + holding(75))
                page3.wait_for_timeout(250)
                saved = page3.evaluate("islApp.state.rec ? islApp.state.rec.saved : -1")
                check(f"take {take + 1}: saved by itself while the hand stayed raised", saved == take + 1, f"saved={saved}")
                # extra still frames must not create extra samples
                page3.evaluate("f => islApp.feed(f, { tail: 0 })", holding(120))
                page3.wait_for_timeout(250)
                saved2 = page3.evaluate("islApp.state.rec ? islApp.state.rec.saved : -1")
                check(f"take {take + 1}: no phantom signs from a hand held still", saved2 == take + 1, f"saved={saved2}")
                low = [{"l": None, "r": hand(0.9, 1.3), "p": POSE}] * 20
                page3.evaluate("f => islApp.feed(f, { tail: 0 })", low)          # lower hands -> ready for the next take
            page3.evaluate("islApp.stopRecording(true)")
            n = page3.evaluate("fetch('/api/samples/1').then(r => r.json()).then(j => j.ids.length)")
            check("exactly 3 samples stored for the sign", n == 3, str(n))
            check("no JS errors", not errors and not errors2 and not errors3, str(errors + errors2 + errors3)[:200])
            b.close()
    finally:
        srv.terminate()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
