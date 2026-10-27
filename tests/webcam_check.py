"""Real-camera check (run it yourself, with a webcam): sign each demo word a few times and see what the app recognises.

    .venv\\Scripts\\python tests\\webcam_check.py                 # 10 demo words x 3
    .venv\\Scripts\\python tests\\webcam_check.py --words hello w_we --takes 5

It starts the app on your data folder, opens it in a visible Chromium window with your camera, and for every
prompt records the server's answer to /api/predict (top 3, probability, confidence state) - also when the sign
was "not understood". At the end it prints expected vs recognised and saves reports/webcam_check_<time>.csv.
Press Enter in this terminal when you are in position for each prompt; sign once; lower your hands.
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import subprocess  # nosec B404 - starts the app's own server
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HOOK = """() => {
  if (window.__predLog) return;
  window.__predLog = [];
  const orig = window.fetch;
  window.fetch = async (url, opts) => {
    const res = await orig(url, opts);
    if (String(url).includes('/api/predict')) {
      const body = opts && opts.body ? JSON.parse(opts.body) : {};
      res.clone().json().then((j) => window.__predLog.push({ t: Date.now(), frames: (body.frames || []).length,
        mode: body.mode, state: j.state, predictions: j.predictions })).catch(() => {});
    }
    return res;
  };
}"""

BANNER = """(text) => {
  let b = document.getElementById('__prompt');
  if (!b) { b = document.createElement('div'); b.id = '__prompt';
    b.style.cssText = 'position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:9999;background:#4f46e5;color:#fff;font:600 26px system-ui;padding:12px 26px;border-radius:12px;box-shadow:0 6px 24px #0008';
    document.body.appendChild(b); }
  b.textContent = text;
}"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--words", nargs="*", help="sign ids (default: the 10 strongest demo words of the current model)")
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=12.0, help="seconds to wait for a result per take")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port)], cwd=ROOT,  # nosec B603
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    rows = []
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/health", timeout=1); break
            except Exception:  # noqa: BLE001 - server still starting
                time.sleep(0.3)
        demo = json.loads(urllib.request.urlopen(base + "/api/demo", timeout=10).read())  # nosec B310 - local server
        labels = {w["id"]: w["label"] for w in demo["words"]}
        vocab = {v["id"]: v["label"] for v in json.loads(urllib.request.urlopen(base + "/api/vocab", timeout=10).read())}  # nosec B310
        words = a.words or [w["id"] for w in demo["words"]][:10]
        if not words:
            print("No trained model / demo words. Train the model first.")
            return 1
        with sync_playwright() as p:
            b = p.chromium.launch(headless=False)
            ctx = b.new_context(permissions=["camera"], viewport={"width": 1280, "height": 860})
            ctx.add_init_script("localStorage.setItem('isl.onboarded', '1')")
            page = ctx.new_page()
            page.goto(base + "/")
            page.evaluate(HOOK)
            print("\nIn the browser window: press 'Start camera', check that your head, shoulders and hands are in view.")
            input("Press Enter here when the camera is running... ")
            page.evaluate("document.getElementById('setDebug') && document.getElementById('setDebug').click()")
            for wid in words:
                name = labels.get(wid) or vocab.get(wid, wid)
                for k in range(1, a.takes + 1):
                    page.evaluate(BANNER, f"Sign: {name}   ({k}/{a.takes})")
                    input(f"\n>>> Sign  {name.upper()}  ({k}/{a.takes}) - press Enter, then sign once and lower your hands ")
                    n0 = page.evaluate("window.__predLog.length")
                    t0 = time.time()
                    got = None
                    while time.time() - t0 < a.timeout:
                        n = page.evaluate("window.__predLog.length")
                        if n > n0:
                            got = page.evaluate(f"window.__predLog[{n0}]")
                            break
                        time.sleep(0.2)
                    if got is None:
                        rows.append({"expected": name, "take": k, "recognised": "(nothing - no sign detected)", "prob": "",
                                     "state": "missed", "top3": "", "frames": 0})
                        print("    nothing detected (hands not raised above the line, or too short)")
                        continue
                    preds = got.get("predictions") or []
                    top = preds[0] if preds else {}
                    rows.append({"expected": name, "take": k, "recognised": top.get("label", "?"),
                                 "prob": round(top.get("prob", 0), 2), "state": got.get("state"),
                                 "top3": " | ".join(f"{q.get('label')} {round(q.get('prob', 0) * 100)}%" for q in preds[:3]),
                                 "frames": got.get("frames")})
                    ok = "OK " if top.get("id") == wid else "   "
                    print(f"    {ok}{top.get('label')} ({round(top.get('prob', 0) * 100)}%, {got.get('state')}); top 3: {rows[-1]['top3']}")
            page.evaluate(BANNER, "Done - see the terminal")
            b.close()
    finally:
        srv.kill(); srv.wait(10)
    out = ROOT / "reports" / f"webcam_check_{datetime.now():%Y%m%d_%H%M}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n{'Expected':18s} {'Take':4s} {'Recognised':22s} {'Prob':5s} {'State':10s}")
    for r in rows:
        mark = "OK" if r["recognised"] == r["expected"] else "--"
        print(f"{r['expected']:18s} {r['take']:<4} {str(r['recognised']):22s} {str(r['prob']):5s} {str(r['state']):10s} {mark}")
    hits = sum(r["recognised"] == r["expected"] for r in rows)
    print(f"\nRecognised correctly: {hits}/{len(rows)}   (saved {out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
