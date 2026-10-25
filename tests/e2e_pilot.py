"""Pilot UI in real headless Chromium: confidence states, "please repeat", failure log, vocabulary view,
scenarios, accessibility (axe-core), keyboard use, responsive layouts, onboarding, access code, consented
recording sessions with withdrawal, and the offline app shell (service worker + installability).

Run:  python tests/e2e_pilot.py          (needs: pip install playwright axe-playwright-python; playwright install chromium)
Screenshots go to docs/screenshots/.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from axe_playwright_python.sync_playwright import Axe
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from synthetic import make_sample, make_sign_specs  # noqa: E402

SHOTS = ROOT / "docs" / "screenshots"
# speechSynthesis stand-in, installed before the app loads; %s = the voice list
FAKE_SPEECH = """(() => {
  const voices = %s;
  window.__spoken = [];
  window.SpeechSynthesisUtterance = class { constructor(text) { this.text = text; } };
  Object.defineProperty(window, 'speechSynthesis', { configurable: true, value: {
    getVoices: () => voices, cancel() {}, speak(u) { window.__spoken.push(u.text); }, addEventListener() {} } });
})();"""
VIEWPORTS = {"phone": (360, 640), "tablet": (768, 1024), "desktop": (1400, 900)}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(extra_env=None):
    port = free_port()
    env = {**os.environ, "ISL_DATA_DIR": tempfile.mkdtemp(prefix="isl-e2e-p-"), "ISL_BACKUP_DAILY": "0", **(extra_env or {})}
    env.pop("ISL_ACCESS_CODE", None) if not extra_env or "ISL_ACCESS_CODE" not in extra_env else None
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port), "--no-download"], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://localhost:{port}"
    for _ in range(150):
        try:
            urllib.request.urlopen(base + "/api/health", timeout=1)
            return srv, base
        except Exception:
            time.sleep(0.2)
    srv.kill()
    raise RuntimeError("server did not start")


def api(base, method, path, body=None):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def seed(base, specs, rng, per=8):
    ids = []
    for i, spec in enumerate(specs):
        kind, pos = [("word", "pron"), ("word", "time"), ("phrase", None), ("word", "time"), ("word", "pron"), ("phrase", None)][i % 6]
        v = api(base, "POST", "/api/vocab", {"label": f"Sign {chr(65 + i)}", "kind": kind, "pos": pos})
        ids.append(v["id"])
        for _ in range(per):
            api(base, "POST", "/api/samples", {"label": v["id"], "frames": make_sample(spec, rng)})
    api(base, "POST", "/api/train", {"augment": 2})
    for _ in range(600):
        st = api(base, "GET", "/api/train/status")
        if not st["running"]:
            break
        time.sleep(0.3)
    return ids


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    results = []

    def check(name, cond, extra=""):
        results.append((name, bool(cond)))
        print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))

    srv, base = start_server()
    try:
        specs = make_sign_specs(6, seed=21)
        rng = np.random.default_rng(3)
        ids = seed(base, specs, rng)
        by_id = dict(zip(ids, specs))
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1400, "height": 900})
            # same speech engine on every OS (CI's Linux Chromium has no voices): one voice, records what is said
            ctx.add_init_script(FAKE_SPEECH % "[{name: 'Test voice', lang: 'en-IN', voiceURI: 'test'}]")
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(base + "/?nocam=1&nosw=1")
            page.wait_for_function("islApp.state.model.ready === true")
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3; islApp.state.settings.gapMs = 60000")
            spoken = lambda: page.evaluate("window.__spoken")  # noqa: E731

            # ---- speech without any installed voice: controls off, text-only note -------------------------
            mute = browser.new_context()
            mute.add_init_script(FAKE_SPEECH % "[]")
            mp = mute.new_page()
            mp.goto(base + "/?nocam=1&nosw=1")
            mp.wait_for_function("document.getElementById('speechNote').textContent.length > 0")
            check("no speech voices: speech controls disabled and explained, text still shown",
                  mp.is_disabled("#setSpeak") and mp.is_disabled("#btnSpeak") and "No speech voices" in mp.inner_text("#speechNote"),
                  mp.inner_text("#speechNote"))
            mute.close()

            # ---- persistent disclaimer -------------------------------------------------------------
            foot = page.locator("footer.foot")
            check("disclaimer footer visible, fixed and not dismissible",
                  foot.is_visible() and "Not a replacement for a qualified interpreter" in foot.inner_text()
                  and foot.evaluate("e => getComputedStyle(e).position") == "fixed" and foot.locator("button").count() == 0)

            # ---- confidence states -------------------------------------------------------------------
            def sign(sid):
                page.evaluate("f => islApp.feed(f)", make_sample(by_id[sid], rng))

            page.evaluate("islApp.state.settings.threshold = 0.0; islApp.state.settings.margin = 0; islApp.state.settings.novelConf = 99; islApp.state.settings.reject = 0; islApp.state.settings.novel = 99")
            sign(ids[0])
            page.evaluate("islApp.state.settings.threshold = 1.01")          # nothing can be confident now
            sign(ids[1])
            chips = page.locator("#chips .chip")
            check("confident chip normal, uncertain chip greyed with ?", chips.count() == 2
                  and "uncertain" not in (chips.nth(0).get_attribute("class") or "") and "uncertain" in chips.nth(1).get_attribute("class"))
            check("uncertain sign listed as unsure, not in the sentence",
                  "Unsure" in page.inner_text("#uncertainNote") and "Sign B" not in page.inner_text("#sentenceLive").replace("Sign B?", ""))
            page.check("#setSpeak")
            page.click("#btnFinish")
            page.wait_for_function("document.querySelectorAll('#history li:not(.muted)').length === 1")
            hist = page.locator("#history li").first.inner_text()
            said = spoken()
            check("uncertain sign excluded from spoken output", len(said) == 1 and "b" not in said[0].lower().replace("sign a", ""), str(said))
            check("history marks the unsure sign with ?", "[unsure: Sign B?]" in hist, hist)
            page.evaluate("islApp.state.settings.reject = 1.01")
            page.click("summary:has-text('Settings')")                         # the option lives in Settings
            page.check("#setFailLog")
            sign(ids[2])
            check("rejected sign is not added and says not understood",
                  page.locator("#chips .chip").count() == 0 and "not understood" in page.inner_text("#lastResult"))
            page.wait_for_timeout(300)
            fails = api(base, "GET", "/api/failures")
            check("opt-in failure log stored the rejection (landmarks only)", len(fails) == 1 and fails[0]["state"] == "rejected"
                  and "frames" not in fails[0])
            page.uncheck("#setFailLog")
            page.click("#btnRepeat")
            check("'Please repeat' shows and speaks a reply", "Please repeat" in page.inner_text("#replyBox") and "Please repeat" in spoken()[-1])
            page.evaluate("islApp.loadModel()")                                 # back to the server's thresholds

            # ---- vocabulary view & scenarios ------------------------------------------------------------
            page.click("#t-vocab")
            groups = page.locator("#vocabGroups .vgroup h3").all_inner_texts()
            n_items = page.locator("#vocabGroups .vlist li").count()
            check("vocabulary view lists exactly the trained signs, grouped", n_items == 6 and any("Pronouns" in g for g in groups)
                  and any("Days & time" in g for g in groups), f"{n_items} {groups}")
            page.click("#t-sign")
            opts = page.locator("#scenarioSel option").all_inner_texts()
            check("3 scenarios loadable", len(opts) == 3 and "Hospital front desk" in opts, str(opts))
            disabled = page.locator("#scenarioPhrases button[disabled]").count()
            check("phrases this vocabulary cannot sign are disabled and explained", disabled > 0
                  and "Cannot be signed" in page.locator("#scenarioPhrases button[disabled]").first.get_attribute("title"))

            # ---- display options, keyboard ----------------------------------------------------------------
            page.click("#btnLarge"); page.click("#btnContrast")
            check("large text + high contrast toggles", page.evaluate("document.documentElement.className").split() == ["large", "contrast"]
                  and page.get_attribute("#btnLarge", "aria-pressed") == "true")
            page.screenshot(path=str(SHOTS / "contrast_large.png"))
            page.click("#btnLarge"); page.click("#btnContrast")
            page.goto(base + "/?nocam=1&nosw=1")
            page.wait_for_function("islApp.state.model.ready === true")
            page.keyboard.press("Tab")
            check("first Tab reaches the skip link", page.evaluate("document.activeElement.className") == "skip")
            page.keyboard.press("Enter")
            check("skip link moves focus to the main content", page.evaluate("document.activeElement.id") == "main")
            page.focus("#t-translate"); page.keyboard.press("ArrowRight")
            check("arrow keys move between tabs", page.get_attribute("#t-sign", "aria-selected") == "true"
                  and page.evaluate("document.activeElement.id") == "t-sign" and page.is_visible("#tab-sign"))
            outline = page.evaluate("getComputedStyle(document.activeElement).outlineStyle")
            check("focused control has a visible focus outline", outline not in ("none", ""), outline)

            # ---- onboarding -------------------------------------------------------------------------------
            page.goto(base + "/?nocam=1&nosw=1&intro=1")
            page.wait_for_selector("#onboard:not(.hidden)")
            titles = [page.inner_text("#obTitle")]
            page.click("#obNext"); titles.append(page.inner_text("#obTitle"))
            check("camera check shown in the set-up step", "Camera is off" in page.inner_text("#obCheck"))
            page.click("#obNext"); titles.append(page.inner_text("#obTitle"))
            page.click("#obNext")
            check("3-screen introduction", [t[:6] for t in titles] == ["1 of 3", "2 of 3", "3 of 3"] and page.is_hidden("#onboard"), str(titles))

            # ---- consented recording session + withdrawal ----------------------------------------------------
            page.goto(base + "/?nocam=1&nosw=1")
            page.wait_for_function("islApp.state.model.ready === true")
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3")
            page.click("#t-session")
            page.click("#btnNewSigner")
            check("no signer without the consent box", "S-" not in page.inner_text("#newSignerOut"))
            page.check("#sgConsent"); page.select_option("#sgHand", "left"); page.click("#btnNewSigner")
            page.wait_for_function("document.getElementById('newSignerOut').textContent.includes('S-')")
            signer = page.inner_text("#newSignerOut").split("Signer ID ")[1].split(" ")[0]
            page.fill("#sesTakes", "2")
            page.click("#btnSesStart")
            page.wait_for_selector("#sesBox:not([hidden])")
            first = page.evaluate("islApp.sessions.active()") and page.inner_text("#sesSign")
            sid0 = ids[sorted(range(6), key=lambda i: f"Sign {chr(65 + i)}")[0]]
            page.evaluate("f => islApp.feed(f)", make_sample(by_id[sid0], rng))
            page.wait_for_function("!document.getElementById('btnTakeAccept').disabled")
            page.click("#btnTakeReject")
            page.wait_for_function("document.getElementById('btnTakeAccept').disabled")
            for _ in range(2):
                page.evaluate("f => islApp.feed(f)", make_sample(by_id[sid0], rng))
                page.wait_for_function("!document.getElementById('btnTakeAccept').disabled")
                page.click("#btnTakeAccept")
                page.wait_for_function("document.getElementById('btnTakeAccept').disabled")
            page.wait_for_function(f"document.getElementById('sesSign').textContent !== {json.dumps(first)}")
            sessions = api(base, "GET", "/api/sessions")
            check("session: reject + 2 accepted takes, moved to the next sign",
                  sessions[0]["accepted"] == {sid0: 2} and sessions[0]["rejected"] == {sid0: 1} and sessions[0]["index"] == 1, str(sessions[0])[:200])
            page.click("#btnSesStop")
            page.reload(); page.wait_for_function("islApp.state.model.ready === true")
            page.click("#t-session")
            page.wait_for_function("document.querySelectorAll('#sesResume option').length === 2")
            page.select_option("#sesResume", index=1)
            chosen = page.input_value("#sesResume")
            page.evaluate("islApp.sessions.refresh()")                       # a late list refresh (CI hit this race)
            check("a list refresh keeps the session the operator picked", chosen and page.input_value("#sesResume") == chosen)
            page.click("#btnSesResume")
            page.wait_for_selector("#sesBox:not([hidden])")
            check("interrupted session resumes at sign 2", "sign 2 of 6" in page.inner_text("#sesProgress"), page.inner_text("#sesProgress"))
            page.fill("#wdId", signer)
            page.once("dialog", lambda d: d.accept())
            page.click("#btnWithdraw")
            page.wait_for_function("document.getElementById('wdOut').textContent.includes('Deleted')")
            check("withdraw deletes the signer's recordings and session", "Deleted 2 recordings, 1 sessions" in page.inner_text("#wdOut"),
                  page.inner_text("#wdOut"))

            # ---- responsive layouts + accessibility audit --------------------------------------------------------
            axe = Axe()
            for name, (w, h) in VIEWPORTS.items():
                p2 = browser.new_page(viewport={"width": w, "height": h})
                p2.goto(base + "/?nocam=1&nosw=1")
                p2.wait_for_function("islApp.state.model.ready === true")
                worst = []
                for tab in ("translate", "sign", "vocab", "teach", "session"):
                    p2.click(f"#t-{tab}")
                    over = p2.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                    if over > 1:
                        worst.append(f"{tab}: {over}px horizontal overflow")
                    res = axe.run(p2)
                    for v in res.response["violations"]:
                        if v["impact"] in ("serious", "critical"):
                            worst.append(f"{tab}: {v['id']} ({v['impact']}, {len(v['nodes'])}x) {v['nodes'][0]['target']}")
                    if tab in ("translate", "teach") or name == "desktop":
                        p2.screenshot(path=str(SHOTS / f"{name}_{tab}.png"), full_page=(name != "desktop" and tab == "teach"))
                check(f"{name} {w}x{h}: no horizontal overflow, no serious/critical axe issues", not worst, "; ".join(worst)[:600])
                p2.close()

            # ---- offline app shell (service worker) + installability -------------------------------------------------
            ctx2 = browser.new_context(viewport={"width": 1000, "height": 800})
            p3 = ctx2.new_page()
            p3.goto(base + "/?nocam=1")
            p3.wait_for_function("navigator.serviceWorker && navigator.serviceWorker.ready.then(() => true)")
            p3.reload()
            p3.wait_for_function("!!navigator.serviceWorker.controller", timeout=15000)
            check("service worker registered and controls the page", p3.evaluate("!!navigator.serviceWorker.controller"))
            cdp = ctx2.new_cdp_session(p3)
            inst = cdp.send("Page.getInstallabilityErrors")
            check("Chromium reports no installability errors (manifest, icons, service worker)", inst.get("installabilityErrors") == [], str(inst)[:300])
            ctx2.set_offline(True)
            p3.reload()
            p3.wait_for_selector("#main", timeout=10000)
            check("app shell loads from the cache while offline", "ISL Translator" in p3.title() and p3.is_visible("footer.foot")
                  and p3.evaluate("typeof window.islApp") == "object")
            ctx2.set_offline(False)
            ctx2.close()

            check("no JS errors in the console", not [e for e in errors if "401" not in e], "; ".join(errors)[:300])
            browser.close()
    finally:
        srv.terminate()
        srv.wait(10)

    # ---- access code (separate server) ---------------------------------------------------------------------------------
    srv, base = start_server({"ISL_ACCESS_CODE": "pilot-code-123"})
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(base + "/?nocam=1&nosw=1")
            page.wait_for_selector("#login:not(.hidden)")
            check("access code asked for before any data loads", page.locator(".sign").count() == 0)
            page.fill("#loginCode", "wrong"); page.click("#loginForm button[type=submit]")
            page.wait_for_function("document.getElementById('loginErr').textContent.length > 0")
            check("wrong code refused", "Wrong access code" in page.inner_text("#loginErr"))
            page.fill("#loginCode", "pilot-code-123"); page.click("#loginForm button[type=submit]")
            page.wait_for_selector("#login.hidden", state="attached")
            page.wait_for_function("document.querySelectorAll('.sign').length > 0")
            check("right code unlocks the app", page.locator(".sign").count() >= 22)
            browser.close()
    finally:
        srv.terminate()
        srv.wait(10)

    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
