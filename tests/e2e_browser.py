"""End-to-end browser test.

Starts the real server on a temp data dir, opens the real UI in headless Chromium
(`?nocam=1` test mode) and drives record -> train -> translate through the page, feeding
synthetic landmark frames into the same pipeline the live camera uses.

Run:  python tests/e2e_browser.py
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic import make_sample, make_sign_specs  # noqa: E402

SIGNS = ["1", "2", "5", "thank_you", "may_i_go_out", "yes", "no", "please_repeat"]
PER_SIGN = 12


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("server did not start")


def main():
    port = free_port()
    data_dir = tempfile.mkdtemp(prefix="isl-e2e-")
    env = {**os.environ, "ISL_DATA_DIR": data_dir, "ISL_BACKUP_DAILY": "0"}
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    results = []

    def check(name, cond, extra=""):
        results.append((name, bool(cond)))
        print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))

    try:
        wait_up(base + "/api/health")
        specs = make_sign_specs(len(SIGNS))
        rng = np.random.default_rng(11)

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(base + "/?nocam=1")
            page.wait_for_selector(".sign", state="attached")

            check("vocab renders (22 default signs)", page.locator(".sign").count() == 22)
            check("model pill says not trained", "not trained" in page.inner_text("#pillModel"))

            # permissive hand-raise line: synthetic wrists sit at varying heights
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3")

            # ---- teach: record through the UI path ---------------------------------
            page.click('[data-tab="teach"]')
            page.fill("#recCount", str(PER_SIGN))
            for sid, spec in zip(SIGNS, specs):
                page.evaluate("id => islApp.startRecording(id)", sid)
                for _ in range(PER_SIGN):
                    page.evaluate("f => islApp.feed(f)", make_sample(spec, rng))
            counts = page.evaluate("islApp.state.vocab.map(v => [v.id, v.samples])")
            got = {k: v for k, v in counts if k in SIGNS}
            check("recorded 12 samples for every sign", all(v == PER_SIGN for v in got.values()), str(got))
            check("recording auto-stopped", page.evaluate("islApp.state.rec === null"))

            # ---- train through the UI ------------------------------------------------
            page.click("#btnTrain")
            page.wait_for_function("document.getElementById('pillModel').textContent.includes('8 signs')", timeout=240000)
            rep = page.inner_text("#report")
            check("training report shows accuracy", "%" in rep and "cross-validated" in rep, rep[:80].replace("\n", " "))
            check("model pill ready", "8 signs" in page.inner_text("#pillModel"))

            # ---- translate: continuous signing -----------------------------------------
            page.click('[data-tab="translate"]')
            page.evaluate("islApp.state.settings.gapMs = 900")
            # this test checks segmentation and sentence assembly, so every recognised sign counts as confident here;
            # the confident / uncertain / not-understood states are tested in e2e_pilot.py
            page.evaluate("Object.assign(islApp.state.settings, {threshold: 0, margin: 0, novelConf: 99, reject: 0, novel: 99})")
            test_rng = np.random.default_rng(2024)
            by_id = dict(zip(SIGNS, specs))

            def sign(sid):
                page.evaluate("f => islApp.feed(f)", make_sample(by_id[sid], test_rng))

            def hold(sid, n=24):
                """Fingerspelling: one handshape held still (~0.8 s), as a person spells a letter or digit."""
                f = [x for x in make_sample(by_id[sid], test_rng) if x.get("l") or x.get("r")][4]
                jitter = lambda v: None if v is None else [c + float(test_rng.normal(0, 0.001)) for c in v]
                page.evaluate("f => islApp.feed(f)", [{"l": jitter(f.get("l")), "r": jitter(f.get("r")), "p": f.get("p")}
                                                      for _ in range(n)])

            # Words & sentences mode never answers with a digit or letter: those are fingerspelled
            for sid in ["1", "2", "5"]:
                sign(sid)
            kinds = page.evaluate("islApp.state.tokens.map(t => t.kind)")
            check("words mode never turns a sign into a digit/letter", not {"digit", "letter"} & set(kinds), str(kinds))
            page.evaluate("islApp.state.tokens = []")

            page.check("#modeSpell", force=True)
            check("fingerspell switch turns on hold detection", page.evaluate("islApp.state.settings.spell === true"))
            for sid in ["1", "2", "5"]:
                hold(sid)
            chips = page.locator("#chips .chip").all_inner_texts()
            check("3 digit signs fingerspelled as chips", len(chips) == 3, str(chips))
            page.wait_for_function("document.getElementById('sentenceLive').textContent.length > 0")
            page.click("#btnFinish")
            page.wait_for_function("document.querySelectorAll('#history li:not(.muted)').length === 1")
            first = page.locator("#history li").first.inner_text()
            check("digits merged into one number", first.startswith("125."), first)
            page.check("#modeWords", force=True)
            check("words switch turns hold detection off", page.evaluate("islApp.state.settings.spell === false"))

            sign("thank_you")
            sign("may_i_go_out")
            page.wait_for_function("document.querySelectorAll('#history li:not(.muted)').length === 2", timeout=8000)
            second = page.locator("#history li").first.inner_text()
            check("sentence auto-finalised after a pause", second.startswith("Thank you. May I go out?"), second)

            # accuracy over a batch of fresh signings in random order
            words = [x for x in SIGNS if not x.isdigit()]       # digits are covered by fingerspelling above
            order = list(test_rng.permutation(len(words) * 4) % len(words))
            hits = 0
            for k in order:
                sid = words[k]
                page.evaluate("islApp.state.tokens = []")
                sign(sid)
                toks = page.evaluate("islApp.state.tokens.map(t => t.id)")
                hits += toks == [sid]
            acc = hits / len(order)
            check("UI-level recognition accuracy >= 90% on fresh signings", acc >= 0.9, f"{hits}/{len(order)}")

            # recognition debug view: what the model was given and why it decided
            page.evaluate("islApp.state.settings.debug = true")
            sign(words[0])
            dbg = page.locator("#lastResult .debugline").inner_text() if page.locator("#lastResult .debugline").count() else ""
            check("debug view shows frames, hands, novelty and margin",
                  "frames sent" in dbg and "novelty" in dbg and "margin" in dbg and "mode words" in dbg, dbg[:120])
            page.evaluate("islApp.state.settings.debug = false")

            # hands that never raise produce nothing
            page.evaluate("islApp.state.tokens = []")
            page.evaluate("f => islApp.feed(f)", [{"l": None, "r": None, "p": None}] * 40)
            check("idle camera triggers no recognition", page.evaluate("islApp.state.tokens.length === 0"))

            # onboarding checklist, system check and the guided record queue
            check("getting-started card hides once trained and used", page.locator("#modelHint.hidden").count() == 1)
            page.click("summary:has-text('Settings')")
            page.click("#btnDiag")
            page.wait_for_function("document.querySelectorAll('#diag li').length >= 8")
            diag = page.inner_text("#diag")
            check("system check reports server, data folder and model", "Server v" in diag and "Data folder writable" in diag and "Model trained on 8 signs" in diag, diag[:120].replace("\n", " | "))
            page.click('[data-tab="teach"]')
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3")
            page.fill("#recCount", "3")
            for sid in ["4", "6"]:
                page.check(f'.sign[data-id="{sid}"] .qsel')
            check("two signs ticked for the queue", "2 ticked" in page.inner_text("#queueInfo"))
            page.click("#btnQueue")
            order = []
            extra = make_sign_specs(10)[8:10]
            for spec in extra:
                # wait for the NEXT sign's recording (on a slow machine the previous one may still be saving)
                page.wait_for_function("prev => islApp.state.rec !== null && islApp.state.rec.label !== prev",
                                       arg=order[-1] if order else None, timeout=15000)
                order.append(page.evaluate("islApp.state.rec.label"))
                for _ in range(3):
                    page.evaluate("f => islApp.feed(f)", make_sample(spec, test_rng))
            page.wait_for_function("document.getElementById('queueInfo').textContent.includes('ticked')")
            have = page.evaluate("Object.fromEntries(islApp.state.vocab.filter(v => ['4','6'].includes(v.id)).map(v => [v.id, v.samples]))")
            check("record queue recorded both signs one after the other", order == ["4", "6"] and have == {"4": 3, "6": 3}, f"{order} {have}")

            page.screenshot(path=str(ROOT / "tests" / "ui_translate.png"))
            page.click('[data-tab="teach"]')
            page.screenshot(path=str(ROOT / "tests" / "ui_teach.png"), full_page=True)

            check("no JS errors in the console", not errors, "; ".join(errors)[:300])
            browser.close()
    finally:
        srv.terminate()
        try:
            srv.wait(5)
        except Exception:
            srv.kill()

    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
