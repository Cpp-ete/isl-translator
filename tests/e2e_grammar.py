"""Browser end-to-end test for the ISL grammar layer: starter packs, word order, question and
negation markers (head shake / raised brows), and fingerspelling through the real UI.

Run:  python tests/e2e_grammar.py
"""
import math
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
from synthetic import ASPECT, BODY_C, hand_points, make_sample, make_sign_specs  # noqa: E402

WORDS = ["w_you", "w_name", "w_what", "w_i", "w_understand", "w_happy", "w_water", "w_drink"]
LETTERS = {"letter_a": [0, 1.2, 1.2, 1.2, 1.2], "letter_b": [1.0, 0, 0, 0, 0], "letter_c": [0.5, 0.6, 0.6, 0.6, 0.6],
           "letter_d": [1.0, 0, 1.2, 1.2, 1.2]}
PER = 12


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_up(url):
    for _ in range(100):
        try:
            urllib.request.urlopen(url, timeout=1); return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("server did not start")


def pose_row(nose_dx=0.0):
    c = BODY_C
    pts = [c + [nose_dx, -0.25], c + [-0.17, 0], c + [0.17, 0], c + [-0.2, 0.22], c + [0.2, 0.22], c + [-0.2, 0.5], c + [0.2, 0.5]]
    return [float(v) for p in pts for v in (p[0], p[1], 0.0)]


def letter_frames(curls, rng, n=24):
    out = []
    for _ in range(n):
        h = hand_points([c + rng.normal(0, 0.03) for c in curls]).copy()
        h[:, :2] += BODY_C + [0.12, 0.05] + rng.normal(0, 0.002, 2)
        out.append({"l": None, "r": [float(v) for v in h.reshape(-1)], "p": pose_row(), "b": 0.05})
    return out


def tag(frames, brow=0.05, shake=False):
    """Add eyebrow score and (optionally) a head shake to a synthetic sign."""
    out = []
    for i, f in enumerate(frames):
        f = dict(f)
        f["b"] = brow if (f.get("l") or f.get("r")) else 0.05
        if shake and (f.get("l") or f.get("r")):
            f["p"] = pose_row(0.04 * math.sin(i / 2.2))
        out.append(f)
    return out


def main():
    port = free_port()
    env = {**os.environ, "ISL_DATA_DIR": tempfile.mkdtemp(prefix="isl-e2e-g-"), "ISL_BACKUP_DAILY": "0"}
    srv = subprocess.Popen([sys.executable, "run.py", "--port", str(port)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    results = []

    def check(name, cond, extra=""):
        results.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))

    try:
        wait_up(base + "/api/health")
        specs = dict(zip(WORDS, make_sign_specs(len(WORDS), seed=5)))
        rng = np.random.default_rng(3)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(base + "/?nocam=1")
            page.wait_for_selector(".sign", state="attached")
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3")

            page.click('[data-tab="teach"]')
            page.click('button[data-pack="classroom_words"]')
            page.wait_for_function("islApp.state.vocab.length === 22 + 54")
            page.click('button[data-pack="alphabet"]')
            page.wait_for_function("islApp.state.vocab.length === 22 + 54 + 26")
            check("starter packs add 54 words + 26 letters via the UI", True)
            page.fill("#signFilter", "water")
            check("sign search filters the list", page.locator(".sign").count() == 1)
            page.fill("#signFilter", "")

            page.fill("#recCount", str(PER // 2))
            for sid in [*WORDS, *LETTERS]:                 # two different people record every sign
                for who in ("amit", "priya"):
                    page.fill("#signerName", who)
                    page.evaluate("id => islApp.startRecording(id)", sid)
                    for _ in range(PER // 2):
                        if sid in LETTERS:
                            page.evaluate("f => islApp.feed(f)", letter_frames(LETTERS[sid], rng))
                        else:
                            page.evaluate("f => islApp.feed(f)", tag(make_sample(specs[sid], rng)))
            have = page.evaluate("Object.fromEntries(islApp.state.vocab.filter(v => v.samples).map(v => [v.id, v.samples]))")
            check("words and held letters recorded", all(have.get(k) == PER for k in [*WORDS, *LETTERS]), str(have))

            page.click("#btnTrain")
            page.wait_for_function("document.getElementById('pillModel').textContent.includes('12 signs')", timeout=240000)
            check("report shows macro F1 and a per-sign F1 table", "Macro F1" in page.inner_text("#report") and page.locator(".f1tab tr").count() == 13)
            check("report shows unseen-signer accuracy", "Unseen-signer accuracy" in page.inner_text("#report"))
            check("trained on 12 signs", True, page.inner_text("#report")[:40].replace("\n", " "))

            page.click('[data-tab="translate"]')
            page.evaluate("islApp.state.settings.gapMs = 600")
            # grammar is under test here, so every recognised sign counts as confident (states: see e2e_pilot.py)
            page.evaluate("Object.assign(islApp.state.settings, {threshold: 0, margin: 0, novelConf: 99, reject: 0, novel: 99})")

            def say(sid, **kw):
                page.evaluate("f => islApp.feed(f)", tag(make_sample(specs[sid], rng), **kw))

            def finish():
                page.click("#btnFinish")
                page.wait_for_function("document.querySelectorAll('#history li:not(.muted)').length > %d" % finish.n)
                finish.n += 1
                import re
                return re.sub(r"\d{1,2}:\d{2}:\d{2}\s?[AP]M$", "", page.locator("#history li").first.inner_text()).strip()
            finish.n = 0

            for sid in ["w_you", "w_name", "w_what"]:
                say(sid)
            check("YOU NAME WHAT -> 'What is your name?'", finish() == "What is your name?")

            say("w_i"); say("w_water"); say("w_drink")
            t = finish()
            check("I WATER DRINK (SOV) -> 'I drink water.'", t == "I drink water.", t)

            say("w_i"); say("w_understand", shake=True)
            t = finish()
            check("head shake while signing -> negation", t == "I do not understand.", t)

            say("w_you"); say("w_happy", brow=0.7)
            t = finish()
            check("raised eyebrows -> yes/no question", t == "Are you happy?", t)

            # English -> sign: plan in ISL order, replay recordings on the canvas
            page.click('[data-tab="sign"]')
            page.fill("#signText", "I drink water.")
            page.click("#btnShowSigns")
            page.wait_for_function("document.getElementById('signGloss').textContent.includes('I WATER DRINK')")
            check("English is reordered to ISL gloss (I WATER DRINK)", True)
            page.wait_for_function("document.getElementById('signCaption').textContent === 'Done.'", timeout=20000)
            check("every planned sign was replayed from recordings", page.evaluate("islApp.state.lastPlayed") == 3)
            page.fill("#signText", "What is your name?")
            page.click("#btnShowSigns")
            page.wait_for_function("document.getElementById('signGloss').textContent.includes('YOU NAME WHAT')")
            check("question word moves to the end (YOU NAME WHAT)", "raise eyebrows" in page.inner_text("#signGloss"))
            page.click('[data-tab="translate"]')

            # correct a wrong recognition and learn from it
            say("w_water")
            page.locator("#chips .chip").first.click()
            page.select_option("#fixSel", "w_drink")
            before = page.evaluate("islApp.state.vocab.find(v => v.id === 'w_drink').samples")
            page.click("#fixLearn")
            page.wait_for_function("islApp.state.vocab.find(v => v.id === 'w_drink').samples === %d" % (before + 1))
            check("tapping a chip corrects it and stores the signing as a new recording",
                  page.evaluate("islApp.state.tokens[0].id") == "w_drink")
            page.evaluate("islApp.state.tokens = []")
            page.click("#btnClear")

            # history is saved on the server and survives a reload
            n = page.locator("#history li:not(.muted)").count()
            page.reload()
            page.wait_for_selector(".sign", state="attached")
            page.wait_for_function("document.querySelectorAll('#history li:not(.muted)').length === %d" % n)
            check("conversation history survives a page reload", n == 4 and page.locator("#history li").last.inner_text().startswith("What is your name?"), str(n))
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3; islApp.state.settings.gapMs = 600")

            # personal calibration: a signer with small head movements
            page.evaluate("islApp.state.settings.face = true; islApp.startCalibration()")
            neutral = [{"l": None, "r": None, "p": pose_row(0.0008 * ((i * 7) % 5 - 2)), "b": 0.08} for i in range(120)]
            shake = [{"l": None, "r": None, "p": pose_row(0.34 * 0.025 * math.sin(i / 3)), "b": 0.08} for i in range(130)]
            nod = []
            for i in range(130):
                row = pose_row(); row[1] += 0.34 * 0.025 * math.sin(i / 3)
                nod.append({"l": None, "r": None, "p": row, "b": 0.08})
            brow = [{"l": None, "r": None, "p": pose_row(), "b": 0.08 + 0.5 * (0.5 + 0.5 * math.sin(i / 4))} for i in range(130)]
            for part in (neutral, shake, nod, brow):
                page.evaluate("f => islApp.feed(f, {tail: 0})", [{**f, "p": f["p"]} for f in part])
            page.wait_for_function("document.getElementById('calibNote').textContent.includes('Using your calibration')")
            check("calibration wizard finishes and applies thresholds", True, page.inner_text("#calibPrompt")[:90].replace("\n", " "))
            page.evaluate("islApp.state.settings.face = false")
            page.evaluate("islApp.segmenter.reset()")
            page.evaluate("islApp.state.settings.raiseLine = 3; islApp.segmenter.opts.raiseLine = 3")
            say("w_i"); say("w_understand", shake=True)
            check("sign still segmented normally after calibration", page.evaluate("islApp.state.tokens.length") == 2)
            page.click("#btnClear")

            # fingerspelling: switch mode, hold each letter, lower hand between letters
            page.evaluate("islApp.state.settings.spell = true")
            for sid in ["letter_a", "letter_b", "letter_d"]:
                page.evaluate("f => islApp.feed(f, {tail: 12})", letter_frames(LETTERS[sid], rng, 20))
            toks = page.evaluate("islApp.state.tokens.map(t => t.id)")
            check("three held letters -> three letter tokens", toks == ["letter_a", "letter_b", "letter_d"], str(toks))
            t = finish()
            check("letters merge into one fingerspelled word", "Abd" in t, t)
            page.evaluate("islApp.state.settings.spell = false")

            # a moving sign is not a letter in spelling mode (no accidental letters)
            page.evaluate("islApp.state.settings.spell = true; islApp.state.tokens = []")
            say("w_water")
            check("moving sign yields no letter in spelling mode", page.evaluate("islApp.state.tokens.length") == 0)

            check("no JS errors in the console", not errors, "; ".join(errors)[:300])
            browser.close()
    finally:
        srv.terminate()
        try:
            srv.wait(5)
        except Exception:
            srv.kill()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
