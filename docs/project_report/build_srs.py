"""Project Report in SRS format (IEEE 830 structure): requirements, UML, estimation, testing and results.

Same look as the lab records (cover from docs/lab10/Lab10_record_template.docx, Times New Roman 12, Table Grid with
a grey bold header). Every measured number is read from the result files at build time:
  docs/project_report/results.json   (tests, coverage, load test, static analysis, defects - collect_results.py)
  reports/eval.json, reports/audit/eval_*.json   (held-out recognition results)
  the source tree           (size for the estimation)
Figures: docs/lab11/figures (UML diagrams from the team's StarUML export, flowcharts) and docs/project_report/screenshots.

    python docs/project_report/build_srs.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TEMPLATE = ROOT / "docs" / "lab10" / "Lab10_record_template.docx"
OUT = HERE / "ISL_Translator_Project_Report_SRS.docx"
L10 = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
S10 = L10["sections"]
EV = json.loads((ROOT / "reports" / "eval.json").read_text(encoding="utf-8"))
AUD = ROOT / "reports" / "audit"
EVB = json.loads((AUD / "eval_cnn_before.json").read_text(encoding="utf-8"))
CFG = (ROOT / "backend" / "config.py").read_text(encoding="utf-8")
VERSION = CFG.split('VERSION = "')[1].split('"')[0]
FONT = "Times New Roman"
FIG = {"uml": ROOT / "docs" / "lab11" / "figures", "shots": HERE / "screenshots"}

doc = Document(str(TEMPLATE))
body = doc.element.body
paras = doc.paragraphs
aim_i = next(i for i, p in enumerate(paras) if p.text.strip() == "Aim:")
for p in paras[:aim_i]:
    t = p.text.strip()
    if t == "Lab 10 Assignment":
        p.runs[0].text = "Project Report"
        for r in p.runs[1:]:
            r.text = ""
    elif t.startswith("Software Testing of the ISL Translator"):
        p.runs[0].text = ("Software Requirements Specification: Indian Sign Language (ISL) Translator - "
                          "a limited-vocabulary word and sentence translator")
        for r in p.runs[1:]:
            r.text = ""
anchor = paras[aim_i - 1]._p
removing = False
for el in list(body):
    if el is anchor:
        removing = True
        continue
    if removing and el.tag != qn("w:sectPr"):
        body.remove(el)


# ---- helpers (same as the lab records) ------------------------------------------------------------------------
def _run(p, text, bold=None, size=None, italic=None):
    r = p.add_run(text)
    r.font.name = FONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if bold is not None:
        r.bold = bold
    if italic:
        r.italic = True
    if size:
        r.font.size = Pt(size)
    return r


def heading(text, size=12, before=8):
    p = doc.add_paragraph()
    _run(p, text, bold=True, size=size)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    return p


def text(t, size=None, after=4, keep=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.keep_with_next = keep
    for s, b in ([(t, False)] if isinstance(t, str) else t):
        _run(p, s, bold=b or None, size=size)
    p.paragraph_format.space_after = Pt(after)
    return p


def bullet(parts):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for s, b in ([(parts, False)] if isinstance(parts, str) else parts):
        _run(p, s, bold=b or None, size=12)
    p.paragraph_format.space_after = Pt(1)


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def table(headers, rows, widths, size=10.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
    for c, v, w in zip(t.rows[0].cells, headers, widths):
        c.width = Inches(w)
        c.paragraphs[0].paragraph_format.space_after = Pt(0)
        c.paragraphs[0].paragraph_format.keep_with_next = True
        _run(c.paragraphs[0], str(v), bold=True, size=size)
        _shade(c, "D9D9D9")
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for vals in rows:
        r = t.add_row()
        r._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for c, v, w in zip(r.cells, vals, widths):
            c.width = Inches(w)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            _run(c.paragraphs[0], str(v), size=size)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


FIGNO = [0]


def figure(path: Path, caption, width):
    FIGNO[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _run(c, f"Fig {FIGNO[0]}: {caption}", size=10, italic=True)
    c.paragraph_format.space_after = Pt(8)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ---- measured inputs ---------------------------------------------------------------------------------------------
def sloc(p: Path) -> int:
    n, in_doc = 0, False
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if p.suffix == ".py":
            if t.startswith(('"""', "'''")):
                if not (len(t) > 3 and t.endswith(t[:3])):
                    in_doc = not in_doc
                continue
            if in_doc or not t or t.startswith("#"):
                continue
        elif p.suffix in (".js", ".mjs") and (not t or t.startswith("//")):
            continue
        elif not t:
            continue
        n += 1
    return n


SIZE = {
    "Backend (Python, FastAPI)": sum(sloc(f) for f in (ROOT / "backend").glob("*.py")),
    "Front end (JavaScript)": sum(sloc(f) for f in (ROOT / "frontend" / "js").glob("*.js")),
    "Front end (HTML, CSS)": sloc(ROOT / "frontend" / "index.html") + sum(sloc(f) for f in (ROOT / "frontend" / "css").glob("*.css")),
    "Scripts (import, evaluation, tools)": sum(sloc(f) for f in (ROOT / "scripts").rglob("*.py")) +
    sum(sloc(f) for f in (ROOT / "scripts").rglob("*.mjs")),
}
TEST_SLOC = sum(sloc(f) for f in (ROOT / "tests").glob("*.py")) + sum(sloc(f) for f in (ROOT / "tests").glob("*.mjs"))
KLOC = sum(SIZE.values()) / 1000
APP = (ROOT / "backend" / "app.py").read_text(encoding="utf-8")
EP = [ln.split('("')[1].split('"')[0] for ln in APP.splitlines() if ln.strip().startswith(("@app.get(", "@app.post(", "@app.delete("))]
sess, phot = EV["by_split"]["session"], EV["by_split"]["sample"]
sessb = EVB["by_split"]["session"]
raw = L10["raw"]

# ---- cover: "Submitted by" block under the title (as in the lab records) -----------------------------------------
sub = doc.add_paragraph()
_run(sub, "Submitted by:", bold=True, size=12)
sub.paragraph_format.space_before = Pt(6)
sub.paragraph_format.space_after = Pt(3)
sub.paragraph_format.keep_with_next = True
table(["Name", "Registration No."], L10["cover"]["members"], [3.0, 2.2], size=12)
dt = doc.add_paragraph()
_run(dt, "Date: ", bold=True, size=12)
_run(dt, L10["cover"]["date"], size=12)
dt.paragraph_format.space_after = Pt(4)

# ---- configured values read from the delivered code (section 3) ---------------------------------------------------
import re as _re
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from backend import config as _config, people as _people  # noqa: E402
TH = json.loads((ROOT / "data" / "models" / "thresholds.json").read_text(encoding="utf-8"))
raw_ft = json.loads((AUD / "final_train.json").read_text(encoding="utf-8"))
_SEG = (ROOT / "frontend" / "js" / "segmenter.js").read_text(encoding="utf-8")
_FS = (ROOT / "frontend" / "js" / "fingerspell.js").read_text(encoding="utf-8")


def _cfg(name):
    return getattr(_config, name)


def _ppl(name):
    return getattr(_people, name)


def _js(name, src=_SEG):
    return _re.search(rf"\b{name}:\s*([\d.]+)", src).group(1)


def _fs(name):
    return _js(name, _FS)


_AREA = {"login": "Access", "logout": "Access", "health": "Status", "diagnostics": "Status", "model": "Training",
         "train": "Training", "vocab": "Vocabulary", "packs": "Vocabulary", "samples": "Samples", "provenance": "Samples",
         "consent": "Signers and sessions", "signers": "Signers and sessions", "sessions": "Signers and sessions",
         "failures": "Failure log", "predict": "Recognition and translation", "translate": "Recognition and translation",
         "text-to-sign": "Recognition and translation", "demo": "Recognition and translation",
         "scenarios": "Recognition and translation", "history": "History", "export": "Data exchange",
         "import": "Data exchange", "import-folder": "Data exchange"}
_groups: dict[str, list[str]] = {}
for _m, _p in _re.findall(r'^\s*@app\.(get|post|delete)\("([^"]+)"', APP, _re.M):
    _groups.setdefault(_AREA[_p.split("/")[2]], []).append(f"{_m.upper()} {_p}")
EP_GROUPS = [[a, ", ".join(v)] for a, v in _groups.items()]

# ---- 0. abstract ---------------------------------------------------------------------------------------------------
heading("Abstract")
text(f"This report specifies, designs, estimates and tests the ISL Translator (version {VERSION}), a web application "
     "that recognises isolated Indian Sign Language signs from a camera and turns them into English text and speech, "
     "and replays English sentences as signs. Hand and body landmarks are extracted in the browser; a Python server "
     "classifies each sign with a temporal convolutional network and builds English sentences with grammar rules. "
     f"The shipped model knows 106 signs (71 words and phrases, 35 letters and digits). On recording sessions it never "
     f"saw, fed exactly what the live app sends, it recognises {100 * sess['top1']:.1f}% of word signs first time "
     f"({100 * sess['top3']:.1f}% in its top three). It is a limited-vocabulary assistive aid, not a full ISL "
     "translator or an interpreter.")

# ---- 1. introduction -----------------------------------------------------------------------------------------------
heading("1. Introduction", 13)
heading("1.1 Purpose")
text("This Software Requirements Specification (SRS) describes what the ISL Translator must do, the constraints it "
     "works under, its design (UML), the estimated effort, and how it was tested, with measured results. It is "
     "written for the project team, the course instructors and anyone extending the system.")
heading("1.2 Scope")
text("The ISL Translator helps a Deaf ISL signer and a hearing person exchange short, routine messages. In scope: "
     "recognising taught isolated signs (words, phrases, fingerspelled letters and digits), building simple English "
     "sentences, speech output, English-to-sign replay, teaching and training new signs, consented recording "
     "sessions, and accessibility. Out of scope: natural continuous signing, open vocabulary, facial grammar beyond "
     "head shake/nod/raised brows, and medical, legal, exam, emergency or financial use.")
heading("1.3 Definitions and acronyms")
table(["Term", "Meaning"], [
    ["ISL", "Indian Sign Language"],
    ["Sign / gloss", "One isolated ISL sign / its written label, e.g. HELLO"],
    ["Landmarks", "Coordinates of 21 points per hand and 7 upper-body points found by MediaPipe in each video frame"],
    ["Segment", "The frames of one sign, from raising the hands to lowering them (cut by the segmenter)"],
    ["Fingerspelling", "Spelling a name or number letter by letter with static handshapes"],
    ["CNN", "Convolutional neural network; here a temporal 1D-CNN over the landmark sequence"],
    ["Held-out session", "A recording session none of whose clips was used for training (proxy for a new signer)"],
    ["Top-1 / Top-3", "Share of signs whose correct label is the first / among the first three guesses"],
    ["F1", "Harmonic mean of precision and recall for one sign; macro-F1 = mean over signs"],
    ["SLOC, FP, COCOMO", "Source lines of code; function points; constructive cost model (estimation)"],
], [1.6, 4.9])
heading("1.4 References")
for r in ["IEEE Std 830-1998, Recommended Practice for Software Requirements Specifications.",
          "Sridhar et al., INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition, ACM MM 2020 (CC BY 4.0).",
          "Google MediaPipe Tasks: Hand Landmarker, Pose Landmarker (web and Python).",
          "B. W. Boehm, Software Engineering Economics (COCOMO), 1981; A. J. Albrecht, function point analysis, 1979.",
          "Team lab records: Labs 2-6 (UML, StarUML), Lab 10 (software testing), Lab 11 (description, flowcharts)."]:
    bullet(r)
heading("1.5 Overview")
text("Section 2 describes the product and its environment, section 3 the specific requirements, section 4 the design "
     "with all UML diagrams and flowcharts, section 5 the effort estimation, section 6 the testing techniques, test "
     "cases and results, and section 7 the conclusion and limitations. Appendix A traces every requirement to its "
     "design, code and tests; Appendix B lists the commands to run the system.")

# ---- 2. overall description ----------------------------------------------------------------------------------------
heading("2. Overall Description", 13)
heading("2.1 Product perspective")
text("A self-contained web application: a browser front end (camera, landmark extraction, segmentation, user "
     "interface, speech) and a Python FastAPI server (classification, grammar, storage, training). Video never "
     "leaves the device; only landmark numbers are sent to the server. Fig 1 shows the architecture.", keep=True)
figure(FIG["uml"] / "architecture.png", "Architecture of the ISL Translator", 6.3)
heading("2.2 Product functions")
for b in ["Recognise signed words and phrases from the camera and build an English sentence (Words & sentences mode).",
          "Recognise fingerspelled letters and digits held still (Fingerspell mode) and join them into names and numbers.",
          "Show each recognised sign as confident, uncertain (\"?\", not spoken) or not understood (\"please repeat\").",
          "Speak sentences; replay a typed or dictated English sentence as signs (Text to Sign).",
          "List the vocabulary; offer demo words; add signs, record or import examples and train the model.",
          "Run consented, pseudonymous recording sessions; withdraw a signer's data; back up and restore data."]:
    bullet(b)
heading("2.3 User classes")
table(["User", "Characteristics", "Main functions"], [
    ["Signer", "Deaf or hard-of-hearing ISL user; may not read English fluently", "Translate, fingerspell, demo words"],
    ["Listener", "Hearing person, no ISL knowledge", "Read/hear sentences, Text to Sign replies"],
    ["Trainer / operator", "Teacher, volunteer or developer", "Teach & Train, Record signers, backups"],
], [1.4, 3.0, 2.1])
heading("2.4 Operating environment")
table(["Item", "Requirement"], [
    ["Client", "Chrome or Edge (desktop or Android); camera; http://localhost or HTTPS"],
    ["Server", "Windows, macOS or Linux; Python 3.10-3.13; about 1 GB free memory for training"],
    ["Libraries", "FastAPI, NumPy, scikit-learn, PyTorch (CPU), MediaPipe Tasks (browser WASM; Python for import)"],
], [1.4, 5.1])
heading("2.5 Design and implementation constraints")
for b in ["Privacy: video must stay in the browser; only landmarks, never images, are stored.",
          "Runs on a laptop CPU without a GPU; training must finish in under an hour.",
          "Limited training data: public datasets with a few clips per sign and unknown signers.",
          "Must be honest about its limits (assistive aid, confidence states, documented accuracy)."]:
    bullet(b)
heading("2.6 Assumptions and dependencies")
for b in ["The signer faces the camera with head, shoulders and hands visible and signs one taught sign at a time.",
          "MediaPipe models and the INCLUDE dataset remain available under their licences.",
          "Recognition quality depends on the training data; new signers may be recognised less reliably.",
          "The browser supports WebAssembly, getUserMedia (camera) and, for speech, the Web Speech API."]:
    bullet(b)
heading("2.7 Apportioning of requirements")
text("Requirements deliberately left to later versions (not part of this release):", keep=True)
table(["Deferred requirement", "Reason"], [
    ["Continuous (sentence-level) sign recognition without pauses", "Needs sentence-level training data; a CTC research "
     "prototype exists (research/continuous) but is not in the product"],
    ["Open vocabulary / large dictionary", "Each sign needs recorded examples; the model knows only taught signs"],
    ["Full ISL facial grammar", "Only head shake (negation), nod and raised eyebrows (question) are used"],
    ["Measured accuracy on real users and webcams", "No consented recordings of the users exist yet"],
    ["Medical, legal, exam or emergency use", "Out of scope: an assistive aid, not an interpreter"],
], [3.0, 3.5], size=10)

# ---- 3. specific requirements ---------------------------------------------------------------------------------------
heading("3. Specific Requirements", 13)
text("Requirements are numbered for traceability (Appendix A). 'Shall' marks a requirement; every value below is the "
     "one configured in the delivered code (backend/config.py, frontend/js/segmenter.js, fingerspell.js).")

heading("3.1 External interface requirements")
heading("3.1.1 User interfaces", 12, 4)
table(["Screen (tab)", "Contents and behaviour"], [
    ["Translate", "Camera view with skeleton overlay; Words & sentences / Fingerspell switch; recognised signs as chips "
     "(confident, uncertain '?', not understood); sentence, Speak, Undo last, Finish sentence, Clear; demo words; history"],
    ["Text to Sign", "Typed or dictated English sentence; ISL gloss with non-manual hints; skeleton replay of recordings; speed"],
    ["Vocabulary", "Exactly the signs the current model knows, grouped by category, with per-sign accuracy; search"],
    ["Teach & Train", "Add signs and starter packs, record or import examples, train the model, per-sign F1 report"],
    ["Record signers", "Consent form, pseudonymous signer ID, guided recording sessions, withdrawal"],
    ["Settings / Help", "Thresholds, large text, high contrast, speech, failure log opt-in, debug view, camera calibration"],
], [1.4, 5.1], size=10)
heading("3.1.2 Hardware interfaces", 12, 4)
text("Any webcam or phone camera reachable by the browser (getUserMedia); a microphone only for dictation; no GPU. "
     "The server runs on the same laptop or on a machine reachable over the local network (HTTPS needed for phones).")
heading("3.1.3 Software interfaces", 12, 4)
table(["Software", "Used for"], [
    ["MediaPipe Tasks (browser WASM)", "Hand, pose and face landmarks per frame (models in frontend/models, Apache-2.0)"],
    ["MediaPipe (Python)", "Landmarks when importing videos/photos (scripts, /api/import-folder)"],
    ["FastAPI, Uvicorn", "REST server and static files"],
    ["NumPy, scikit-learn, PyTorch (CPU)", "Features, SVM / logistic regression / MLP, temporal 1D-CNN"],
    ["Web Speech API", "Speech output and dictation in the browser (optional)"],
], [2.4, 4.1], size=10)
heading("3.1.4 Communications interfaces", 12, 4)
text(f"JSON over HTTP on localhost or HTTPS on a network, {len(EP)} REST endpoints. Request bodies are limited to "
     f"{_cfg('MAX_JSON_KB')} KB ({_cfg('MAX_UPLOAD_MB')} MB for a dataset zip); with an access code set, every request "
     "needs the session cookie (HttpOnly, SameSite=Strict). Endpoints by area (counted from backend/app.py):", keep=True)
table(["Area", "Endpoints"], EP_GROUPS, [1.5, 5.0], size=9)

heading("3.2 Functional requirements (by system feature)")
text("Each feature lists its purpose, priority, the stimulus/response sequence and the numbered requirements.")
FEATURES = [
    ("3.2.1 Camera capture and landmark extraction", "High",
     "Signer opens Translate -> camera starts -> landmarks drawn on the video every frame.",
     ["FR-1.1 The system shall capture the camera in the browser and extract 21 landmarks per hand and 7 upper-body points per frame.",
      "FR-1.2 The system shall never send or store video or images; only landmark numbers leave the browser.",
      "FR-1.3 The system shall explain a missing or blocked camera and offer a camera check (Check camera setup) and a retry."]),
    ("3.2.2 Sign segmentation", "High",
     "Signer raises the hands, signs, lowers the hands -> one sign is cut and sent for recognition.",
     [f"FR-2.1 A sign shall start after {_js('startFrames')} consecutive frames with a hand above the raise line and end "
      f"when the hands are lowered for {_js('endGapMs')} ms, held still for {_js('stillMs')} ms, or Space is pressed.",
      f"FR-2.2 Segments shorter than {_js('minMs')} ms or with fewer than {_js('minHandFrames')} hand frames shall be "
      "discarded as accidental movements.",
      f"FR-2.3 A sign shall be capped at {_js('maxMs')} ms; a hand left still after a sign shall not create new signs."]),
    ("3.2.3 Word and phrase recognition", "High",
     "A segment arrives -> the server returns the top guesses with probabilities and a novelty score.",
     [f"FR-3.1 The server shall resample every sign to {_cfg('RESAMPLE_STEPS')} time steps and compute body-relative "
      "features (hand shape, wrist position, velocity, hand-to-hand vector).",
      "FR-3.2 In Words & sentences mode the answer shall be a word or phrase, never a letter or digit.",
      f"FR-3.3 Requests with more than {_cfg('MAX_FRAMES')} frames or fewer than {_cfg('MIN_PRESENT_FRAMES')} frames with "
      "a visible hand shall be refused with a clear error, never a server error.",
      "FR-3.4 Left-handed signing shall be recognised as the mirror image of right-handed signing."]),
    ("3.2.4 Fingerspelling", "High",
     "Signer switches to Fingerspell and holds letters still -> letters join into a word or number.",
     [f"FR-4.1 A handshape held still for {_fs('holdMs')} ms shall be read as one letter or digit; the handshape must change or the hand be "
      "lowered before the next one is read.",
      "FR-4.2 In Fingerspell mode the answer shall be a letter or digit only; consecutive letters form one word, digits one number."]),
    ("3.2.5 Confidence decision", "High",
     "Each result is classified before it is shown.",
     ["FR-5.1 Each result shall be confident (shown, spoken), uncertain (shown with '?', not spoken) or not understood "
      "('please repeat'), from probability, margin to the second guess and novelty.",
      f"FR-5.2 The cut-offs shall be calibrated on held-out data (installed: confident p >= {TH['confident_prob']}, margin "
      f">= {TH['confident_margin']}, novelty <= {TH['confident_novelty']}; rejected p < {TH['reject_prob']} or novelty > "
      f"{TH['reject_novelty']}) and adjustable in Settings."]),
    ("3.2.6 Sentence building and speech", "High",
     "Pause or 'Finish sentence' -> the ISL gloss is turned into an English sentence and optionally spoken.",
     ["FR-6.1 Grammar rules shall reorder ISL gloss (time first, verb last, question word last) into English, add "
      "articles and copula, and mark questions (raised eyebrows) and negation (head shake).",
      "FR-6.2 Uncertain signs shall be excluded from the spoken sentence; the sentence shall be saved to the history."]),
    ("3.2.7 Text to Sign", "Medium",
     "Listener types or dictates a sentence -> the signs are replayed in ISL order on a skeleton.",
     ["FR-7.1 English shall be converted to ISL order and each word replayed from a recording; words without a "
      "recorded sign shall be fingerspelled, or shown as unknown if no alphabet is recorded."]),
    ("3.2.8 Vocabulary and demo words", "Medium",
     "User opens Vocabulary or Demo words.",
     ["FR-8.1 The Vocabulary tab shall list exactly the signs of the current model.",
      "FR-8.2 Demo words shall be the signs with the best F1 on held-out recording sessions; a debug view shall show "
      "what the model received (frames, hands, novelty, margin)."]),
    ("3.2.9 Teach and train", "High",
     "Trainer adds signs, records or imports examples, presses Train model.",
     [f"FR-9.1 Signs with fewer than {_cfg('MIN_SAMPLES_PER_SIGN')} examples shall be excluded from training with a "
      "message; at least 2 signs are needed.",
      f"FR-9.2 Training shall augment each example ({_cfg('DEFAULT_AUGMENT')} copies), select SVM, logistic regression, "
      "MLP or 1D-CNN by cross-validation grouped by recording, and report accuracy, macro-F1 and per-sign F1.",
      "FR-9.3 Word clips shall be trained both whole and as cut by the live segmenter; letters/digits without the body pose.",
      "FR-9.4 Videos and photos (e.g. the INCLUDE dataset) shall be importable from a folder with source and licence recorded."]),
    ("3.2.10 Recording sessions, consent and withdrawal", "Medium",
     "Operator registers a signer, the signer consents and records guided takes.",
     [f"FR-10.1 Recording shall require consent (form version {_ppl('CONSENT_VERSION')}); signers get a pseudonymous ID "
      "(S- and 6 hex digits); only age band and signing hand are stored.",
      "FR-10.2 Withdrawing a signer shall delete their samples, sessions and failure-log entries and retrain without them."]),
    ("3.2.11 History, backup and data exchange", "Low",
     "Sentences are finished; the operator exports, imports or restores data.",
     ["FR-11.1 The conversation history shall survive a page reload and keep the newest 2000 entries.",
      f"FR-11.2 A daily backup zip shall be made and the newest {_cfg('BACKUP_KEEP')} kept; backup, restore, export and import shall be available."]),
    ("3.2.12 Access control", "Medium",
     "A network deployment sets an access code; a user opens the app.",
     [f"FR-12.1 With a code configured, no data shall load before the code is entered; after {_cfg('AUTH_MAX_FAILURES')} "
      f"wrong codes a client shall be locked out for {_cfg('AUTH_LOCK_SECONDS')} s; per-user tokens shall be supported."]),
]
for title, prio, stim, reqs in FEATURES:
    heading(title, 12, 4)
    text([("Priority: ", True), (prio, False), ("   Stimulus/response: ", True), (stim, False)], after=2)
    for r in reqs:
        bullet([(r.split(" ", 1)[0] + " ", True), (r.split(" ", 1)[1], False)])

heading("3.2.13 Use case descriptions", 12, 4)
text("The main use cases of the use case diagram (Fig 2), as implemented:", keep=True)
table(["Use case", "Actor", "Precondition", "Main flow", "Alternate / error flow", "Postcondition"], [
    ["UC-1 Translate signs", "Signer", "Model trained; camera allowed",
     "Raise hands, sign, lower; repeat; pause or Finish", "Not understood -> 'please repeat'; uncertain -> '?'",
     "English sentence shown, spoken, saved"],
    ["UC-2 Fingerspell", "Signer", "Letters/digits trained", "Switch to Fingerspell; hold each letter still",
     "Moving hand -> no letter", "Word or number added to sentence"],
    ["UC-3 Text to Sign", "Listener", "Signs recorded", "Type or dictate; Show signs", "Unknown word -> fingerspelled",
     "Signs replayed in ISL order"],
    ["UC-4 Train model", "Trainer", ">= 2 signs with >= 3 examples", "Add signs; record/import; Train model",
     "Too few examples -> clear error", "New model and F1 report"],
    ["UC-5 Record a signer", "Operator, signer", "Consent given", "Register; record guided takes; accept/reject",
     "Withdraw -> all data deleted", "Samples tagged with pseudonymous ID"],
], [1.05, 0.7, 1.05, 1.35, 1.25, 1.1], size=8.5)

heading("3.3 Performance requirements")
load = S10["load"]
table(["ID", "Requirement", "Measured (final build)"], [
    ["PR-1", "p95 latency of /api/predict < 300 ms with 5 concurrent clients, no errors",
     f"p95 {load[-1][3]}, {load[-1][4]} errors (p50 {load[-1][2]})"],
    ["PR-2", "Median /api/predict < 300 ms; a 12-sign sentence translated < 5 ms (single client)",
     "test_lab10.py::test_tc33_predict_latency, test_tc34_translate_latency pass"],
    ["PR-3", "Training on a laptop CPU within an hour, about 1 GB free memory",
     f"{raw_ft['n_samples']} recordings ({raw_ft['n_training_clips']} clips): {raw_ft['seconds'] / 60:.0f} min on the development laptop (CPU)"],
    ["PR-4", "One server serves several browsers (classroom, desk)", "1, 3 and 5 concurrent clients load-tested"],
], [0.6, 3.3, 2.6], size=9.5)

heading("3.4 Logical database requirements")
text("All data is kept in the data folder (ISL_DATA_DIR) as files; no database server is needed. Landmarks only, "
     "never images or video.", keep=True)
table(["Data", "File(s)", "Contents", "Retention / access"], [
    ["Vocabulary", "vocab.json", "Sign id, label, kind (word, phrase, letter, digit), English text, part of speech",
     "Edited in Teach & Train"],
    ["Samples", "samples/<sign>/<id>.json, samples/_meta.json", "Landmark frames of one example; signer ID, source and licence",
     "Until deleted or the signer withdraws"],
    ["Model", "models/model.joblib, models/thresholds.json", "Trained pipeline, feature set, novelty reference; calibrated cut-offs",
     "Replaced by each training (previous kept by the operator)"],
    ["History", "history.json", "Finished sentences with gloss and time", "Newest 2000 entries"],
    ["Signers", "signers.json, sessions/", "Pseudonymous IDs, consent version, age band, hand; session takes",
     "Deleted on withdrawal"],
    ["Failure log", "failures/", "Opt-in: landmarks of rejected signs (no images)", "Cleared on request"],
    ["Backups", "backups/isl-backup-*.zip", "Zip of the data folder", f"Newest {_cfg('BACKUP_KEEP')} kept"],
], [1.0, 1.75, 2.45, 1.3], size=9)

heading("3.5 Design constraints")
for b in ["Standards: IEEE 830 (this document); WCAG 2.1 checked with axe-core (no serious or critical issues).",
          "Privacy by design: video never leaves the browser; pseudonymous signer IDs; consent before recording.",
          "Hardware: laptop CPU only, no GPU; the browser does landmark extraction (MediaPipe WASM).",
          "Licences: INCLUDE data CC BY 4.0 with attribution (NOTICE.md, DATA_CARD.md); MediaPipe Apache-2.0.",
          "Honesty: an assistive aid, not an interpreter; the disclaimer is always visible."]:
    bullet(b)

heading("3.6 Software system attributes")
table(["ID", "Attribute", "Requirement", "Measured / verified"], [
    ["NFR-1", "Accuracy", "Word signs on held-out recording sessions, as the app is used: report honestly",
     f"{100 * sess['top1']:.1f}% top-1, {100 * sess['top3']:.1f}% top-3"],
    ["NFR-2", "Reliability / safety", "Real signs wrongly rejected < 5%; confident answers mostly right",
     f"{100 * EV['threshold_report']['false_reject_rate']:.1f}% rejected (target < 5% "
     f"{'met' if EV['threshold_report']['false_reject_rate'] < 0.05 else 'narrowly missed'}); confident right "
     f"{100 * EV['threshold_report']['in_vocab_states']['confident_correct'] / EV['threshold_report']['in_vocab_states']['confident']:.1f}%"],
    ["NFR-3", "Robustness", "No input causes a server error (500)", "Fuzz test: test_hardening.py::test_fuzz_predict_and_samples_never_500"],
    ["NFR-4", "Availability", "Works offline after the first load (installable web app); data backed up daily",
     "Service worker and manifest; test_hardening.py::test_backup_wipe_restore"],
    ["NFR-5", "Security", "Access code, lock-out, size limits, no path traversal; no High/Medium Bandit findings",
     f"Bandit High {raw['bandit'].get('High')}, Medium {raw['bandit'].get('Medium')}; pip-audit: no known vulnerabilities"],
    ["NFR-6", "Privacy", "Landmarks only; consent; withdrawal deletes everything", "test_hardening.py consent, withdrawal and failure-log tests"],
    ["NFR-7", "Usability / accessibility", "Phone, tablet, desktop; large text, high contrast, keyboard skip link",
     "e2e_pilot: layouts and axe-core checks pass"],
    ["NFR-8", "Maintainability", "Automated tests; >= 80% statement coverage of the backend; lint clean",
     f"{raw['coverage'][0]}% statements, {raw['coverage'][1]}% branches; Ruff clean"],
    ["NFR-9", "Portability", "Windows, macOS, Linux; Chrome or Edge on desktop and Android", "Developed and tested on Windows; others not tested"],
], [0.6, 1.2, 2.6, 2.1], size=9)

heading("3.7 Other requirements")
for b in ["Legal: dataset attribution kept with every imported sample (source and licence); consent records kept per signer.",
          "Safety: the app shall state that it is not a replacement for a qualified interpreter (fixed footer).",
          "Localisation: English output (Indian English voice where installed); interface in English."]:
    bullet(b)

# ---- 4. design: UML ------------------------------------------------------------------------------------------------
page_break()
heading("4. System Design (UML)", 13)
text("The UML diagrams were drawn by the team in StarUML (design phase); the flowcharts were drawn from the "
     "implemented code. Section 4.3 maps the design to the implementation.")
UML = [
    ("uml_use_case.png", "Use case diagram: actors Signer, Listener, ML Engineer", 5.6),
    ("uml_class.png", "Class diagram", 5.6),
    ("uml_object.png", "Object diagram (snapshot of two sessions)", 5.6),
    ("uml_sequence.png", "Sequence diagram: Translate Gesture to Text", 6.3),
    ("uml_activity.png", "Activity diagram: Translate Gesture", 4.2),
    ("uml_state_machine.png", "State machine diagram: Translation Session", 4.4),
    ("uml_package.png", "Package diagram", 5.2),
    ("uml_component.png", "Component diagram with interfaces", 5.8),
    ("uml_deployment.png", "Deployment diagram", 6.3),
]
heading("4.1 UML diagrams")
for f, cap, w in UML:
    figure(FIG["uml"] / f, cap + " (team design, StarUML)", w)
heading("4.2 Flowcharts of the implemented application")
figure(FIG["uml"] / "flow_sign_to_text.png", "Flowchart: sign to English in Words & sentences mode", 4.3)
figure(FIG["uml"] / "flow_training.png", "Flowchart: adding signs and training the model", 4.1)
figure(FIG["uml"] / "flow_text_to_sign.png", "Flowchart: English sentence to signs", 4.1)
heading("4.3 Design to implementation")
table(["Design element", "Implemented in"], [
    ["ISLRecognitionSystem", "backend/app.py (REST server), frontend/js/main.js (user interface)"],
    ["WebcamCapture, PoseExtractor, Landmark", "frontend/js/tracker.js (camera, MediaPipe), backend/features.py (normalisation)"],
    ["Segmentation", "frontend/js/segmenter.js, fingerspell.js; backend/segment.py (identical port used for training)"],
    ["GestureClassifier", "backend/model.py, backend/seqnet.py (temporal 1D-CNN, model selection, novelty score)"],
    ["Gesture, DigitGesture, PhraseGesture", "Vocabulary entries of kind word, phrase, letter, digit (backend/store.py)"],
    ["Confidence (design: >= 0.70)", "Three calibrated states (backend/model.py, frontend/js/confidence.js)"],
    ["TranslationSession, TranslationLog", "Translate tab state and history API (backend/store.py)"],
    ["Signer", "backend/people.py: pseudonymous IDs, consent, withdrawal"],
    ["Deployment (.exe on a laptop)", "Browser + FastAPI server (python run.py), optional HTTPS server; phones supported"],
], [2.2, 4.3], size=10)

# ---- 5. estimation -------------------------------------------------------------------------------------------------
page_break()
heading("5. Estimation", 13)
heading("5.1 Size (measured)")
text("Source lines of code (non-blank, non-comment), counted from the delivered source tree at build time:", keep=True)
table(["Part", "SLOC"], [[k, v] for k, v in SIZE.items()] + [["Total delivered", sum(SIZE.values())],
                                                            ["Automated tests (not counted above)", TEST_SLOC]], [4.5, 2.0])
heading("5.2 Function points")
GET = sum(1 for ln in APP.splitlines() if ln.strip().startswith("@app.get("))
POST = sum(1 for ln in APP.splitlines() if ln.strip().startswith("@app.post("))
DEL = sum(1 for ln in APP.splitlines() if ln.strip().startswith("@app.delete("))
EO = 5           # predict, translate, text-to-sign, export, diagnostics: derived results
EI = POST + DEL - 3          # data-changing requests (predict/translate/text-to-sign are outputs)
EQ = GET - 2                 # retrievals (export and diagnostics counted as outputs)
ILF, EIF = 8, 3
W = {"EI": 4, "EO": 5, "EQ": 4, "ILF": 10, "EIF": 7}
UFP = EI * W["EI"] + EO * W["EO"] + EQ * W["EQ"] + ILF * W["ILF"] + EIF * W["EIF"]
GSC = 38                     # total degree of influence of the 14 general system characteristics (team rating)
VAF = 0.65 + 0.01 * GSC
FP = UFP * VAF
text(f"Counted from the {len(EP)} REST endpoints of backend/app.py ({GET} GET, {POST} POST, {DEL} DELETE) and the "
     "stored data. Weights: average complexity (an assumption of the team). External interface files: MediaPipe "
     "models, INCLUDE dataset, letters/digits photos. Internal logical files: vocabulary, samples, model and "
     "thresholds, history, signers/consent, recording sessions, failure log, provenance.", keep=True)
table(["Function type", "Count", "Weight", "Points"], [
    ["External inputs (data-changing requests)", EI, W["EI"], EI * W["EI"]],
    ["External outputs (predict, translate, text-to-sign, export, diagnostics)", EO, W["EO"], EO * W["EO"]],
    ["External inquiries (read-only requests)", EQ, W["EQ"], EQ * W["EQ"]],
    ["Internal logical files", ILF, W["ILF"], ILF * W["ILF"]],
    ["External interface files", EIF, W["EIF"], EIF * W["EIF"]],
    ["Unadjusted function points (UFP)", "", "", UFP],
    [f"Value adjustment factor 0.65 + 0.01 x {GSC} (team rating of the 14 characteristics)", "", "", f"{VAF:.2f}"],
    ["Adjusted function points", "", "", f"{FP:.0f}"],
], [3.9, 0.8, 0.8, 1.0], size=10)
text(f"Check: {sum(SIZE.values())} SLOC / {FP:.0f} FP = {sum(SIZE.values()) / FP:.0f} SLOC per function point, "
     "in the usual range for a Python/JavaScript project.")
heading("5.3 COCOMO (basic, organic mode)")
E = 2.4 * KLOC ** 1.05
D = 2.5 * E ** 0.38
P = E / D
text(f"With KLOC = {KLOC:.2f} (section 5.1) and the organic-mode constants (small team, familiar environment):", keep=True)
table(["Quantity", "Formula", "Result"], [
    ["Effort E", f"2.4 x {KLOC:.2f}^1.05", f"{E:.1f} person-months"],
    ["Development time D", f"2.5 x E^0.38", f"{D:.1f} months"],
    ["Average staff", "E / D", f"{P:.1f} persons"],
    ["Productivity", "KLOC / E", f"{1000 * KLOC / E:.0f} SLOC per person-month"],
], [1.8, 2.4, 2.3])
text(f"The model estimates about {P:.1f} people for {D:.1f} months; the project team had three members. COCOMO "
     "counts code only: it does not include the dataset work (importing and checking landmark data) or the model "
     "experiments, which took a large share of the real effort.")

# ---- 6. testing ----------------------------------------------------------------------------------------------------
page_break()
heading("6. Testing", 13)
heading("6.1 Testing techniques")
table(["Technique", "Applied to", "Tool"], [
    ["Equivalence partitioning, boundary value analysis", "Request limits, samples per sign, frame counts, confidence cut-offs", "pytest"],
    ["Decision table", "Confidence state from probability, novelty and margin", "pytest, Node"],
    ["State transition", "Segmenter (idle, recording, blocked), camera, training", "Node, Playwright, pytest"],
    ["Property-based testing", "Feature invariances, grammar, digit runs (hundreds of generated inputs)", "Hypothesis"],
    ["White-box coverage", "Statement and branch coverage of backend/", "coverage.py"],
    ["System / end-to-end", "Record, train, translate, fingerspell, accessibility, phone layouts", "Playwright, axe-core"],
    ["Parity testing", "Training input vs live input; browser vs Python landmarks", "custom scripts"],
    ["Security and static analysis", "Path traversal, size limits, access code; lint; vulnerable dependencies", "pytest, Ruff, Bandit, pip-audit"],
    ["Performance", "Latency of /api/predict at 1, 3, 5 concurrent clients", "load-test script"],
], [2.2, 3.0, 1.3], size=10)
heading("6.2 Test cases (selection)")
rows = []
for sec in S10["design"][:4]:
    for r in sec["rows"]:
        if sec["title"].startswith("4.1"):
            rows.append([r[0] + ": " + r[1], r[2], r[3], r[4]])
        elif sec["title"].startswith("4.2"):
            rows.append([f"Decision rule {r[0]}", "C1-C5 = " + "".join(x or "-" for x in r[1:6]), r[6], r[7]])
        elif sec["title"].startswith("4.3"):
            rows.append([f"{r[0]} --{r[1]}-->", r[2], r[3], r[4]])
        else:
            rows.append([r[0], r[1], "holds / handled", r[2]])
table(["Test case", "Input / condition", "Expected", "Test (file::test)"], rows, [1.7, 1.4, 1.4, 2.0], size=8.5)
heading("6.3 Test results")
table(["Suite", "Scope", "Result"], S10["suites"], [2.0, 3.0, 1.5], size=10)
text([("Summary: ", True), (S10["suites_summary"], False)])
table(["Measure", "Result"], [
    ["Code coverage (backend/)", f"{raw['coverage'][0]}% statements, {raw['coverage'][1]}% branches"],
    ["Load test /api/predict (p50 / p95, errors)", "; ".join(f"{r[0]} client(s): {r[2]} / {r[3]}, {r[4]}" for r in load)],
    *[[r[0], r[1].replace(" (table below)", "")] for r in S10["static"]],
], [2.2, 4.3], size=10)
heading("6.4 Recognition results")
text("Measured on recording sessions held out from training, with exactly the input the live app sends "
     "(scripts/evaluate.py --live); 'before' is the release 2.1 training, 'after' the current release:", keep=True)
table(["Model", "Top-1", "Top-3", "Macro-F1"], S10["models"], [2.4, 1.4, 1.4, 1.3], size=10)
table(["Demo word", "F1 before", "F1 after", "Change", ">= 0.80"], S10["demo"], [1.6, 1.3, 1.3, 1.1, 1.2], size=10)
heading("6.5 Defects found and fixed")
table(["ID", "Defect", "Found by", "Sev."],
      [[d[0], d[1], d[2], d[3]] for d in sorted(S10["defects"], key=lambda d: int(d[0][1:]))],
      [0.5, 3.9, 1.5, 0.6], size=9)
heading("6.6 Screenshots")
for f, cap, w in [("a_pytest.png", "pytest run with the coverage table", 5.4),
                  ("b_node_e2e.png", "Node tests and the four Playwright suites (terminal output of the final run)", 4.9),
                  ("c_coverage.png", "coverage.py HTML report, summary page", 5.2),
                  ("d_translate_words_mode.png", "Words & sentences mode translating recorded signs", 5.8),
                  ("e_text_to_sign.png", "Text to Sign replay", 4.4)]:
    if (FIG["shots"] / f).exists():
        figure(FIG["shots"] / f, cap, w)

# ---- 7. conclusion -------------------------------------------------------------------------------------------------
heading("7. Conclusion and Limitations", 13)
text(f"The ISL Translator meets its functional requirements as a limited-vocabulary word and sentence translator. "
     f"All {raw['pytest'][0]} Python tests, {raw['node'][0]} JavaScript tests and the browser checks pass, with "
     f"{raw['coverage'][0]}% statement coverage. A parity test found that the model had been trained on whole "
     "recordings while the live app sends only the signed part; training on what the app sends raised word "
     f"recognition on held-out sessions from {100 * sessb['top1']:.1f}% to {100 * sess['top1']:.1f}%.")
for b in ["Accuracy with a real webcam and real signers has not been measured (no recordings of the users exist yet); "
          "tests/webcam_check.py measures it.",
          f"{100 * EV['threshold_report']['oov_states'].get('confident', 0) / EV['threshold_report']['oov_n']:.0f}% "
          f"of signs it was never taught are shown as a confident wrong word "
          f"({EV['threshold_report']['oov_states'].get('confident', 0)} of {EV['threshold_report']['oov_n']}): keep a "
          "human in the loop.",
          "Vocabulary is small (71 word signs, no verbs); natural continuous signing is not supported.",
          "Training data come from public datasets with unknown signers and few clips per sign; recording consented "
          "signers is the most effective next step."]:
    bullet(b)
page_break()
heading("Appendix A: Requirements traceability matrix", 13)
text("Every functional requirement, the design element (section 4) and code that implement it, and the automated "
     "tests that verify it (all passing on the final build).", keep=True)
table(["Req.", "Design element / implementation", "Verified by (file::test or suite)"], [
    ["FR-1", "WebcamCapture, PoseExtractor: frontend/js/tracker.js, camcheck.js",
     "e2e_camera.py (start/stop, segmentation from video); test_import_videos.py::test_build_frame_matches_browser_format"],
    ["FR-2", "Segmentation: frontend/js/segmenter.js; backend/segment.py",
     "segmenter.test.mjs; test_segment_parity.py::test_python_cuts_match_the_browser_segmenter"],
    ["FR-3", "GestureClassifier: backend/features.py, model.py, seqnet.py",
     "test_lab10.py::test_predict_mode_partitions, test_predict_sequence_length, test_tc14_no_hand_visible; "
     "test_robustness.py::test_left_handed_signer_is_recognised_when_trained_right_handed"],
    ["FR-4", "DigitGesture / letters: frontend/js/fingerspell.js",
     "e2e_grammar.py (held letters -> word); test_grammar.py::test_fingerspelling_and_numbers"],
    ["FR-5", "Confidence: frontend/js/confidence.js, backend/model.py",
     "test_lab10.py::test_confidence_decision_table; confidence.test.mjs; "
     "test_live_parity.py::test_novelty_scale_ignores_the_other_version_of_the_same_recording"],
    ["FR-6", "TranslationSession: backend/translator.py; frontend/js/nonmanual.js, speech.js",
     "test_grammar.py::test_rules, test_greetings_tense_negation_and_questions; e2e_grammar.py; e2e_pilot.py"],
    ["FR-7", "Text to Sign: backend/reverse.py; frontend/js/player.js",
     "test_grammar.py::test_text_to_sign_plan_and_api, test_text_to_sign_unknown_words_without_alphabet; player.test.mjs"],
    ["FR-8", "Vocabulary, demo: backend/demo.py, app.py",
     "test_lab10.py::test_tc46_demo_preset_uses_only_strong_word_signs, test_tc52_demo_ranks_by_heldout_f1_when_available; e2e_browser.py (debug view)"],
    ["FR-9", "Training: backend/model.py, app.py (TrainingManager); scripts/import_videos.py",
     "test_lab10.py::test_tc25_training_state_machine; test_lab10_properties.py::test_samples_per_sign_boundaries; "
     "test_live_parity.py::test_versions_of_one_recording_never_split_across_cv_folds; test_import_videos.py::test_import_flow"],
    ["FR-10", "Signer: backend/people.py",
     "test_hardening.py::test_consent_required, test_session_resume_accept_reject, test_withdraw_deletes_everything_and_retrains_without_it"],
    ["FR-11", "TranslationLog: backend/store.py, backup.py",
     "test_grammar.py::test_history_persists; test_hardening.py::test_backup_wipe_restore, test_daily_backup_due"],
    ["FR-12", "Access control: backend/security.py",
     "test_hardening.py::test_access_code_required_and_checked, test_per_user_tokens_and_lockout; e2e_pilot.py"],
], [0.6, 2.4, 3.5], size=8.5)

heading("Appendix B: running the system")
for ln in [r"start.bat    (Windows: creates .venv, installs requirements, opens http://localhost:8000)",
           r".venv\Scripts\python -m pytest tests     node --test tests/*.mjs",
           r".venv\Scripts\python scripts\evaluate.py --live --model cnn     (held-out evaluation)",
           r".venv\Scripts\python tests\webcam_check.py     (real-camera check of the demo words)"]:
    p = doc.add_paragraph()
    r = _run(p, ln, size=9)
    r.font.name = "Consolas"
    p.paragraph_format.space_after = Pt(0)

doc.core_properties.title = "ISL Translator - Project Report (SRS)"
doc.save(str(OUT))
print("wrote", OUT, f"(KLOC {KLOC:.2f}, UFP {UFP}, FP {FP:.0f}, COCOMO E {E:.1f} PM, D {D:.1f} months)")
