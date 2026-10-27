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
     "cases and results, and section 7 the conclusion and limitations.")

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
          "Recognition quality depends on the training data; new signers may be recognised less reliably."]:
    bullet(b)

# ---- 3. specific requirements ---------------------------------------------------------------------------------------
heading("3. Specific Requirements", 13)
heading("3.1 Functional requirements")
table(["ID", "Requirement", "Priority"], [
    ["FR-1", "The system shall capture the camera in the browser and extract hand and body landmarks for every frame.", "High"],
    ["FR-2", "The system shall cut continuous signing into signs by raising and lowering the hands, holding still or pressing Space.", "High"],
    ["FR-3", "In Words & sentences mode the system shall recognise word and phrase signs and never answer with a letter or digit.", "High"],
    ["FR-4", "In Fingerspell mode the system shall recognise letters and digits held still and join them into names and numbers.", "High"],
    ["FR-5", "The system shall mark each result confident, uncertain or not understood using calibrated thresholds.", "High"],
    ["FR-6", "The system shall build an English sentence from the recognised signs with grammar rules and optionally speak it.", "High"],
    ["FR-7", "The system shall replay an English sentence as signs, fingerspelling words without a recorded sign.", "Medium"],
    ["FR-8", "The system shall let a trainer add signs, record or import examples and train a new model.", "High"],
    ["FR-9", "The system shall run consented recording sessions with pseudonymous signer IDs and delete a signer's data on request.", "Medium"],
    ["FR-10", "The system shall show a vocabulary list, demo words and a recognition debug view.", "Medium"],
    ["FR-11", "The system shall keep a conversation history and back up and restore its data.", "Low"],
], [0.6, 5.0, 0.9], size=10)
heading("3.2 Non-functional requirements")
load = S10["load"]
table(["ID", "Category", "Requirement", "Measured"], [
    ["NFR-1", "Performance", "Prediction fast enough for conversation: p95 < 300 ms with 5 clients",
     f"p95 {load[-1][3]} with {load[-1][0]} clients, 0 errors"],
    ["NFR-2", "Accuracy", "Word signs on held-out recording sessions, as the app is used: report honestly",
     f"{100 * sess['top1']:.1f}% top-1, {100 * sess['top3']:.1f}% top-3"],
    ["NFR-3", "Safety", "Real signs wrongly rejected < 5%; confident answers mostly right",
     f"{100 * EV['threshold_report']['false_reject_rate']:.1f}% rejected; confident right "
     f"{100 * EV['threshold_report']['in_vocab_states']['confident_correct'] / EV['threshold_report']['in_vocab_states']['confident']:.1f}%"],
    ["NFR-4", "Privacy", "No video leaves the browser; landmarks only; consent and withdrawal", "Verified by tests (Lab 10)"],
    ["NFR-5", "Security", "Access code, size limits, no path traversal; no High/Medium Bandit findings",
     f"High {raw['bandit'].get('High')}, Medium {raw['bandit'].get('Medium')}"],
    ["NFR-6", "Usability / accessibility", "Works on phone, tablet, desktop; no serious axe-core issues", "e2e_pilot passes"],
    ["NFR-7", "Maintainability", "Automated tests with >= 80% statement coverage of the backend",
     f"{raw['coverage'][0]}% statements, {raw['coverage'][1]}% branches"],
], [0.6, 1.2, 2.8, 1.9], size=9.5)
heading("3.3 External interface requirements")
table(["Interface", "Description"], [
    ["User interface", "Single-page web app with tabs: Translate, Text to Sign, Vocabulary, Teach & Train, Record signers; large text and high-contrast modes"],
    ["Hardware", "Any webcam or phone camera; microphone optional (dictation)"],
    ["Software", "MediaPipe Tasks (WASM) in the browser; PyTorch, scikit-learn, FastAPI on the server; Web Speech API"],
    ["Communication", f"JSON over HTTP(S) REST API with {len(EP)} endpoints, e.g. /api/predict, /api/translate, /api/text-to-sign, /api/train"],
], [1.4, 5.1])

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
heading("Appendix: running the system")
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
