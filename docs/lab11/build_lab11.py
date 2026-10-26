"""Builds the SE Lab 11 record: application description, flowcharts and the UML diagrams of the ISL Translator.

Same layout as the Lab 10 record (cover from docs/lab10/Lab10_record_template.docx, Times New Roman 12, Table Grid
with a grey bold header). The UML diagrams are the team's StarUML diagrams (ISL.pdf, cropped by extract_uml.py in
this folder); the flowcharts and the architecture figure are drawn from the current code by make_figures.py.

    python docs/lab11/make_figures.py
    python docs/lab11/build_lab11.py
"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent / "lab10" / "Lab10_record_template.docx"
OUT = HERE / "Lab11_Application_Flowcharts_UML_Record.docx"
FIG = HERE / "figures"
FONT = "Times New Roman"

doc = Document(str(TEMPLATE))
body = doc.element.body

# ---- cover: keep the title lines of the template, change them to Lab 11, drop the rest -------------------------
paras = doc.paragraphs
aim_i = next(i for i, p in enumerate(paras) if p.text.strip() == "Aim:")
for p in paras[:aim_i]:
    if p.text.strip() == "Lab 10 Assignment":
        p.runs[0].text = "Lab 11 Assignment"
        for r in p.runs[1:]:
            r.text = ""
    elif p.text.startswith("Software Testing of the ISL Translator"):
        p.runs[0].text = "ISL Translator: Application Description, Flowcharts and UML Diagrams"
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


def heading(text):
    p = doc.add_paragraph()
    _run(p, text, bold=True, size=12)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    return p


def text(t, size=None, after=4, keep=False):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = keep          # an introduction stays on the page of its figure
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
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
    return p


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _row_flag(row, tag):
    row._tr.get_or_add_trPr().append(OxmlElement(tag))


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
    _row_flag(t.rows[0], "w:tblHeader")
    for vals in rows:
        r = t.add_row()
        _row_flag(r, "w:cantSplit")
        for c, v, w in zip(r.cells, vals, widths):
            c.width = Inches(w)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            _run(c.paragraphs[0], str(v), size=size)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


FIGNO = [0]


def figure(name, caption, width):
    FIGNO[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _run(c, f"Fig {FIGNO[0]}: {caption}", size=10, italic=True)
    c.paragraph_format.space_after = Pt(8)
    return FIGNO[0]


# ---- cover: submitted by -------------------------------------------------------------------------------------
sub = doc.add_paragraph()
_run(sub, "Submitted by:", bold=True, size=12)
sub.paragraph_format.space_before = Pt(6)
sub.paragraph_format.space_after = Pt(3)
sub.paragraph_format.keep_with_next = True
table(["Name", "Registration No."], [["Chaitanya Goel", "2427030330"], ["Shruya Singh", "2427030357"],
                                     ["Vaibhav Singh", "2427030499"]], [3.0, 2.2], size=12)
dt = doc.add_paragraph()
_run(dt, "Date: ", bold=True, size=12)
_run(dt, "26 October 2026", size=12)

heading("Aim:")
text("To describe the Indian Sign Language (ISL) Translator application, to present its working as flowcharts, and "
     "to document its design with UML diagrams (use case, class, object, sequence, activity, state machine, package, "
     "component and deployment), explaining each diagram and how it maps to the implemented software.")

heading("Tools Used:")
table(["Purpose", "Tool"], [
    ["UML modelling", "StarUML (diagrams exported as ISL.pdf)"],
    ["Flowcharts and architecture figure", "SVG drawn from the code, rendered with Playwright (docs/lab11/make_figures.py)"],
    ["Application", "Python 3 + FastAPI (server), JavaScript + MediaPipe (browser), scikit-learn and PyTorch (classifier)"],
], [2.2, 4.3])

# ---- 1. application description ------------------------------------------------------------------------------
heading("1. Application Description")
heading("1.1 Overview")
text("The ISL Translator is a web application that watches a signer through a camera and turns the Indian Sign "
     "Language signs it has been taught into English text and speech. It is a limited-vocabulary word and sentence "
     "translator: version 2.1.0 knows 106 signs - 71 words and phrases (greetings, pronouns, days and time words, "
     "33 adjectives) and the fingerspelling letters A-Z and digits 1-9. Signs are made one at a time; the app joins "
     "the recognised signs into a short English sentence, for example I MOTHER SICK becomes \"My mother is sick.\" "
     "and HELLO HOW-ARE-YOU becomes \"Hello, how are you?\". It also works in the other direction (Text to Sign), "
     "replaying recorded signs for a typed sentence.")
text("Video never leaves the user's device: hand and body landmarks are extracted in the browser, and only these "
     "numbers are sent to the server. The application is an assistive aid for short, routine conversations and is "
     "not a replacement for a qualified interpreter.")
heading("1.2 Users")
table(["User", "What they do"], [
    ["Signer (Deaf or hard-of-hearing person)", "Signs words in front of the camera; sees the recognised signs and sentence"],
    ["Listener (hearing person)", "Reads or hears the English sentence; types replies that are shown as signs"],
    ["Trainer / operator", "Adds signs, records or imports examples, trains the model, runs consented recording sessions"],
], [2.3, 4.2])
heading("1.3 Main features")
for b in [
    [("Translate - Words & sentences: ", True), ("continuous signing is cut into signs by raising and lowering the hands; "
     "each sign is recognised and the sentence is built by grammar rules.", False)],
    [("Translate - Fingerspell: ", True), ("letters and digits are read from a handshape held still, so names and numbers "
     "can be spelled. Letters and digits appear only in this mode.", False)],
    [("Confidence states: ", True), ("every recognised sign is confident (shown and spoken), uncertain (shown with \"?\", "
     "not spoken) or not understood (\"please repeat\").", False)],
    [("Demo words: ", True), ("the signs the model recognises best, with example sentences and a replay of each movement.", False)],
    [("Text to Sign: ", True), ("an English sentence is reordered into ISL sign order and replayed as a skeleton "
     "animation; unknown words are fingerspelled.", False)],
    [("Vocabulary, Teach & Train, Record signers: ", True), ("lists what the model knows; adds signs, imports datasets "
     "and trains; consented, pseudonymous recording sessions.", False)],
    [("Accessibility and privacy: ", True), ("large text, high contrast, keyboard use, works on phones; video stays in "
     "the browser; optional access code.", False)],
]:
    bullet(b)
heading("1.4 Technology")
table(["Layer", "Technology", "Role"], [
    ["Browser", "HTML, CSS, JavaScript (no framework), MediaPipe Tasks (WASM)", "Camera, landmarks, segmentation, user interface, speech"],
    ["Server", "Python, FastAPI, Uvicorn", "REST API, storage, training, translation"],
    ["Recognition", "Temporal 1D convolutional network (PyTorch, CPU)", "Classifies one sign from its landmark sequence"],
    ["Grammar", "Rule-based (translator.py, reverse.py)", "ISL sign order to English and back"],
    ["Data", "INCLUDE dataset (CC BY 4.0), letters/digits photos, own recordings", "Training examples (landmarks only)"],
], [1.2, 2.8, 2.5])
heading("1.5 Architecture")
text("Fig 1 shows where each part runs. The browser turns the camera picture into landmark points, cuts the stream "
     "into signs and sends one sign at a time to the server. The server normalises the landmarks, classifies the "
     "sign, applies the grammar rules and stores samples, the model and the conversation history in the data folder.", keep=True)
figure("architecture.png", "Architecture of the ISL Translator (drawn from the code)", 6.4)
heading("1.6 Measured quality (from the Lab 10 record)")
table(["Measure", "Result"], [
    ["Recognition, recording sessions held out", "54.7% top-1, 73.3% top-3 (618 clips)"],
    ["Recognition, cross-validation by clip (optimistic)", "92.2% accuracy, macro-F1 0.909"],
    ["Response time of /api/predict", "p50 30 ms with 1 client, 72 ms with 5 clients; no errors"],
    ["Automated tests", "136 Python tests, 47 JavaScript tests, 95 browser checks - all passing"],
], [3.0, 3.5])

# ---- 2. flowcharts ------------------------------------------------------------------------------------------
heading("2. Flowcharts")
text("A flowchart shows the steps of a process and the decisions between them. Symbols used:")
table(["Symbol", "Meaning"], [
    ["Rounded rectangle (terminator)", "Start or end of the process"],
    ["Rectangle (process)", "A step that is carried out"],
    ["Rectangle with double sides", "A predefined process (a module or service that is called)"],
    ["Diamond (decision)", "A yes/no or multi-way question; the arrows are labelled with the answers"],
    ["Parallelogram (input/output)", "Data coming in (camera, typed text) or going out (screen, speech, file)"],
], [2.6, 3.9])
heading("2.1 Sign to English (Translate, Words & sentences mode)")
text("Fig 2 follows one sentence. Each camera frame is reduced to landmarks. A sign starts when a hand is raised "
     "above the raise line for three frames and ends when the hands are lowered for 0.45 s, held still for 0.9 s or "
     "Space is pressed; shorter movements (under 0.3 s or with fewer than 5 hand frames) are discarded. The sign is "
     "classified among word and phrase signs only. A confident sign becomes a chip, an uncertain one a chip with "
     "\"?\" that is not spoken, and an unrecognised one asks the signer to repeat. After a 2.5 s pause the grammar "
     "rules turn the chips into an English sentence, which is shown, optionally spoken and saved.", keep=True)
figure("flow_sign_to_text.png", "Flowchart: sign to English in Words & sentences mode", 4.3)
heading("2.2 Training the model (Teach & Train)")
text("Fig 3 shows how signs are taught. Examples come from the camera or from a folder of videos or photos; only "
     "landmarks are kept. Training needs at least 3 examples per sign and at least 2 signs. Each example is augmented "
     "ten times, three model types are compared by cross-validation, and the best one is trained on all data and "
     "saved. A separate held-out evaluation calibrates the confidence cut-offs.", keep=True)
figure("flow_training.png", "Flowchart: adding signs and training the model", 4.2)
heading("2.3 English to signs (Text to Sign)")
text("Fig 4 shows the reverse direction. Words that ISL does not sign are dropped, the rest are put into ISL order "
     "(time first, verb last, question word last), and each word is replayed from a recording, fingerspelled if no "
     "sign is known, or marked as unknown.", keep=True)
figure("flow_text_to_sign.png", "Flowchart: English sentence to signs", 4.2)

# ---- 3. UML diagrams --------------------------------------------------------------------------------------------
heading("3. UML Diagrams")
text("The following diagrams were drawn in StarUML during the design of the system (ISL.pdf). Each is shown with "
     "an explanation and a note on how it is realised in the implemented application, version 2.1.0.")

UML = [
    ("3.1 Use Case Diagram", "uml_use_case.png", 5.6, "Use case diagram",
     "A use case diagram shows who uses the system (actors) and what they can do with it (use cases).",
     [("Actors: ", "Signer, Listener and ML Engineer."),
      ("Signer: ", "Start Translation Session, Perform Gesture and End Translation Session. Perform Gesture includes "
                   "Translate Gesture to Text, which in turn includes Extract Pose Landmarks, Classify Gesture and Log "
                   "Gesture Entry."),
      ("Listener: ", "View Translated Text and Review Translation Log, which is extended by Export Translation Log."),
      ("ML Engineer: ", "Train Gesture Model, which includes Collect Gesture Dataset.")],
     "In the application: the Signer's use cases are the Translate tab; View Translated Text is the sentence and "
     "speech output; the log is the conversation history (Download .txt exports it); Train Gesture Model and Collect "
     "Gesture Dataset are the Teach & Train and Record signers tabs."),
    ("3.2 Class Diagram", "uml_class.png", 5.6, "Class diagram",
     "A class diagram shows the classes of the system with their attributes and operations and the relationships "
     "between them (association, generalisation).",
     [("ISLRecognitionSystem ", "coordinates everything: startSession(), captureAndTranslate(), endSession()."),
      ("WebcamCapture -> PoseExtractor -> Landmark: ", "frames are captured and turned into landmarks (x, y, z, confidence)."),
      ("GestureClassifier ", "(classify(), loadModel()) recognises a Gesture (gestureId, label), which is specialised "
                             "into DigitGesture (digitValue) and PhraseGesture (phraseText)."),
      ("Signer, TranslationSession, TranslationLog: ", "a signer performs gestures in a session; the session logs "
                                                         "entries in a TranslationLog (addEntry(), exportLog()).")],
     "In the application the classes map to modules (table in section 4); Gesture's subclasses became sign kinds "
     "(word, phrase, letter, digit) in the vocabulary."),
    ("3.3 Object Diagram", "uml_object.png", 5.6, "Object diagram",
     "An object diagram is a snapshot of the system at one moment: concrete objects, their attribute values and links.",
     [("system01 ", "(ISL-SYS-01, two active sessions) is linked to classifier01 (model v1.2) and two signers, "
                    "signer201 Ananya Rao and signer202 Karan Mehta."),
      ("session301 and session302 ", "are completed sessions with start and end times; their logs log401 and log402 "
                                      "hold \"Five; May I go out\" and \"Three; I have a doubt\"."),
      ("gesture101 ", "is a DigitGesture (label Five, value 5) and gesture102 a PhraseGesture (May I go out).")],
     "In the application signers are pseudonymous IDs such as S-3f9a1c (no names are stored, for privacy), and the "
     "classifier is the saved model file (model.joblib)."),
    ("3.4 Sequence Diagram", "uml_sequence.png", 6.3, "Sequence diagram: Translate Gesture to Text",
     "A sequence diagram shows the messages exchanged between objects over time for one scenario.",
     [("Start: ", "the Signer starts a session; the app opens a TranslationSession and starts the camera."),
      ("loop [session is active]: ", "for every gesture the app gets frames, the extractor detects hand and pose "
                                      "landmarks, and the classifier predicts the gesture with a confidence."),
      ("alt [confidence >= 0.70]: ", "the gesture is logged and its text displayed to the Listener; [else] the "
                                      "Signer is asked to repeat the gesture."),
      ("End: ", "the camera stops, the session ends and the translation log is exported.")],
     "In the application the single 0.70 cut-off became three calibrated states (confident, uncertain, not "
     "understood), and the browser does the frame and landmark steps before calling the server (Fig 2)."),
    ("3.5 Activity Diagram", "uml_activity.png", 4.4, "Activity diagram: Translate Gesture",
     "An activity diagram is the UML form of a flowchart: actions, decisions, merges, and fork/join bars for "
     "actions that happen in parallel.",
     [("Set-up: ", "launch, load the classifier (or show a load error), start the session and initialise the webcam "
                   "(or show Camera Not Found)."),
      ("Main loop: ", "capture frames and extract landmarks; with no hands, continue capturing; with hands, classify."),
      ("Decision: ", "below 0.70 the signer is prompted to repeat; otherwise a fork runs Display Translated Text and "
                     "Log Gesture Entry in parallel, joined before the next gesture."),
      ("End: ", "on end session the webcam stops and the log is exported.")],
     "Fig 2 is the flowchart of the same activity in the current application."),
    ("3.6 State Machine Diagram", "uml_state_machine.png", 4.6, "State machine diagram: Translation Session",
     "A state machine diagram shows the states of an object and the events that move it from one state to another.",
     [("Start-up: ", "Idle -> Loading Model -> Ready -> Initializing Camera; a failed load or a missing camera leads "
                     "to Error."),
      ("Recognition cycle: ", "Capturing Frames -> Extracting Landmarks -> Classifying Gesture -> Displaying Text -> "
                              "Logging Entry, back to Capturing Frames while the session is active; low confidence "
                              "returns to Capturing Frames with promptRepeat()."),
      ("Pause and end: ", "Capturing Frames <-> Paused; endSession requested -> Ending Session (stop capture, export "
                          "log) -> final state.")],
     "In the application the sign segmenter has the states Idle, Recording and Blocked (waiting for the hands to be "
     "lowered); these transitions are covered by the state-transition tests of Lab 10."),
    ("3.7 Package Diagram", "uml_package.png", 5.4, "Package diagram",
     "A package diagram groups classes into packages and shows the dependencies between packages.",
     [("Packages: ", "Session Management, Capture Management, Pose Processing, Gesture Recognition, Reports & Logging."),
      ("Dependencies («uses»): ", "Session Management uses Capture Management and Gesture Recognition; Pose "
                                  "Processing uses Capture Management; Gesture Recognition uses Pose Processing; "
                                  "Reports & Logging uses Session Management.")],
     "In the application the packages are the frontend/js modules (capture, pose, segmentation, UI) and the backend "
     "modules (features, model, translator, store) - see section 4."),
    ("3.8 Component Diagram", "uml_component.png", 6.0, "Component diagram",
     "A component diagram shows the replaceable parts of the system and the interfaces they provide and use.",
     [("Interfaces: ", "Capture Management provides ICaptureControl (to Pose Processing) and IFrameProvider (to Session "
                       "Management); Pose Processing provides IPoseData to Gesture Recognition; Gesture Recognition "
                       "provides IGestureResult to Session Management; Reports & Logging provides ILogWriter.")],
     "In the application the interfaces are concrete: the landmark frame format sent by the browser, the REST "
     "endpoints /api/predict and /api/translate, and the history API used for the log."),
    ("3.9 Deployment Diagram", "uml_deployment.png", 6.3, "Deployment diagram",
     "A deployment diagram shows the hardware nodes and the software artefacts deployed on them.",
     [("Nodes: ", "a Webcam (USB video driver) connected by USB 2.0 to the Signer's Workstation Laptop PC, which runs "
                  "ISLRecognitionApp.exe, MediaPipeHolistic.dll, isl_gesture_classifier.pt and translation_log.txt."),
      ("Training: ", "a Model Training Workstation with train_model.py and isl_gesture_dataset; the model is moved to "
                     "the laptop by offline file transfer.")],
     "In the application the laptop runs a browser and the Python server (python run.py) instead of an .exe; the "
     "same server can also run on a college server with HTTPS so that phones can connect. Training runs inside the "
     "app (Teach & Train) and the model is stored as data/models/model.joblib."),
]
for title, img, width, cap, theory, points, impl in UML:
    heading(title)
    text(theory, keep=True)
    figure(img, cap + " (team design, StarUML)", width)
    for lab, desc in points:
        bullet([(lab, True), (desc, False)])
    text([("Implementation: ", True), (impl, False)])

# ---- 4. design to implementation ----------------------------------------------------------------------------
heading("4. From Design to Implementation")
text("The table maps the design elements of the UML diagrams to the modules of version 2.1.0. Where the "
     "implementation differs from the design, the reason is given.")
table(["Design element", "Implemented in", "Note"], [
    ["ISLRecognitionSystem", "backend/app.py (server), frontend/js/main.js (UI)", "Split into a browser part and a server part"],
    ["WebcamCapture", "frontend/js/tracker.js (getUserMedia)", "Runs in the browser; video is never uploaded"],
    ["PoseExtractor, Landmark", "MediaPipe Hand/Pose/Face models in tracker.js; backend/features.py", "Landmarks normalised to the shoulders"],
    ["Segmentation (part of the activity)", "frontend/js/segmenter.js, fingerspell.js", "Raise/lower hands; hold still for letters"],
    ["GestureClassifier", "backend/model.py, backend/seqnet.py", "Temporal 1D-CNN chosen by cross-validation"],
    ["Gesture, DigitGesture, PhraseGesture", "Vocabulary entries (store.py): word, phrase, letter, digit", "Letters and digits only in Fingerspell mode"],
    ["confidence >= 0.70", "backend/model.py confidence_state, frontend/js/confidence.js", "Three states with calibrated cut-offs"],
    ["Translate to text", "backend/translator.py", "Grammar rules build English sentences"],
    ["TranslationSession, TranslationLog", "Translate tab state; history API (store.py)", "History download replaces exportLog()"],
    ["Signer", "backend/people.py (pseudonymous IDs, consent)", "No names stored"],
    ["train_model.py, dataset", "Teach & Train tab; scripts/import_videos.py, evaluate.py", "Training inside the app"],
    ["Deployment: .exe on a laptop", "Browser + FastAPI server (run.py); optional HTTPS server", "Also works on phones"],
], [1.9, 2.6, 2.0], size=10)

heading("5. Procedure")
for i, s in enumerate([
    "Identified the actors and use cases of the ISL Translator and drew the use case diagram in StarUML.",
    "Modelled the classes and their relationships (class diagram) and a snapshot of objects (object diagram).",
    "Modelled the Translate Gesture to Text scenario as a sequence diagram, and the same behaviour as an activity "
    "diagram and as a state machine of the translation session.",
    "Grouped the classes into packages and components with their interfaces, and drew the deployment on hardware.",
    "Exported the diagrams from StarUML (ISL.pdf) and cropped them for this record.",
    "Read the implemented code and drew the flowcharts and the architecture figure from it (make_figures.py).",
    "Mapped every design element to the implementation and noted the differences (section 4).",
], 1):
    text(f"{i}. {s}", after=2)

heading("6. Result")
text("The ISL Translator was described (purpose, users, features, technology, architecture and measured quality), "
     "its three main processes were presented as flowcharts, and its design was documented with nine UML diagrams, "
     "each explained and mapped to the implemented application. The design and the implementation agree in structure; "
     "the main changes are that capture and landmark extraction moved into the browser, a single confidence cut-off "
     "became three calibrated confidence states, and the vocabulary grew from digits and phrases to words, adjectives "
     "and fingerspelling with sentence building.")

doc.core_properties.title = "SE Lab 11 - ISL Translator: Application, Flowcharts and UML Diagrams"
doc.save(str(OUT))
print("wrote", OUT)
