"""Draws the Lab 11 flowcharts and the architecture diagram of the current app (SVG -> PNG via Playwright).

Standard flowchart symbols: terminator (rounded), process (rectangle), predefined process (double sides),
decision (diamond), input/output (parallelogram). Every step and constant is taken from the code:
frontend/js/segmenter.js, fingerspell.js, main.js, backend/model.py, translator.py, reverse.py.

    python docs/lab11/make_figures.py
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "figures"
FONT = "Arial, Helvetica, sans-serif"
INK = "#1f2937"


class Chart:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def text(self, cx, cy, text, size=13, bold=False, anchor="middle", italic=False):
        lines = text.split("\n")
        y0 = cy - (len(lines) - 1) * (size + 3) / 2 + size * 0.35
        for i, ln in enumerate(lines):
            self.parts.append(f'<text x="{cx}" y="{y0 + i * (size + 3):.1f}" font-size="{size}" text-anchor="{anchor}" '
                              f'font-family="{FONT}"{" font-weight=\"bold\"" if bold else ""}'
                              f'{" font-style=\"italic\"" if italic else ""}>{ln}</text>')

    def node(self, kind, cx, cy, w, h, text, fill="#ffffff", size=13):
        x, y = cx - w / 2, cy - h / 2
        st = f'fill="{fill}" stroke="{INK}" stroke-width="1.6"'
        if kind == "term":
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" {st}/>')
        elif kind == "proc":
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {st}/>')
        elif kind == "sub":
            self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {st}/>')
            for dx in (10, w - 10):
                self.parts.append(f'<line x1="{x + dx}" y1="{y}" x2="{x + dx}" y2="{y + h}" stroke="{INK}" stroke-width="1.6"/>')
        elif kind == "dec":
            self.parts.append(f'<polygon points="{cx},{y} {x + w},{cy} {cx},{y + h} {x},{cy}" {st}/>')
        elif kind == "io":
            s = 18
            self.parts.append(f'<polygon points="{x + s},{y} {x + w},{y} {x + w - s},{y + h} {x},{y + h}" {st}/>')
        self.text(cx, cy, text, size)

    def line(self, pts):
        """A connector without an arrowhead (joins another line)."""
        d = " ".join(f"{x},{y}" for x, y in pts)
        self.parts.append(f'<polyline points="{d}" fill="none" stroke="{INK}" stroke-width="1.5"/>')

    def edge(self, pts, label=None, at=None, anchor="start"):
        d = " ".join(f"{x},{y}" for x, y in pts)
        self.parts.append(f'<polyline points="{d}" fill="none" stroke="{INK}" stroke-width="1.5" marker-end="url(#a)"/>')
        if label:
            lx, ly = at or pts[0]
            self.parts.append(f'<text x="{lx}" y="{ly}" font-size="12" font-style="italic" text-anchor="{anchor}" '
                              f'font-family="{FONT}" fill="#111827">{label}</text>')

    def group(self, x, y, w, h, title, fill):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="#6b7280" '
                          f'stroke-width="1.4" stroke-dasharray="6 4"/>')
        self.parts.append(f'<text x="{x + 12}" y="{y + 22}" font-size="14" font-weight="bold" font-family="{FONT}">{title}</text>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
                '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>'
                f'<rect width="100%" height="100%" fill="white"/>{"".join(self.parts)}</svg>')


def sign_to_text():
    """Translate tab, Words & sentences mode (segmenter.js, main.js recognize/finishSentence, model.py, translator.py)."""
    c = Chart(900, 1400)
    X = 400
    c.node("term", X, 35, 170, 44, "Start (camera on)", "#e5e7eb")
    c.node("io", X, 105, 300, 48, "Camera frame in the browser")
    c.node("sub", X, 180, 360, 54, "MediaPipe: 21 points per hand,\n7 upper-body points (landmarks only)")
    c.node("dec", X, 280, 300, 100, "Hands raised above the\nraise line for 3 frames?")
    c.node("proc", X, 385, 280, 46, "Record the sign segment")
    c.node("dec", X, 490, 330, 110, "Hands lowered 0.45 s,\nheld still 0.9 s,\nor Space pressed?")
    c.node("dec", X, 615, 300, 100, "Segment >= 0.3 s with\n>= 5 hand frames?")
    c.node("proc", X + 330, 615, 170, 50, "Discard: accidental\nmovement")
    c.node("sub", X, 715, 330, 46, "POST /api/predict (mode = words)")
    c.node("proc", X, 795, 380, 62, "Normalise and resample to 24 steps;\n1D-CNN scores word and phrase signs\n(letters and digits excluded)")
    c.node("dec", X, 905, 260, 96, "Confidence\nstate?")
    c.node("proc", 115, 905, 140, 66, "Show \"Not\nunderstood -\nplease repeat\"")
    c.node("proc", X + 300, 905, 200, 58, "Chip shown with \"?\"\n(not spoken)")
    c.node("proc", X, 1015, 250, 46, "Chip shown (confident)")
    c.node("dec", X, 1115, 330, 100, "Pause of 2.5 s or\n\"Finish sentence\"?")
    c.node("sub", X, 1215, 380, 54, "Grammar rules: ISL sign order ->\nEnglish sentence (translator.py)")
    c.node("io", X, 1290, 380, 50, "Show sentence, speak it (optional),\nsave to history")
    c.node("term", X, 1365, 210, 40, "Ready for next sentence", "#e5e7eb")
    for a, b in [(57, 81), (129, 153), (207, 230), (408, 435), (738, 764), (826, 857), (1038, 1065), (1242, 1265),
                 (1315, 1345)]:
        c.edge([(X, a), (X, b)])
    c.edge([(X, 330), (X, 362)], "Yes", (X + 8, 350))
    c.edge([(X, 545), (X, 565)], "Yes", (X + 8, 560))
    c.edge([(X, 665), (X, 692)], "Yes", (X + 8, 684))
    c.edge([(X, 953), (X, 992)], "confident", (X + 8, 978))
    c.edge([(X, 1165), (X, 1188)], "Yes", (X + 8, 1182))
    # one return line on the far left (x = 30) back to "Camera frame"; the branches join it
    c.line([(30, 1115), (30, 105)])
    c.edge([(30, 105), (X - 152, 105)])
    c.edge([(X - 150, 280), (32, 280)], "No", (X - 190, 272))
    c.edge([(X - 130, 905), (187, 905)], "not understood", (193, 925))
    c.edge([(115, 938), (115, 965), (32, 965)])
    c.edge([(X - 165, 1115), (32, 1115)], "No: keep signing", (X - 169, 1107), "end")
    # keep recording
    c.edge([(X + 165, 490), (X + 200, 490), (X + 200, 385), (X + 140, 385)], "No", (X + 170, 482))
    # too short: discard, back to the camera frame
    c.edge([(X + 150, 615), (X + 245, 615)], "No", (X + 156, 607))
    c.edge([(X + 330, 590), (X + 330, 105), (X + 150, 105)])
    # uncertain: chip with "?", joins the main line
    c.edge([(X + 130, 905), (X + 200, 905)], "uncertain", (X + 133, 897))
    c.edge([(X + 300, 934), (X + 300, 1050), (X + 4, 1050)])
    return c


def training():
    """Teach & Train -> Train model (store.py, import_videos.py, model.py train, scripts/evaluate.py)."""
    c = Chart(820, 1020)
    X = 330
    c.node("term", X, 35, 180, 44, "Start (Teach & Train)", "#e5e7eb")
    c.node("io", X, 110, 400, 56, "Recordings: own camera takes, or a folder\nof videos/photos (e.g. INCLUDE dataset)")
    c.node("sub", X, 195, 400, 56, "MediaPipe extracts landmarks; each clip is\nsaved as a sample with its source and licence")
    c.node("dec", X, 300, 330, 110, ">= 3 samples per sign\nand >= 2 signs?")
    c.node("proc", X + 300, 300, 170, 56, "Message: record\nmore samples")
    c.node("proc", X, 405, 380, 50, "Augment x10: scale, tilt, position,\nspeed, jitter, dropped frames")
    c.node("proc", X, 480, 380, 56, "3-fold cross-validation of SVM,\nlogistic regression and 1D-CNN")
    c.node("proc", X, 560, 380, 50, "Keep the best model; train it on all samples")
    c.node("io", X, 635, 380, 50, "Save model.joblib + novelty reference")
    c.node("dec", X, 740, 340, 110, "Held-out evaluation run?\n(scripts/evaluate.py)")
    c.node("proc", X, 850, 380, 56, "Calibrate confidence cut-offs on\nheld-out recording sessions")
    c.node("proc", X + 330, 850, 180, 56, "Use default\ncut-offs")
    c.node("term", X, 960, 200, 44, "Model ready", "#e5e7eb")
    for a, b in [(57, 82), (138, 167), (223, 245), (430, 452), (508, 535), (585, 610), (660, 685), (878, 938)]:
        c.edge([(X, a), (X, b)])
    c.edge([(X, 355), (X, 380)], "Yes", (X + 8, 372))
    c.edge([(X, 795), (X, 822)], "Yes", (X + 8, 814))
    c.edge([(X + 165, 300), (X + 215, 300)], "No", (X + 170, 292))
    c.edge([(X + 300, 272), (X + 300, 110), (X + 200, 110)])
    c.edge([(X + 170, 740), (X + 330, 740), (X + 330, 822)], "No", (X + 178, 732))
    c.edge([(X + 330, 878), (X + 330, 910), (X + 4, 910)])
    return c


def text_to_sign():
    """Text -> Sign tab (reverse.py plan, main.js showSigns/playPlan)."""
    c = Chart(820, 930)
    X, A = 300, 600                      # main column, alphabet column
    c.node("term", X, 35, 150, 44, "Start", "#e5e7eb")
    c.node("io", X, 105, 360, 50, "English sentence typed or dictated")
    c.node("proc", X, 180, 420, 56, "Drop words ISL does not sign (a, the, is, to);\nturn words into base forms")
    c.node("proc", X, 258, 420, 50, "ISL order: time first, verb last, question last")
    c.node("proc", X, 330, 220, 44, "Take the next word")
    c.node("dec", X, 430, 260, 96, "A recorded sign\nfor this word?")
    c.node("dec", A, 430, 190, 96, "Alphabet\nrecorded?")
    c.node("proc", X, 545, 260, 50, "Replay its recording\nas a skeleton animation")
    c.node("proc", A, 545, 190, 50, "Fingerspell it\nletter by letter")
    c.node("proc", A, 650, 190, 50, "Show it as unknown\n\"[word?]\"")
    c.node("dec", X, 790, 240, 96, "More words?")
    c.node("term", X, 895, 150, 44, "End", "#e5e7eb")
    for a, b in [(57, 80), (130, 152), (208, 233), (283, 308), (352, 382)]:
        c.edge([(X, a), (X, b)])
    c.edge([(X, 478), (X, 520)], "Yes", (X + 8, 504))
    c.edge([(X + 130, 430), (A - 97, 430)], "No", (X + 136, 422))
    c.edge([(A, 478), (A, 520)], "Yes", (A + 8, 504))
    c.edge([(A + 95, 430), (770, 430), (770, 650), (A + 97, 650)], "No", (A + 101, 422))
    # replay, fingerspell and unknown all continue to "More words?"
    c.edge([(X, 570), (X, 742)])
    c.line([(A - 95, 545), (470, 545), (470, 715)])
    c.line([(A, 675), (A, 715), (470, 715)])
    c.edge([(470, 715), (X + 4, 715)])
    c.edge([(X, 838), (X, 873)], "No", (X + 8, 860))
    c.edge([(X - 120, 790), (40, 790), (40, 330), (X - 112, 330)], "Yes", (X - 160, 782))
    return c


def architecture():
    """Where each part runs (frontend/, backend/, data/)."""
    c = Chart(1060, 600)
    c.group(20, 20, 430, 560, "Browser (phone, tablet or laptop)", "#eef2ff")
    c.group(620, 20, 420, 420, "FastAPI server (Python)", "#ecfdf5")
    c.group(620, 460, 420, 120, "Data folder", "#fefce8")
    bx = 235
    c.node("io", bx, 85, 300, 40, "Camera video (never leaves the browser)", size=12)
    c.node("sub", bx, 155, 340, 50, "MediaPipe hand, pose, face models (WASM):\nlandmark points per frame", size=12)
    c.node("proc", bx, 230, 340, 46, "Segmenter (raise / lower hands) and\nfingerspelling hold detector", size=12)
    c.node("proc", bx, 315, 340, 66, "UI tabs: Translate (Words & sentences /\nFingerspell), Text -> Sign, Vocabulary,\nTeach & Train, Record signers", size=12)
    c.node("proc", bx, 405, 340, 46, "Confidence states, chips, Demo words,\nspeech output (Web Speech API)", size=12)
    c.node("proc", bx, 490, 340, 46, "Skeleton player for Text -> Sign", size=12)
    for a, b in [(105, 130), (180, 207), (253, 282), (348, 382), (428, 467)]:
        c.edge([(bx, a), (bx, b)])
    sx = 830
    c.node("proc", sx, 80, 360, 40, "REST API, access code, size limits (app.py)", size=12)
    c.node("proc", sx, 140, 360, 46, "Features: normalise to shoulders,\nresample to 24 steps (features.py)", size=12)
    c.node("proc", sx, 205, 360, 46, "Classifier: temporal 1D-CNN + novelty\nscore; training (model.py, seqnet.py)", size=12)
    c.node("proc", sx, 265, 360, 40, "Grammar: ISL gloss -> English (translator.py)", size=12)
    c.node("proc", sx, 320, 360, 40, "Text -> Sign planner (reverse.py)", size=12)
    c.node("proc", sx, 385, 360, 50, "Storage, consent, backups, importer\n(store.py, people.py, backup.py)", size=12)
    c.node("io", sx, 530, 380, 50, "Landmark samples, vocab.json, model.joblib,\nthresholds, history, consent records", size=12)
    c.edge([(sx, 410), (sx, 503)])
    # browser <-> server; the labels sit in the gap between the two groups
    c.edge([(406, 222), (648, 222)])
    c.text(527, 200, "landmarks of one sign\n(JSON over HTTPS)", 12, italic=True)
    c.edge([(648, 285), (406, 315)])
    c.text(527, 270, "sign, probability, state;\nEnglish sentence", 12, italic=True)
    c.edge([(648, 330), (406, 490)])
    c.text(560, 425, "signs to replay", 12, italic=True)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    charts = {"flow_sign_to_text": sign_to_text(), "flow_training": training(), "flow_text_to_sign": text_to_sign(),
              "architecture": architecture()}
    with sync_playwright() as p:
        b = p.chromium.launch()
        for name, ch in charts.items():
            page = b.new_page(viewport={"width": ch.w, "height": ch.h}, device_scale_factor=2)
            page.set_content(f"<html><body style='margin:0'>{ch.svg()}</body></html>")
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            page.close()
            print("wrote", name)
        b.close()


if __name__ == "__main__":
    main()
