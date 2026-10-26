"""Builds Lab10_Software_Testing_Record_FINAL.docx from the record template and docs/lab10/results.json.

Keeps the draft's cover page, styles (Times New Roman 12), page layout and table look (Table Grid, grey bold
header, 10.5 pt cells) and rewrites the body from "Aim:" onwards with measured results only.

    python docs/lab10/build_record.py [template.docx results.json out.docx]
    (defaults: docs/lab10/Lab10_record_template.docx, docs/lab10/results.json,
     docs/lab10/Lab10_Software_Testing_Record_FINAL.docx)
"""
import copy
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

_HERE = Path(__file__).resolve().parent
DRAFT, RESULTS, OUT = (Path(a) for a in sys.argv[1:4]) if len(sys.argv) > 3 else (
    _HERE / "Lab10_record_template.docx", _HERE / "results.json", _HERE / "Lab10_Software_Testing_Record_FINAL.docx")
R = json.loads(RESULTS.read_text(encoding="utf-8"))
HERE = RESULTS.parent
doc = Document(str(DRAFT))
body = doc.element.body

# ---- keep the cover (title lines up to the subtitle), drop everything after it -----------------------------
paras = doc.paragraphs
keep_until = next(i for i, p in enumerate(paras) if p.text.strip() == "Aim:")
anchor = paras[keep_until - 1]._p
removing = False
for el in list(body):
    if el is anchor:
        removing = True
        continue
    if removing and el.tag != qn("w:sectPr"):
        body.remove(el)

FONT = "Times New Roman"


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


def text(t, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4):
    p = doc.add_paragraph()
    p.alignment = align
    if isinstance(t, str):
        t = [(t, False)]
    for s, b in t:
        _run(p, s, bold=b or None, italic=italic, size=size)
    p.paragraph_format.space_after = Pt(after)
    return p


def bullet(parts):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if isinstance(parts, str):
        parts = [(parts, False)]
    for s, b in parts:
        _run(p, s, bold=b or None, size=12)
    p.paragraph_format.space_after = Pt(1)
    return p


def mono(lines, size=9):
    for ln in lines:
        p = doc.add_paragraph()
        r = _run(p, ln, size=size)
        r.font.name = "Consolas"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        p.paragraph_format.space_after = Pt(0)


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _no_split(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)


def _repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    trPr.append(el)


def table(headers, rows, widths, size=10.5):
    """widths in inches; total must fit the 6.5 in text width."""
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblPr.append(layout)
    for row_cells, vals, head in [(t.rows[0].cells, headers, True)]:
        for c, v, w in zip(row_cells, vals, widths):
            c.width = Inches(w)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            c.paragraphs[0].paragraph_format.keep_with_next = True   # never leave a header row alone at a page end
            _run(c.paragraphs[0], str(v), bold=True, size=size)
            _shade(c, "D9D9D9")
    _repeat_header(t.rows[0])
    for vals in rows:
        r = t.add_row()
        _no_split(r)
        for c, v, w in zip(r.cells, vals, widths):
            c.width = Inches(w)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            _run(c.paragraphs[0], str(v), size=size)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption, width=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    full = (HERE / path)
    if full.exists():
        p.add_run().add_picture(str(full), width=Inches(width))
    else:
        _run(p, f"[SCREENSHOT TO BE TAKEN: {path}]", bold=True)
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _run(c, caption, size=10, italic=True)
    c.paragraph_format.space_after = Pt(8)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


S = R["sections"]

# ---- cover: "Submitted by" block under the title -------------------------------------------------------------
sub = doc.add_paragraph()
_run(sub, "Submitted by:", bold=True, size=12)
sub.paragraph_format.space_before = Pt(6)
sub.paragraph_format.space_after = Pt(3)
sub.paragraph_format.keep_with_next = True
table(["Name", "Registration No."], R["cover"]["members"], [3.0, 2.2], size=12)
dt = doc.add_paragraph()
_run(dt, "Date: ", bold=True, size=12)
_run(dt, R["cover"]["date"], size=12)
dt.paragraph_format.space_after = Pt(4)

heading("Aim:")
text(S["aim"])
heading("Software Under Test:")
for t_ in S["sut"]:
    text(t_)

heading("1. Objectives")
for b in S["objectives"]:
    bullet(b)

heading("2. Tools Used")
table(["Purpose", "Tool (version)", "Used for"], S["tools"], [1.55, 1.85, 3.1])

heading("3. Test Strategy")
text(S["strategy"])
table(["Level", "What is tested", "Automation"], S["levels"], [1.3, 3.4, 1.8])

heading("4. Test Design")
text("Every row below names the automated test that implements it (file::test). All of them pass on the final build.")
for sec in S["design"]:
    heading(sec["title"])
    if sec.get("intro"):
        text(sec["intro"])
    table(sec["headers"], sec["rows"], sec["widths"], size=9)
    if sec.get("note"):
        text(sec["note"], size=10.5)

heading("5. Execution Results")
heading("5.1 Automated suites")
table(["Suite", "Scope", "Result"], S["suites"], [2.0, 3.0, 1.5])
text([("Result summary: ", True), (S["suites_summary"], False)])
heading("5.2 Static analysis")
table(["Tool", "Finding"], S["static"], [1.4, 5.1])
text("Bandit findings and what was done with each (final scan, backend/, scripts/, run.py):", size=11).paragraph_format.keep_with_next = True
table(["Finding", "Sev.", "File:line", "Action"], S["bandit"], [1.35, 0.6, 1.75, 2.8], size=9.5)
heading("5.3 Code coverage")
text(S["coverage_intro"])
table(["Module (backend/)", "Statements", "Statement cov.", "Branches", "Branch cov."], S["coverage"],
      [1.9, 1.1, 1.2, 1.1, 1.2], size=10)
text(S["coverage_note"], size=11)
heading("5.4 Performance (load test on /api/predict)")
table(["Concurrent clients", "Requests", "Median (p50)", "p95", "Errors"], S["load"], [1.5, 1.1, 1.3, 1.3, 1.3])
text(S["load_note"], size=11)
heading("5.5 Recognition quality (model evaluation)")
table(["Evaluation", "Result"], S["quality"], [2.7, 3.8], size=10)
text("Demo words, F1 from the trainer's cross-validation (same measure for both models); gate: keep the new model "
     "only if every demo word has F1 ≥ 0.80.", size=11).paragraph_format.keep_with_next = True
table(["Sign", "F1 before (73 signs)", f"F1 after ({S['n_signs_after']} signs)", "Change", "≥ 0.80"], S["demo"],
      [1.6, 1.4, 1.4, 1.0, 1.1], size=10)
text(S["quality_note"], size=11)

heading("6. Defect Log")
table(["ID", "Defect", "Found by", "Sev.", "Fix and retest"], S["defects"], [0.4, 2.15, 1.15, 0.65, 2.15], size=9.5)

heading("7. Screenshots of the Test Runs")
for f in S["figures"]:
    figure(f["file"], f["caption"], f.get("width", 6.3))

heading("8. Conclusion")
for t_ in S["conclusion"]:
    text(t_)
heading("9. Limitations")
for b in S["limitations"]:
    bullet(b)
heading("Appendix: Commands to Reproduce")
mono(S["commands"], size=8)

doc.core_properties.title = "SE Lab 10 - Software Testing of the ISL Translator"
doc.save(str(OUT))
print("wrote", OUT)
