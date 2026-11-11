"""Build the behaviour-feature validation table (Word) from eval/feature_validation.csv and the returned annotation sheets.

Run:  uv run --with numpy,pandas,openpyxl,python-docx python docs/make_feature_validation_table.py <folder with annotation sheets and key.csv>
"""
import pathlib, sys
import numpy as np, pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

P = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(P / "notebooks"))
import features_lib as L

SHEETS = sys.argv[1]
NO, ITEMS = L.NOT_OBS, list(L.FRAME_ITEMS)
NAMES = {"smiling": "Smiling", "gaze": "Gaze direction", "head": "Head position", "hands_visible": "Hands visible",
         "gesturing": "Gesturing", "self_touch": "Self-touch"}
val = pd.read_csv(P / "eval" / "feature_validation.csv")

def load(r):
    s = pd.read_excel(f"{SHEETS}/annotation_rater_{r}.xlsx", sheet_name="Annotate", dtype=str).set_index("frame_id")
    return s[ITEMS].apply(lambda c: c.map(lambda v: L.norm(v) if isinstance(v, str) and v.strip() else np.nan))
def rules(s):
    s = s.copy(); h = s.hands_visible == "no"
    s.loc[h, "gesturing"] = NO; s.loc[h & (s.self_touch == NO), "self_touch"] = "no"
    return s
A, B = load("A"), load("B")
key = pd.read_csv(f"{SHEETS}/key.csv").set_index("frame_id")
Q = key[[f"qwen_{i}" for i in ITEMS]].set_axis(ITEMS, axis=1).reindex(A.index)
def both_judged(a, b, q):
    c = a.where(a == b)
    return {i: int((c[i].notna() & (c[i] != NO) & q[i].notna() & (q[i] != NO)).sum()) for i in ITEMS}
N_BOTH = {"raw": both_judged(A, B, Q), "rules: humans + Qwen": both_judged(rules(A), rules(B), rules(Q))}

INK, MUTED, ACCENT = RGBColor(0x1B, 0x22, 0x30), RGBColor(0x5B, 0x65, 0x77), RGBColor(0x2C, 0x4C, 0x9C)
doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(29.7), Cm(21)
sec.left_margin = sec.right_margin = Cm(1.8)
sec.top_margin = sec.bottom_margin = Cm(1.6)
st = doc.styles["Normal"]
st.font.name, st.font.size, st.font.color.rgb = "Calibri", Pt(10.5), INK
st.paragraph_format.space_after = Pt(5)
for name, size in [("Heading 1", 14), ("Heading 2", 12)]:
    h = doc.styles[name]
    h.font.name, h.font.size, h.font.color.rgb, h.font.bold = "Calibri", Pt(size), ACCENT, True
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    h.paragraph_format.keep_with_next = True

def para(text, size=None, color=None, italic=False, after=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    if size: r.font.size = Pt(size)
    if color: r.font.color.rgb = color
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p

def bullets(items):
    for lead, text in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(lead).bold = True
        p.add_run(text)
        p.paragraph_format.space_after = Pt(2)

def shade(cell, fill):
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(s)

def table(header, rows, widths, note=None, left=(0,), font=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size = True, Pt(font)
        shade(c, "E6ECF8")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(font)
            if i not in left:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(0)
    if note:
        para(note, size=8.5, color=MUTED, italic=True, after=8)

f2 = lambda v: f"{v:.2f}".replace("0.", ".", 1)
fci = lambda s: s.replace("0.", ".")
pc = lambda v: f"{100 * v:.0f}%"
pc1 = lambda v: f"{100 * v:.1f}%"

def main_rows(version):
    rows = []
    for i in ITEMS:
        r = val[(val.version == version) & (val.label == i)].iloc[0]
        rows.append([NAMES[i], f"{f2(r['A–B κ'])} {fci(r['A–B κ CI'])}", pc(r["A–B % agree"]),
                     f"{f2(r['Qwen–consensus κ'])} {fci(r['Qwen–consensus κ CI'])}", pc(r["Qwen–consensus % agree"]),
                     int(r["Qwen–consensus n"]), f"{f2(r['Qwen–consensus F1'])} ({N_BOTH[version][i]})",
                     pc1(r["not_observable A"]), pc1(r["not_observable B"]), pc1(r["not_observable Qwen"])])
    return rows

HEAD = ["Label", "Human–human κ [95% CI]", "Human–human % agreement", "Qwen–human κ [95% CI]", "Qwen–human % agreement", "n (consensus frames)",
        "F1 (n judged by both)", "Not observable: rater A", "Not observable: rater B", "Not observable: Qwen"]
W = [3.1, 3.6, 2.2, 3.6, 2.2, 2, 2.3, 2, 2, 2]

t = doc.add_paragraph()
r = t.add_run("Validation of the Qwen3-VL behaviour labels against human annotation")
r.bold, r.font.size = True, Pt(17)
t.paragraph_format.space_after = Pt(2)
para("ICT302 Team Croton · response to Dr Noor's request of 1 November 2026 (point 2) · task #13 · annotators: Mahsa Mohammad Ahrari and Sacaria",
     size=9.5, color=MUTED, after=8)

doc.add_heading("Method", 1)
bullets([
    ("Sample. ", "144 frames from 144 different participants, 24 per interview question. 36 were drawn at random. The other 108 were "
                 "over-sampled from frames where Qwen3-VL reported a behaviour or a not-observable label, so that present, absent and "
                 "hard cases are all represented."),
    ("Annotation. ", "Two team members labelled every frame independently, using the same definitions as the Qwen3-VL prompt, without "
                     "seeing the model's answers. One cell was left empty (rater A, gesturing)."),
    ("Measures. ", "Cohen's κ and % agreement, with 95% CIs from 2,000 bootstrap resamples of frames. Qwen3-VL is compared with the human "
                   "consensus, i.e. frames where both annotators gave the same answer. F1 is computed on frames that both sides judged "
                   "observable: for \"yes\" on the binary labels, macro-averaged over categories for gaze and head."),
    ("Rule for frames without visible hands. ", "The annotation guide states that gesturing is not observable when no hand is visible, and that "
     "self-touch is \"no\" when the face area is visible and untouched. On frames without visible hands, rater A answered \"no\" to both and "
     "rater B \"not observable\" to both. Table 1 applies the guide's two rules to both annotators and to Qwen3-VL, so all are compared on the "
     "same basis. Table 2 gives the unmodified answers."),
])

doc.add_heading("Table 1. Agreement per label, with the guide's hand rules applied to annotators and Qwen3-VL", 1)
table(HEAD, main_rows("rules: humans + Qwen"), W,
      note="κ interpretation (Landis & Koch, 1977): .21–.40 fair, .41–.60 moderate, .61–.80 substantial, .81–1.00 almost perfect. The rules affect only "
           "gesturing and self-touch. κ is unstable when one category dominates (head: mostly frontal), so read it with % agreement.")

doc.add_page_break()
doc.add_heading("Reliability by label (proposed reading)", 1)
table(["Label", "Reliability", "Evidence and limitation"], [
    ["Hands visible", "High when answered", "Annotators agree almost perfectly (κ = .98). Qwen3-VL F1 = .97, but it answers not observable on 22% of frames, where annotators never do."],
    ["Smiling", "High when answered", "Annotators substantial (κ = .69). Qwen3-VL F1 = .96, with 21% not observable against 1–6% for annotators."],
    ["Self-touch", "Good when answered", "After the rule, annotators κ = .84 and Qwen3-VL F1 = .96. Unmodified human agreement is only κ = .17 because the two annotators treated hidden hands differently."],
    ["Gesturing", "Limited by framing", "After the rule, annotators κ = .84. Hands are out of view on most frames (about 70% not observable), and only a small number of frames could be compared on F1, so this estimate is imprecise."],
    ["Gaze direction", "Moderate", "Annotators κ = .52, so the question is hard for people too. Qwen3-VL tends to answer \"camera\" on frames where annotators chose another direction."],
    ["Head position", "Low for non-frontal positions", "Annotators κ = .50. Qwen3-VL labelled 7 of 8 tilted heads as frontal (macro-F1 = .49). Frontal itself is identified well."],
], [3.6, 3.8, 17.6], left=(0, 1, 2))

doc.add_heading("Limitations of this validation", 1)
bullets([
    ("Enriched sample. ", "Three quarters of the frames were selected for behaviours or hard cases, so the values are not estimates of accuracy over all 31,008 frames."),
    ("Consensus frames. ", "Frames on which the annotators disagreed are excluded from the Qwen3-VL comparison, which can make it look better than it is, especially for gaze."),
    ("Post-hoc harmonisation. ", "The hand rules were applied after annotation, because the annotators had interpreted these two labels differently. Table 2 keeps the original answers."),
    ("Not-observable use. ", "Qwen3-VL answers not observable much more often than people do. Features are computed only over frames with an answer, so this reduces the data used per participant rather than adding wrong labels."),
])

doc.add_page_break()
doc.add_heading("Table 2. Agreement per label, unmodified answers", 1)
table(HEAD, main_rows("raw"), W, note="Gesturing and self-touch are low between annotators because of the different handling of frames without visible hands (see Method).")

doc.add_heading("Table 3. Qwen3-VL against each annotator separately (hand rules applied)", 1)
rows = []
for i in ITEMS:
    r = val[(val.version == "rules: humans + Qwen") & (val.label == i)].iloc[0]
    rows.append([NAMES[i], f"{f2(r['Qwen–A κ'])} {fci(r['Qwen–A κ CI'])}", pc(r["Qwen–A % agree"]), f2(r["Qwen–A F1"]),
                 f"{f2(r['Qwen–B κ'])} {fci(r['Qwen–B κ CI'])}", pc(r["Qwen–B % agree"]), f2(r["Qwen–B F1"])])
table(["Label", "Qwen–rater A κ [95% CI]", "% agreement", "F1", "Qwen–rater B κ [95% CI]", "% agreement", "F1"], rows, [4, 5, 2.6, 2, 5, 2.6, 2],
      note="Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159–174.")

out = P / "docs" / "Feature_Validation_Table.docx"
doc.save(out)
print("saved", out.name)
for row in main_rows("rules: humans + Qwen"):
    print(row)
