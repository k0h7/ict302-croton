"""Results tables for the paper draft (task #21, for Maryam): H1, H2 (T3a, T3b, T3c, T3f), feature validation.

Inputs (aggregates only): eval/h1_final.csv, eval/task3/*.csv + fig_t3*.png, docs/Feature_Validation_Table.docx (Table 1).
Output: docs/results-tables-2026-11-11/ with ICT302_Results_Tables.docx, LaTeX tables and heatmaps.
Run:  uv run --with pandas,jinja2,python-docx python docs/make_results_tables.py
"""
import pathlib, shutil
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

P = pathlib.Path(__file__).parent.parent
E, T3 = P / "eval", P / "eval" / "task3"
OUT = P / "docs" / "results-tables-2026-11-11"
OUT.mkdir(exist_ok=True)

COMP = {"mean_rating_Integr": "Integrity", "mean_rating_Colleg": "Collegiality", "mean_rating_Soc_vers": "Social versatility",
        "mean_rating_dev_orient": "Development orientation", "mean_rating_hirea": "Interview performance"}
FEAT = {"smile": "Smile", "gaze_camera": "Gaze at camera", "gaze_down": "Gaze down", "gaze_side": "Gaze side", "gaze_up": "Gaze up",
        "head_frontal": "Head frontal", "head_down": "Head down", "head_tilted": "Head tilted", "hands_visible": "Hands visible",
        "gesture": "Gesture", "self_touch": "Self-touch", "gaze_change": "Gaze change", "head_change": "Head change"}
TR = dict(H="Honesty-Humility", E="Emotionality", X="Extraversion", A="Agreeableness", C="Conscientiousness", O="Openness")
HEX = {f"p_{t}_observer": f"{TR[t]}, observer (personality questions)" for t in "HXAC"} \
      | {f"g_{t}_observer": f"{TR[t]}, observer (generic questions)" for t in TR} | {f"{t}_self": f"{TR[t]}, self-report" for t in TR}

def num(v, d):
    if pd.isna(v): return ""
    s = f"{v:.{d}f}".replace("0.", ".", 1)
    return s.replace("-", "") if float(s) == 0 else s.replace("-", "−")
f2 = lambda v: num(v, 2)
f3 = lambda v: num(v, 3)
ci2 = lambda lo, hi: "" if pd.isna(lo) else f"[{f2(lo)}, {f2(hi)}]"
ci3 = lambda lo, hi: "" if pd.isna(lo) else f"[{f3(lo)}, {f3(hi)}]"

# ---------- data ----------
h1 = pd.read_csv(E / "h1_final.csv")
t3a, t3b, t3c = (pd.read_csv(T3 / f) for f in ["t3a_hexaco_competencies.csv", "t3b_features_competencies.csv",
                                                 "t3c_features_competencies_partial.csv"])
t3f = pd.read_csv(T3 / "t3f_incremental_final.csv")
val_doc = Document(P / "docs" / "Feature_Validation_Table.docx")
val_rows = [[c.text for c in r.cells] for r in val_doc.tables[0].rows]  # Table 1 (hand rules on annotators and Qwen)

def short_approach(a):
    a = a.replace("Mean baseline (Training + Validation mean)", "Mean baseline")
    a = a.replace("Direct Qwen3-VL score, ", "Direct Qwen3-VL score, ")
    return a

h1_rows = [[r.outcome, short_approach(r.approach), f3(r.MAE), f3(r.RMSE), f"{f3(r.R2)} {ci3(r.R2_lo, r.R2_hi)}",
            "" if pd.isna(r.r) else f"{f2(r.r)} {ci2(r.r_lo, r.r_hi)}"] for r in h1.itertuples()]

def matrix(t, names):
    s = t.assign(cell=[f2(r) + ("*" if q < .05 else "") for r, q in zip(t.r, t.q_fdr)])
    m = s.pivot(index="variable", columns="competency", values="cell").reindex(index=list(names), columns=list(COMP))
    return [[names[v]] + list(m.loc[v]) for v in m.index]

t3f_rows = [[r.competency, f"{f2(r.r_features)} {ci2(r.r_features_lo, r.r_features_hi)}",
             f"{f2(r.r_hexaco)} {ci2(r.r_hexaco_lo, r.r_hexaco_hi)}", f"{f2(r.r_both)} {ci2(r.r_both_lo, r.r_both_hi)}",
             f3(r.R2_hexaco), f3(r.R2_both), f"{f3(r.dR2)} {ci3(r.dR2_lo, r.dR2_hi)}", f3(r.p_holm)] for r in t3f.itertuples()]

# ---------- LaTeX (for Overleaf) ----------
pd.DataFrame(h1_rows, columns=["Outcome", "Approach", "MAE", "RMSE", "R² [95% CI]", "r [95% CI]"]).set_index(["Outcome", "Approach"]) \
  .to_latex(OUT / "tab_h1_final.tex", escape=True, multirow=True, label="tab:h1_final",
            caption="H1: prediction of Extraversion and Conscientiousness on the held-out Testing split (n = 130). "
                    "95\\% CIs from bootstrap resamples of Testing participants. Calibration fitted on Training, selected on Validation, "
                    "scored once on Testing.")
for src, dst in [("t3a_hexaco_competencies.tex", "tab_t3a_hexaco_competencies.tex"),
                 ("t3b_features_competencies.tex", "tab_t3b_features_competencies.tex"),
                 ("t3c_features_competencies_partial.tex", "tab_t3c_features_competencies_partial.tex"),
                 ("t3f_incremental_final.tex", "tab_t3f_incremental_final.tex"),
                 ("fig_t3a.png", "fig_t3a_hexaco_competencies.png"), ("fig_t3b.png", "fig_t3b_features_competencies.png"),
                 ("fig_t3c.png", "fig_t3c_features_competencies_partial.png")]:
    shutil.copy(T3 / src, OUT / dst)
for c in ["h1_final.csv"]:
    shutil.copy(E / c, OUT / c)
for c in ["t3a_hexaco_competencies.csv", "t3b_features_competencies.csv", "t3c_features_competencies_partial.csv", "t3f_incremental_final.csv"]:
    shutil.copy(T3 / c, OUT / c)

# ---------- Word ----------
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

def table(header, rows, widths, note=None, left=(0,), font=9, bold_if=None):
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
            if bold_if and bold_if(i, str(v)): r.bold = True
            if i not in left:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(0)
    if note:
        para(note, size=8.5, color=MUTED, italic=True, after=8)

star = lambda i, v: i > 0 and v.endswith("*")

t = doc.add_paragraph()
r = t.add_run("Results tables for the paper draft")
r.bold, r.font.size = True, Pt(17)
t.paragraph_format.space_after = Pt(2)
para("ICT302 Team Croton · task #21 · prepared by Zhanibek Shaikenov and Timur Bairamaliev for Maryam Asif · 11 November 2026 · "
     "all values are final", size=9.5, color=MUTED, after=8)

doc.add_heading("How to read and report these results", 1)
bullets([
    ("Significant. ", "H2 associations between observer-rated personality and competencies (Table 2: "
     f"{(t3a.q_fdr < .05).sum()} of {len(t3a)} pairs after FDR, r up to {f2(t3a.r.max())}). Direct Qwen3-VL scores correlate with "
     "observer-rated Extraversion and Conscientiousness on held-out participants (Table 1, r = .34 and .40), and calibration "
     "brings their error below the mean baseline."),
    ("Significant but small. ", f"Behaviour features and competencies (Table 3: {(t3b.q_fdr < .05).sum()} of {len(t3b)} pairs, "
     f"|ρ| ≤ {f2(t3b.r.abs().max())}); {(t3c.q_fdr < .05).sum()} pairs remain after controlling for observer-rated H, X, A, C (Table 4)."),
    ("Exploratory. ", "Behaviour features added to observer-rated personality do not improve held-out prediction of competencies "
     "after Holm correction (Table 5). The largest gains, Interview performance (ΔR² = .057) and Social versatility (.054), "
     "should be presented as exploratory signals."),
    ("Weak. ", "Behaviour features → Ridge for observer ratings (Table 1): r = .20 [−.02, .40] for Extraversion and .17 [.02, .34] for "
     "Conscientiousness, but its error is almost identical to the mean baseline (MAE .414 vs .416; .367 vs .368) and R² ≤ 0."),
    ("Not supported. ", "Prediction of self-reported Extraversion and Conscientiousness by any approach (Table 1: R² ≤ .02, "
     "all r CIs include or nearly touch 0)."),
    ("Wording. ", "\"Statistically associated with\", never \"reveals personality\". Behaviours such as a lowered head or self-touch "
     "are not indicators of low integrity or performance; they may reflect how candidates are perceived (interpretation is Dr Mosanya's section)."),
    ("Two kinds of analysis. ", "Associations (Tables 2–4) use all participants (n ≈ 644) and are descriptive. Predictions "
     "(Tables 1 and 5) fit a model on Training (+ Validation to choose settings) and score it once on the held-out Testing split (n = 130)."),
])

doc.add_heading("Table 1. H1: predicting Extraversion and Conscientiousness on the Testing split (n = 130)", 1)
table(["Outcome", "Approach", "MAE", "RMSE", "R² [95% CI]", "r [95% CI]"], h1_rows, [3.6, 8.6, 1.9, 1.9, 4.2, 3.6], left=(0, 1), font=8.5,
      note="MAE/RMSE on the 1–5 scale; lower is better. R² < 0 means worse than predicting the mean. The direct scores are the model's "
           "1–5 ratings from 8, 16 or 32 frames: they correlate with observer ratings but sit on the wrong scale, hence the large errors. "
           "Calibration (a follow-up analysis) rescales them: fitted on Training, chosen on Validation, scored once on Testing. Behaviour "
           "features → Ridge uses the 13 Qwen3-VL behaviour features; alpha chosen on Validation. 95% CIs from bootstrap resamples of "
           "Testing participants.")

doc.add_page_break()
doc.add_heading("Table 2. H2: HEXACO labels and competency ratings (Pearson r, all participants)", 1)
table(["HEXACO label"] + list(COMP.values()), matrix(t3a, HEX), [8.4, 3.3, 3.3, 3.3, 3.3, 3.3], font=8.5, bold_if=star,
      note=f"n = {t3a.n.min()}–{t3a.n.max()}. * q < .05 after Benjamini–Hochberg correction over the {len(t3a)} pairs. Observer ratings come "
           "from trained raters, on the personality-targeted questions (H, X, A, C only) or on the generic questions (all six traits). "
           "\"Interview performance\" is the dataset's own label for mean_rating_hirea, defined in the AVI-Personality codebook as "
           "\"overall interview performance / hireability for the management-traineeship role\" (recruiter rating, 1–5).")

doc.add_heading("Table 3. H2: behaviour features and competency ratings (Spearman ρ, all participants)", 1)
table(["Behaviour feature"] + list(COMP.values()), matrix(t3b, FEAT), [5.4, 3.3, 3.3, 3.3, 3.3, 3.3], font=8.5, bold_if=star,
      note=f"n = {t3b.n.min()}–{t3b.n.max()}. * q < .05 after Benjamini–Hochberg correction over the {len(t3b)} pairs. Features are "
           "per-participant shares of frames (or rates of change) from Qwen3-VL labels over all six videos.")

doc.add_page_break()
doc.add_heading("Table 4. H2: as Table 3, controlling for observer-rated H, X, A, C (partial Spearman ρ)", 1)
table(["Behaviour feature"] + list(COMP.values()), matrix(t3c, FEAT), [5.4, 3.3, 3.3, 3.3, 3.3, 3.3], font=8.5, bold_if=star,
      note="Rank-based partial correlation: feature and competency ranks are residualised on the ranks of observer-rated Honesty-Humility, "
           "Extraversion, Agreeableness and Conscientiousness. * q < .05 after Benjamini–Hochberg correction over the 65 pairs.")

doc.add_heading("Table 5. H2: do behaviour features add to observer-rated personality? (Testing, n = 130)", 1)
table(["Competency", "Features r", "HEXACO r", "HEXACO + features r", "R² HEXACO", "R² HEXACO + features", "ΔR² [95% CI]", "p (Holm)"],
      t3f_rows, [4.4, 3.2, 3.2, 3.4, 2.2, 2.6, 4, 2], font=8.5,
      note="Ridge regression; alpha chosen on Validation, refit on Training + Validation, scored once on Testing. HEXACO = observer-rated "
           "H, X, A, C. 95% CIs and the one-sided test of ΔR² from 5,000 paired bootstrap resamples of Testing participants; p Holm-corrected "
           "over the five competencies. The CIs reflect test-set sampling only, not model-fitting variability. R² CIs for each model are in "
           "tab_t3f_incremental_final.tex.")

doc.add_page_break()
doc.add_heading("Table 6. Validation of the Qwen3-VL behaviour labels against two human annotators (144 frames)", 1)
table(val_rows[0], val_rows[1:], [3.1, 3.6, 2.2, 3.6, 2.2, 2, 2.3, 2, 2, 2], font=8.5,
      note="Same as Table 1 of Feature_Validation_Table.docx: the annotation guide's rule for frames without visible hands is applied to both "
           "annotators and Qwen3-VL (unmodified values are in that document's Table 2). The sample is enriched for behaviours and hard cases, "
           "so values are not population accuracy. κ interpretation (Landis & Koch, 1977): .41–.60 moderate, .61–.80 substantial, .81+ almost perfect.")

doc.add_page_break()
doc.add_heading("Figures", 1)
for f, cap in [("fig_t3a_hexaco_competencies.png", "Figure A. Heatmap of Table 2."),
               ("fig_t3b_features_competencies.png", "Figure B. Heatmap of Table 3."),
               ("fig_t3c_features_competencies_partial.png", "Figure C. Heatmap of Table 4.")]:
    doc.add_picture(str(OUT / f), height=Cm(12.5) if "t3a" in f else Cm(10.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(cap, size=9, color=MUTED, italic=True, after=10).alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading("Files in this folder", 1)
bullets([("tab_*.tex  ", "LaTeX versions of Tables 1–5 for Overleaf (need \\usepackage{booktabs, multirow})."),
         ("fig_t3*.png  ", "the three heatmaps (200 dpi)."),
         ("*.csv  ", "the full numbers behind each table, incl. all CIs and p-values.")])

out = OUT / "ICT302_Results_Tables.docx"
doc.save(out)
print("saved", out)
print(f"T3a {(t3a.q_fdr < .05).sum()}/{len(t3a)}, T3b {(t3b.q_fdr < .05).sum()}/{len(t3b)}, T3c {(t3c.q_fdr < .05).sum()}/{len(t3c)}, "
      f"max r {t3a.r.max():.3f}, max |rho| {t3b.r.abs().max():.3f}")
