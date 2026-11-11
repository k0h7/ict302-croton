# %% [markdown]
# # 10_feature_validation: human validation of the Qwen3-VL frame labels (Noor, 1 Nov, point 2)
# ICT302 Team Croton. CPU only. Needs Drive with `results/features_raw.jsonl` and `data/frames/` (from `05_behaviour_features`).
#
# 1. **Sample** 144 frames from 144 different participants, balanced over the six questions. One quarter is random; the rest
#    over-samples frames where Qwen3-VL saw a behaviour (self-touch, gesture, hands, smile, gaze or head away) or marked a
#    label `not_observable`, so present, absent and hard cases are all covered. Two annotation workbooks (rater A, rater B) show
#    each frame with dropdowns for the same six labels and definitions as the prompt. **Qwen outputs are not in the workbooks**;
#    they are only in `key.csv`, which the raters must not open.
# 2. **Agreement** (after both workbooks are returned): human–human and Qwen–human Cohen's κ and % agreement per label,
#    per-label F1 (binary labels: "yes" as the positive class; gaze and head: macro-F1), and the share of `not_observable`.
#    95% CIs from 2,000 bootstrap resamples of frames.
#
# **Data rules:** frames show participants' faces. The `eval/manual_check/` folder is shared only with the two annotators (private
# Drive, no public links, no downloads to other services); it is deleted after the agreement analysis. Only aggregates are printed.

# %%
#@title Settings
ROOT = "/content/drive/MyDrive/ICT302"
MC = f"{ROOT}/eval/manual_check"
N_FRAMES, N_EXTRACTED, SEED = 8, 32, 0
# frames per stratum (sum = 144); a frame is drawn for the first stratum it is picked for
STRATA = {"random": 36, "self_touch_yes": 18, "gesturing_yes": 18, "hands_visible_yes": 12, "smiling_yes": 12,
          "gaze_away": 12, "head_away": 12, "hands_items_not_observable": 12, "smiling_not_observable": 12}

# %%
#@title Sample 144 frames and write the two annotation workbooks (+ key.csv, not for the raters)
import io, json, os, random, sys, zipfile
import pandas as pd
from PIL import Image as PILImage
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
sys.path.insert(0, "/content")
import features_lib as L  # same schema and parser as the extraction (cell in 05_behaviour_features)

os.makedirs(f"{MC}/frames", exist_ok=True)
raw = pd.read_json(f"{ROOT}/results/features_raw.jsonl", lines=True, dtype={"participant_id": str})
raw = raw[(raw.prompt_id == L.PROMPT_ID) & (raw.n_frames == N_FRAMES) & (raw.status == "ok")].drop_duplicates("response_id", keep="last")
used = [f"{i:02d}.jpg" for i in range(N_EXTRACTED)][(N_EXTRACTED // N_FRAMES) // 2::N_EXTRACTED // N_FRAMES]  # same frames as Qwen saw
rows = []
for r in raw.itertuples():
    for k, out in enumerate(json.loads(r.output)):
        rows.append(dict(response_id=r.response_id, participant_id=r.participant_id, split=r.split, question=int(r.question),
                         frame_file=used[k], **{f"qwen_{i}": v for i, v in L.parse_frame(out)[0].items()}))
fr = pd.DataFrame(rows)
NO = L.NOT_OBS
cond = {"random": pd.Series(True, index=fr.index),
        "self_touch_yes": fr.qwen_self_touch == "yes", "gesturing_yes": fr.qwen_gesturing == "yes",
        "hands_visible_yes": fr.qwen_hands_visible == "yes", "smiling_yes": fr.qwen_smiling == "yes",
        "gaze_away": ~fr.qwen_gaze.isin(["camera", NO]) & fr.qwen_gaze.notna(),
        "head_away": ~fr.qwen_head.isin(["frontal", NO]) & fr.qwen_head.notna(),
        "hands_items_not_observable": (fr[["qwen_hands_visible", "qwen_gesturing", "qwen_self_touch"]] == NO).any(axis=1),
        "smiling_not_observable": fr.qwen_smiling == NO}
rng = random.Random(SEED)
taken, seen_p, q_count = [], set(), {q: 0 for q in range(1, 7)}
for stratum, n in STRATA.items():
    pool = fr[cond[stratum]].sample(frac=1, random_state=SEED + len(taken))
    got = 0
    while got < n:
        pool = pool[~pool.participant_id.isin(seen_p)]
        if pool.empty:
            break
        q = min((q for q in q_count if (pool.question == q).any()), key=q_count.get)  # keep questions balanced
        pick = pool[pool.question == q].iloc[0]
        taken.append({**pick.to_dict(), "stratum": stratum})
        seen_p.add(pick.participant_id); q_count[q] += 1; got += 1
    print(f"{stratum}: {got}/{n} (candidate frames {int(cond[stratum].sum())})")
key = pd.DataFrame(taken).sample(frac=1, random_state=SEED).reset_index(drop=True)
key.insert(0, "frame_id", [f"F{i + 1:03d}" for i in range(len(key))])
for r in key.itertuples():
    with zipfile.ZipFile(f"{ROOT}/data/frames/{r.response_id}.zip") as z:
        open(f"{MC}/frames/{r.frame_id}.jpg", "wb").write(z.read(r.frame_file))
key.to_csv(f"{MC}/key.csv", index=False)
print(f"\n{len(key)} frames | {key.participant_id.nunique()} participants | per question {key.question.value_counts().sort_index().to_dict()} "
      f"| splits {key.split.value_counts().to_dict()}")
print("Qwen label distribution in the sample (aggregate):")
for i in L.FRAME_ITEMS:
    print(f"  {i}: {key[f'qwen_{i}'].fillna('invalid').value_counts().to_dict()}")

ITEMS = list(L.FRAME_ITEMS)
def workbook(rater):
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lines = [f"ICT302 behaviour annotation · Rater {rater}", "",
             "Work alone. Do not discuss frames with the other rater until both workbooks are finished and returned.",
             "For each frame, look only at the picture and choose one value per column from the dropdown.",
             "Describe only what is visible in this frame. Do not guess emotions, personality or intentions.",
             f"Choose \"{NO}\" when the item cannot be judged in this frame (e.g. hands are outside the picture for gesturing or self-touch).",
             "Left and right are as seen in the image (not the candidate's own left and right).", "",
             "Definitions (identical to the instructions given to the AI model):"]
    lines += [f"{k}: {q}. Allowed: {', '.join(lv + [NO])}" for k, (lv, q) in L.FRAME_ITEMS.items()]
    lines += ["", "Use the Comment column for anything unclear. Save the file and send it back as is (do not rename columns)."]
    for i, t in enumerate(lines, 1):
        ins.cell(i, 1, t).alignment = Alignment(wrap_text=True)
    ins["A1"].font = Font(bold=True, size=13)
    ins.column_dimensions["A"].width = 120
    ws = wb.create_sheet("Annotate")
    head = ["frame_id", "frame"] + ITEMS + ["comment"]
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j, h)
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="E6ECF8")
    ws.freeze_panes = "C2"
    for j, w in zip(range(1, len(head) + 1), [9, 42] + [16] * len(ITEMS) + [30]):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    for k, (lv, _) in enumerate(L.FRAME_ITEMS.values()):
        dv = DataValidation(type="list", formula1='"' + ",".join(lv + [NO]) + '"', allow_blank=True, showErrorMessage=True)
        ws.add_data_validation(dv)
        col = ws.cell(1, 3 + k).column_letter
        dv.add(f"{col}2:{col}{len(key) + 1}")
    for i, fid in enumerate(key.frame_id, 2):
        ws.cell(i, 1, fid).alignment = Alignment(vertical="center")
        im = PILImage.open(f"{MC}/frames/{fid}.jpg")
        im.thumbnail((300, 225))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85); buf.seek(0)
        xl = XLImage(buf); xl.anchor = f"B{i}"
        ws.add_image(xl)
        ws.row_dimensions[i].height = 175
    path = f"{MC}/annotation_rater_{rater}.xlsx"
    wb.save(path)
    return path
for rater in "AB":
    p = workbook(rater)
    print("saved", p.replace(ROOT + "/", ""), f"{os.path.getsize(p) / 1e6:.1f} MB")
print("Share eval/manual_check/annotation_rater_A.xlsx with one rater and _B with the other (not key.csv, not the frames folder).")

# %%
#@title Agreement analysis (run when both workbooks are back in eval/manual_check/ as annotation_rater_A.xlsx and _B.xlsx)
import sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
sys.path.insert(0, "/content")
import features_lib as L  # standalone: needs only Settings above and the features_lib.py cell, not the sampling cell
ITEMS, NO = list(L.FRAME_ITEMS), L.NOT_OBS

def load(rater):
    s = pd.read_excel(f"{MC}/annotation_rater_{rater}.xlsx", sheet_name="Annotate", dtype=str).set_index("frame_id")
    return s[ITEMS].apply(lambda c: c.map(lambda v: L.norm(v) if isinstance(v, str) and v.strip() else np.nan))
A, B = load("A"), load("B")
key = pd.read_csv(f"{MC}/key.csv").set_index("frame_id")
Q = key[[f"qwen_{i}" for i in ITEMS]].set_axis(ITEMS, axis=1).reindex(A.index)
print(f"frames: {len(A)} | missing answers rater A {int(A.isna().sum().sum())}, rater B {int(B.isna().sum().sum())}")
brng = np.random.default_rng(0)

def stat(x, y, f):
    """f(x, y) with a 95% bootstrap CI over frames; frames with a missing answer on either side are dropped."""
    m = x.notna() & y.notna()
    x, y = x[m].values, y[m].values
    val = f(x, y)
    boots = []
    for _ in range(2000):
        i = brng.integers(0, len(x), len(x))
        try:
            boots.append(f(x[i], y[i]))
        except ValueError:
            pass
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return val, lo, hi, int(m.sum())

kappa = lambda x, y: cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else np.nan
agree = lambda x, y: float(np.mean(x == y))
def f1(item):
    pos = L.FRAME_ITEMS[item][0]
    if pos == ["yes", "no"]:  # binary: F1 for "yes", on frames both sides judged observable
        return lambda x, y: f1_score(*[(v == "yes").astype(int) for v in (x[(x != NO) & (y != NO)], y[(x != NO) & (y != NO)])],
                                     zero_division=0)
    return lambda x, y: f1_score(x[(x != NO) & (y != NO)], y[(x != NO) & (y != NO)], average="macro", zero_division=0)

def hand_rules(s):
    """The guide's two rules for frames with no visible hand: gesturing cannot be judged; self-touch is "no" (face area is visible)."""
    s = s.copy()
    h = s.hands_visible == "no"
    s.loc[h, "gesturing"] = NO
    s.loc[h & (s.self_touch == NO), "self_touch"] = "no"
    return s

def table(version, A, B, Q):
    consensus = A.where(A == B)  # frames where the two humans agree
    rows = []
    for item in ITEMS:
        row = dict(version=version, label=item)
        for name, (x, y) in {"A–B": (A[item], B[item]), "Qwen–A": (Q[item], A[item]), "Qwen–B": (Q[item], B[item]),
                             "Qwen–consensus": (Q[item], consensus[item])}.items():
            k, klo, khi, n = stat(x, y, kappa)
            a = stat(x, y, agree)[0]
            row.update({f"{name} κ": k, f"{name} κ CI": f"[{klo:.2f}, {khi:.2f}]", f"{name} % agree": a, f"{name} n": n})
            if name != "A–B":
                row[f"{name} F1"] = stat(x, y, f1(item))[0]
        for who, s in {"A": A, "B": B, "Qwen": Q}.items():
            row[f"not_observable {who}"] = float((s[item] == NO).mean())
        rows.append(row)
    return pd.DataFrame(rows)

# raw answers; the guide's hand rules applied to the humans only; applied to the humans and Qwen (like for like)
val = pd.concat([table("raw", A, B, Q), table("rules: humans", hand_rules(A), hand_rules(B), Q),
                 table("rules: humans + Qwen", hand_rules(A), hand_rules(B), hand_rules(Q))])
val.round(3).to_csv(f"{ROOT}/eval/feature_validation.csv", index=False)
pd.set_option("display.width", 250)
show = ["label", "A–B κ", "A–B κ CI", "A–B % agree", "Qwen–consensus κ", "Qwen–consensus κ CI", "Qwen–consensus % agree",
        "Qwen–consensus F1", "Qwen–consensus n", "not_observable A", "not_observable B", "not_observable Qwen"]
for version, v in val.groupby("version", sort=False):
    print(f"\n--- {version} ---")
    print(v[show].round(2).to_string(index=False))
print("\nQwen–A and Qwen–B separately are in eval/feature_validation.csv. κ is unstable when one category dominates "
      "(e.g. head = frontal); read it together with % agreement.")
