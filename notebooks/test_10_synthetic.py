"""Test of 10_feature_validation.py: sampling + workbooks + agreement, on made-up frames and per-frame outputs.

Run locally:  uv run --with numpy,pandas,scikit-learn,openpyxl,pillow python notebooks/test_10_synthetic.py
"""
import io, json, pathlib, re, sys, tempfile, zipfile
import numpy as np, pandas as pd
from openpyxl import load_workbook
from PIL import Image

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here))
import features_lib as L

src = (here / "10_feature_validation.py").read_text(encoding="utf-8")
cells = [c for c in re.split(r"^# %%", src, flags=re.M)[1:] if not c.startswith(" [markdown]")]
cell = lambda t: next(c for c in cells if c.strip().startswith(f"#@title {t}"))

ROOT = pathlib.Path(tempfile.mkdtemp()) / "ICT302"
(ROOT / "data" / "frames").mkdir(parents=True)
(ROOT / "results").mkdir()
rng = np.random.default_rng(0)
used = [f"{i:02d}.jpg" for i in range(32)][2::4]
with open(ROOT / "results" / "features_raw.jsonl", "w") as f:
    for p in range(200):
        pid = f"p{p:03d}"
        for q in range(1, 7):
            rid = f"{pid}_q{q}"
            with zipfile.ZipFile(ROOT / "data" / "frames" / f"{rid}.zip", "w") as z:
                for i in range(32):
                    b = io.BytesIO(); Image.new("RGB", (64, 48), (p % 255, q * 40, i * 8)).save(b, "JPEG"); z.writestr(f"{i:02d}.jpg", b.getvalue())
            outs = [json.dumps(dict(smiling=str(rng.choice(["yes", "no", "no", "no", L.NOT_OBS])),
                                    gaze=str(rng.choice(["camera"] * 8 + ["left", "down"])), head=str(rng.choice(["frontal"] * 9 + ["tilted"])),
                                    hands_visible=str(rng.choice(["yes", "no", "no", L.NOT_OBS])), gesturing=str(rng.choice(["yes", "no", "no", L.NOT_OBS])),
                                    self_touch=str(rng.choice(["yes", "no", "no", "no", L.NOT_OBS])))) for _ in range(8)]
            split = "Training" if p < 140 else "Validation" if p < 160 else "Testing"
            f.write(json.dumps(dict(response_id=rid, participant_id=pid, split=split, question=q, prompt_id="f4", n_frames=8,
                                    status="ok", output=json.dumps(outs))) + "\n")

fix = lambda c: c.replace('sys.path.insert(0, "/content")', f"sys.path.insert(0, {str(here)!r})")
g = {}
exec(cell("Settings").replace('"/content/drive/MyDrive/ICT302"', repr(str(ROOT))), g)
exec(fix(cell("Sample 144")), g)
MC = pathlib.Path(g["MC"])
key = pd.read_csv(MC / "key.csv")
assert len(key) == 144 and key.participant_id.nunique() == 144, "144 frames from 144 different participants"
assert key.question.value_counts().max() - key.question.value_counts().min() <= 1, "questions balanced"
assert key.groupby("stratum").size().to_dict() == g["STRATA"]
assert all((MC / "frames" / f"{fid}.jpg").exists() for fid in key.frame_id)
for rater in "AB":
    wb = load_workbook(MC / f"annotation_rater_{rater}.xlsx")
    ws = wb["Annotate"]
    header = [c.value for c in ws[1]]
    assert header == ["frame_id", "frame"] + list(L.FRAME_ITEMS) + ["comment"]
    assert not any(str(h).startswith("qwen") for h in header), "Qwen outputs must not be in the rater workbook"
    assert len(ws._images) == 144 and len(ws.data_validations.dataValidation) == 6
    # fill: rater copies Qwen with some noise; rater B disagrees more on self_touch
    for i, r in enumerate(key.itertuples(), 2):
        assert ws.cell(i, 1).value == r.frame_id
        for j, item in enumerate(L.FRAME_ITEMS, 3):
            v = getattr(r, f"qwen_{item}")
            flip = 0.1 if rater == "A" else (0.35 if item == "self_touch" else 0.1)
            if rng.random() < flip:
                v = str(rng.choice(L.FRAME_ITEMS[item][0] + [L.NOT_OBS]))
            ws.cell(i, j, v.upper() if j == 3 and i == 2 else v)  # one upper-case answer tests normalisation
    ws.cell(3, 4, None)  # one missing answer
    wb.save(MC / f"annotation_rater_{rater}.xlsx")

exec(cell("Agreement analysis"), g)
full = pd.read_csv(ROOT / "eval" / "feature_validation.csv")
assert list(full.version.unique()) == ["raw", "rules: humans", "rules: humans + Qwen"]
ruled = full[full.version == "rules: humans"].set_index("label")
assert ruled.loc["gesturing", "not_observable A"] >= (key.qwen_hands_visible == "no").mean() - 0.15  # no-hand frames become not_observable
val = full[full.version == "raw"].set_index("label")
assert list(val.index) == list(L.FRAME_ITEMS)
assert (val["Qwen–A κ"] > 0.5).all(), val["Qwen–A κ"]
assert val.loc["self_touch", "A–B κ"] < val.loc["smiling", "A–B κ"], "noisier rater B shows up as lower agreement"
assert val["A–B n"].min() >= 143
print("10 SYNTHETIC OK |", len(key), "frames |", val[["A–B κ", "Qwen–consensus κ"]].round(2).to_dict())
