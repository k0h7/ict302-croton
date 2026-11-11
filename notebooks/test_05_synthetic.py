"""Test of features_lib.py (prompt f4) and the Aggregate cell of 05_behaviour_features.py on made-up per-frame outputs.

Run locally:  python notebooks/test_05_synthetic.py   (needs numpy, pandas)
"""
import json, pathlib, re, sys, tempfile
import numpy as np, pandas as pd

here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here))
import features_lib as L  # runs its own self-checks

src = (here / "05_behaviour_features.py").read_text(encoding="utf-8")
cells = {c.strip().split("\n", 1)[0]: c for c in re.split(r"^# %%", src, flags=re.M)[1:] if not c.startswith(" [markdown]")}
cell = lambda title: next(c for t, c in cells.items() if t.startswith(f"#@title {title}"))

ROOT = pathlib.Path(tempfile.mkdtemp()) / "ICT302"
(ROOT / "data").mkdir(parents=True)
(ROOT / "results").mkdir()

# synthetic labels: 30 participants, 20 Training / 4 Validation / 6 Testing
rng = np.random.default_rng(0)
pids = [f"p{i:02d}" for i in range(30)]
COMP = ["mean_rating_Integr", "mean_rating_Colleg", "mean_rating_Soc_vers", "mean_rating_dev_orient", "mean_rating_hirea"]
labels = pd.DataFrame({"split": ["Training"] * 20 + ["Validation"] * 4 + ["Testing"] * 6}, index=pd.Index(pids, name="id"))
for c in [f"p_{t}_observer" for t in "HXAC"] + [f"{t}_self" for t in "HEXACO"] + [f"g_{t}_observer" for t in "HEXACO"] + COMP:
    labels[c] = rng.uniform(1, 5, len(pids)).round(2)

# synthetic per-frame outputs: P(camera gaze) tied to X; hands never visible; some fenced / cut-off frames
with open(ROOT / "results" / "features_raw.jsonl", "w") as f:
    for p in pids:
        pc = (labels.at[p, "p_X_observer"] - 1) / 4
        for q in range(1, 7):
            outs = []
            for i in range(8):
                d = dict(smiling=str(rng.choice(["yes", "no"])), gaze="camera" if rng.random() < pc else str(rng.choice(["left", "down"])),
                         head=str(rng.choice(["frontal", "tilted"])), hands_visible="no", gesturing=L.NOT_OBS, self_touch=L.NOT_OBS)
                o = json.dumps(d)
                outs.append("```json\n" + o + "\n```" if p == "p00" else o[:40] if (p == "p01" and i == 0) else o)
            f.write(json.dumps(dict(response_id=f"{p}_q{q}", participant_id=p, prompt_id="f4", n_frames=8, status="ok",
                                    output=json.dumps(outs))) + "\n")
    f.write(json.dumps(dict(response_id="p02_q1", participant_id="p02", prompt_id="f3", n_frames=16, status="ok", output="[]")) + "\n")

g = {"ROOT": str(ROOT), "labels": labels, "N_FRAMES": 8, "TRAITS6": list("HEXACO"), "COMPETENCIES": COMP}
exec("import json, os, sys\nimport pandas as pd\n" + cell("Aggregate").replace('sys.path.insert(0, "/content")', f"sys.path.insert(0, {str(here)!r})"), g)

feat = pd.read_csv(ROOT / "data" / "behaviour_features.csv", dtype={"participant_id": str}).set_index("participant_id")
full = pd.read_csv(ROOT / "data" / "participant_features_with_labels.csv", dtype={"participant_id": str}).set_index("participant_id")
assert set(feat.columns) <= set(L.FEATURE_COLS), "features file must hold features only (Task 2 drop-in)"
assert not set(feat.columns) & set(labels.columns), "labels or split leaked into behaviour_features.csv"
assert {"gesture", "self_touch"}.isdisjoint(feat.columns), "never-observable features must be left out"
assert len(feat) == 30 and feat.notna().all().all(), "no missing values allowed (Ridge cannot take NaN)"
assert (full.gesturing_not_observable_rate == 1).all() and (full.n_videos == 6).all()  # the f3 row is ignored
assert (feat.hands_visible == 0).all()
r = np.corrcoef(feat.loc[pids, "gaze_camera"], labels.p_X_observer)[0, 1]
assert r > 0.8, r  # planted signal survives aggregation
print(f"05 SYNTHETIC OK | features {feat.shape} | with labels {full.shape} | gaze_camera↔X r = {r:.2f}")
