"""Test of 07_task3_h2.py on a made-up participant_features_with_labels.csv with planted associations.

Run locally:  uv run --with numpy,pandas,scipy,scikit-learn,matplotlib python notebooks/test_07_synthetic.py
"""
import os, pathlib, re, tempfile
import numpy as np, pandas as pd

here = pathlib.Path(__file__).parent
src = (here / "07_task3_h2.py").read_text(encoding="utf-8")
code = next(c for c in re.split(r"^# %%", src, flags=re.M)[1:] if c.strip().startswith("#@title Task 3"))

work = pathlib.Path(tempfile.mkdtemp())
(work / "data").mkdir()
rng = np.random.default_rng(1)
n = 300
d = pd.DataFrame({"split": ["Training"] * 200 + ["Validation"] * 40 + ["Testing"] * 60}, index=pd.Index([f"p{i:03d}" for i in range(n)], name="participant_id"))
for t in "HEXACO":
    d[f"{t}_self"] = rng.normal(3, .6, n)
    d[f"g_{t}_observer"] = rng.normal(3, .5, n)
for t in "HXAC":
    d[f"p_{t}_observer"] = rng.normal(3, .5, n)
d["self_touch"] = rng.beta(.5, 5, n)
d["smile"] = rng.beta(.5, 5, n)
for f in ["gaze_camera", "gaze_down", "gaze_side", "gaze_up", "head_frontal", "head_down", "head_tilted", "hands_visible", "gesture",
          "gaze_change", "head_change"]:
    d[f] = rng.beta(1, 4, n)
# planted: C observer → Integrity; self_touch → Development orientation (independent of HEXACO); others noise
d["mean_rating_Integr"] = 3 + 0.8 * (d.p_C_observer - 3) + rng.normal(0, .3, n)
d["mean_rating_dev_orient"] = 3 - 3 * d.self_touch + rng.normal(0, .3, n)
for c in ["mean_rating_Colleg", "mean_rating_Soc_vers", "mean_rating_hirea"]:
    d[c] = rng.normal(3, .5, n)
d.loc["p000", "mean_rating_hirea"] = np.nan  # missing competency
d.to_csv(work / "data" / "participant_features_with_labels.csv")

cwd = os.getcwd()
os.chdir(work)
try:
    exec(code, {})
finally:
    os.chdir(cwd)

out = work / "eval" / "task3"
t3a = pd.read_csv(out / "t3a_hexaco_competencies.csv")
t3b = pd.read_csv(out / "t3b_features_competencies.csv")
t3c = pd.read_csv(out / "t3c_features_competencies_partial.csv")
t3d = pd.read_csv(out / "t3d_prediction.csv")
get = lambda t, v, c: t[(t.variable == v) & (t.competency == c)].iloc[0]
assert len(t3a) == 16 * 5 and len(t3b) == len(t3c) == 13 * 5
assert get(t3a, "p_C_observer", "mean_rating_Integr").q_fdr < .001 and get(t3a, "p_C_observer", "mean_rating_Integr").r > .6
assert get(t3b, "self_touch", "mean_rating_dev_orient").r < -.4 and get(t3c, "self_touch", "mean_rating_dev_orient").r < -.4
assert (t3b.q_fdr < .05).sum() <= 4, "too many false positives in noise"
assert get(t3a, "X_self", "mean_rating_hirea").n == n - 1
r = get(t3a, "p_C_observer", "mean_rating_Integr")
assert r.ci_lo < r.r < r.ci_hi
pick = lambda comp, pred: t3d[(t3d.competency == comp) & (t3d.predictors == pred)].iloc[0]
assert pick("Development orientation", "Behaviour features").r > .4
assert pick("Integrity", "Observer HEXACO (H, X, A, C)").r > .5 and pick("Integrity", "Behaviour features").R2 < .1
assert all((out / f).exists() for f in ["fig_t3a.png", "fig_t3b.png", "fig_t3c.png", "t3a_hexaco_competencies.tex", "t3d_prediction.tex"])
print("07 SYNTHETIC OK |", len(os.listdir(out)), "files")
