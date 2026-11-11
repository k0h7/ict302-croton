# %% [markdown]
# # 09_h1_calibration: calibrated direct Qwen3-VL scores and the final H1 table (Noor, 1 Nov, point 1)
# ICT302 Team Croton. CPU only, under a minute. Needs `eval/participant_level.csv` (03_evaluate: direct V8/V16/V32 scores and labels)
# and `data/behaviour_features.csv` (06_behaviour_analysis).
#
# **Follow-up analysis.** The Testing results of the direct scores and of the behaviour model were already examined, so this
# calibration is reported as a follow-up, not as an untouched confirmatory test. The procedure was fixed before running it:
# - Candidates, each **fitted on Training only**: linear regression of the label on V8, on V16 or on V32, and Ridge on all three
#   (standardised; alpha 0.1–10,000).
# - The candidate with the lowest **Validation** RMSE is selected separately for each outcome; it is scored **once** on Testing.
# - A linear map with a positive slope cannot change Pearson r, so calibration can only fix the scale (MAE, RMSE, R²); r changes
#   only when the three frame counts are combined.
#
# Outcomes: observer-rated X and C (targeted questions, trained psychologists) and self-reported X and C, kept separate.
# Rows: mean baseline, original direct scores, calibrated direct score, behaviour features → Ridge (as in Task 2).
# MAE / RMSE / Pearson r / R² on Testing (n = 130); 95% CIs for r and R² from 2,000 bootstrap resamples of Testing participants.

# %%
#@title Final H1 table: mean / direct / calibrated direct / behaviour Ridge × X, C × observer, self → eval/h1_final.*
import os
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = "/content/drive/MyDrive/ICT302" if os.path.exists("/content/drive/MyDrive/ICT302") else "."
pl = pd.read_csv(f"{ROOT}/eval/participant_level.csv", dtype={"participant_id": str}).set_index("participant_id")
feat = pd.read_csv(f"{ROOT}/data/behaviour_features.csv", dtype={"participant_id": str}).set_index("participant_id")
OUTCOMES = {"p_X_observer": ("X", "Observer-rated"), "p_C_observer": ("C", "Observer-rated"),
            "X_self": ("X", "Self-reported"), "C_self": ("C", "Self-reported")}
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
B = 2000

def scores(g, y, boot=True):
    g, y = np.asarray(g, float), np.asarray(y, float)
    r2 = lambda g, y: 1 - ((g - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    out = dict(MAE=np.mean(np.abs(g - y)), RMSE=np.sqrt(np.mean((g - y) ** 2)), R2=r2(g, y), r=np.nan)
    if not boot:
        return out
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), (B, len(y)))
    out["R2_lo"], out["R2_hi"] = np.percentile([r2(g[i], y[i]) for i in idx], [2.5, 97.5])
    if g.std() > 1e-9:
        out["r"] = stats.pearsonr(g, y)[0]
        out["r_lo"], out["r_hi"] = np.percentile([stats.pearsonr(g[i], y[i])[0] for i in idx], [2.5, 97.5])
    return out

CANDIDATES = {f"linear on V{k}": ([f"V{k}:{{t}}"], lambda a=None: LinearRegression()) for k in (8, 16, 32)}
CANDIDATES.update({f"Ridge on V8+V16+V32 (alpha {a:g})": (["V8:{t}", "V16:{t}", "V32:{t}"],
                   lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a))) for a in ALPHAS})
rows, cand_rows = [], []
for y_col, (t, source) in OUTCOMES.items():
    vcols = [f"V{k}:{t}" for k in (8, 16, 32)]
    d = pl[["split", y_col] + vcols].join(feat).dropna()
    tr, va, te = (d[d.split == s] for s in ["Training", "Validation", "Testing"])
    base = dict(outcome=f"{source} {t}", target=y_col, n_test=len(te))
    rows.append(dict(base, approach="Mean baseline (Training + Validation mean)",
                     **scores(np.full(len(te), pd.concat([tr, va])[y_col].mean()), te[y_col])))
    for k in (8, 16, 32):
        rows.append(dict(base, approach=f"Direct Qwen3-VL score, {k} frames", **scores(te[f"V{k}:{t}"], te[y_col])))
    # calibration: fit on Training, select on Validation, score the selected one once on Testing
    fitted = {}
    for name, (cols, make) in CANDIDATES.items():
        cols = [c.format(t=t) for c in cols]
        m = make().fit(tr[cols], tr[y_col])
        fitted[name] = (m, cols)
        cand_rows.append(dict(base, candidate=name, val_RMSE=scores(m.predict(va[cols]), va[y_col], boot=False)["RMSE"]))
    best = min(fitted, key=lambda n: next(c["val_RMSE"] for c in cand_rows if c["target"] == y_col and c["candidate"] == n))
    m, cols = fitted[best]
    rows.append(dict(base, approach=f"Calibrated direct score ({best})", **scores(m.predict(te[cols]), te[y_col])))
    # behaviour features → Ridge, exactly as in Task 2 (alpha on Validation, refit on Training + Validation)
    fc = list(feat.columns)
    mk = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))
    a = min(ALPHAS, key=lambda a: scores(mk(a).fit(tr[fc], tr[y_col]).predict(va[fc]), va[y_col], boot=False)["RMSE"])
    rows.append(dict(base, approach=f"Behaviour features → Ridge (alpha {a:g})",
                     **scores(mk(a).fit(pd.concat([tr, va])[fc], pd.concat([tr, va])[y_col]).predict(te[fc]), te[y_col])))

h1 = pd.DataFrame(rows)
cand = pd.DataFrame(cand_rows)
os.makedirs(f"{ROOT}/eval", exist_ok=True)
h1.round(4).to_csv(f"{ROOT}/eval/h1_final.csv", index=False)
cand.round(4).to_csv(f"{ROOT}/eval/h1_calibration_candidates.csv", index=False)
fmt = lambda v, lo, hi: "—" if v != v else f"{v:.2f} [{lo:.2f}, {hi:.2f}]".replace("0.", ".")
paper = h1.assign(**{"r [95% CI]": [fmt(*x) for x in zip(h1.r, h1.get("r_lo", np.nan), h1.get("r_hi", np.nan))],
                     "R² [95% CI]": [fmt(*x) for x in zip(h1.R2, h1.R2_lo, h1.R2_hi)],
                     "MAE": h1.MAE.map("{:.3f}".format), "RMSE": h1.RMSE.map("{:.3f}".format)}) \
          .set_index(["outcome", "approach"])[["MAE", "RMSE", "r [95% CI]", "R² [95% CI]"]]
paper.to_latex(f"{ROOT}/eval/h1_final.tex", escape=True, label="tab:h1_final", multirow=True,
               caption="H1: prediction of Extraversion (X) and Conscientiousness (C) on the Testing split (n = 130), observer-rated "
                       "and self-reported outcomes shown separately. Calibration is a follow-up analysis: fitted on Training, selected "
                       "on Validation, scored once on Testing. 95\\% CIs from 2,000 bootstrap resamples.")
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
print("Validation RMSE of the calibration candidates (selection only):")
print(cand.pivot(index="candidate", columns="target", values="val_RMSE").round(3).to_string())
print("\nFinal H1 table (Testing):")
print(paper.to_string())
