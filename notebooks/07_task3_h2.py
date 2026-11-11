# %% [markdown]
# # 07_task3_h2: competencies ↔ HEXACO labels and ↔ behaviour features (Task 3, H2)
# ICT302 Team Croton. CPU only, under a minute. Input: `data/participant_features_with_labels.csv` from `06_behaviour_analysis`
# (646 participants: split, 13 behaviour features, HEXACO labels, 5 competency ratings). Runs in Colab (Drive) or locally.
#
# - **T3a** HEXACO labels ↔ competencies: Pearson r, 95% CI (Fisher z), Benjamini–Hochberg FDR over the table (as H2a in 03).
# - **T3b** behaviour features ↔ competencies: Spearman ρ (features are skewed shares), 95% CI, FDR over the table.
# - **T3c** T3b controlling for observer-rated H, X, A, C (partial Spearman): do behaviours relate to competencies beyond
#   perceived personality?
# - **T3d** prediction on the Testing split (n = 130), same procedure as Task 2: mean baseline vs features → Ridge vs
#   observer HEXACO → Ridge vs both. Alpha chosen on Validation (RMSE), refit on Training + Validation; r with bootstrap 95% CI.
#
# "Interview performance" = `mean_rating_hirea` (to confirm with Dr Mosanya). Outputs go to `eval/task3/` (CSV, LaTeX, PNG).
# **Data rules:** only aggregates are printed or saved.

# %%
#@title Task 3: tables T3a–T3d, LaTeX tables and heatmaps → eval/task3/
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = next(p for p in ["/content/drive/MyDrive/ICT302/data/participant_features_with_labels.csv",
                        "data/participant_features_with_labels.csv"] if os.path.exists(p))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(PATH))), "eval", "task3")
os.makedirs(OUT, exist_ok=True)
COMP = {"mean_rating_Integr": "Integrity", "mean_rating_Colleg": "Collegiality", "mean_rating_Soc_vers": "Social versatility",
        "mean_rating_dev_orient": "Development orientation", "mean_rating_hirea": "Interview performance"}
FEAT = {"smile": "Smile", "gaze_camera": "Gaze at camera", "gaze_down": "Gaze down", "gaze_side": "Gaze side", "gaze_up": "Gaze up",
        "head_frontal": "Head frontal", "head_down": "Head down", "head_tilted": "Head tilted", "hands_visible": "Hands visible",
        "gesture": "Gesture", "self_touch": "Self-touch", "gaze_change": "Gaze change", "head_change": "Head change"}
TRAITS = dict(H="Honesty-Humility", E="Emotionality", X="Extraversion", A="Agreeableness", C="Conscientiousness", O="Openness")
HEX = {f"p_{t}_observer": f"{t} observer (p)" for t in "HXAC"} | {f"g_{t}_observer": f"{t} observer (g)" for t in TRAITS} \
      | {f"{t}_self": f"{t} self" for t in TRAITS}
OBS4 = [f"p_{t}_observer" for t in "HXAC"]

d = pd.read_csv(PATH, dtype={"participant_id": str}).set_index("participant_id")
FEAT = {k: v for k, v in FEAT.items() if k in d}  # never-observable features may be missing
HEX = {k: v for k, v in HEX.items() if k in d}
print(f"{len(d)} participants {d.split.value_counts().to_dict()} | {len(FEAT)} features | {len(HEX)} HEXACO labels | {len(COMP)} competencies")

def corr(x, y, method, covars=None):
    """r, 95% CI, p for Pearson or Spearman; with covars a partial correlation (residuals after OLS on the covariates)."""
    m = pd.concat([x, y] + ([covars] if covars is not None else []), axis=1).dropna()
    a, b, k = m.iloc[:, 0], m.iloc[:, 1], 0
    if method == "spearman":
        m = m.rank()
        a, b = m.iloc[:, 0], m.iloc[:, 1]
    if covars is not None:
        Z = np.column_stack([np.ones(len(m)), m.iloc[:, 2:].values])
        a, b = (v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0] for v in (a.values, b.values))
        k = Z.shape[1] - 1
    n = len(m)
    r = float(np.corrcoef(a, b)[0, 1])
    t = r * np.sqrt((n - 2 - k) / (1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), n - 2 - k)
    se = np.sqrt((1.06 if method == "spearman" else 1) / (n - 3 - k))  # Fieller et al. (1957) for Spearman
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1.96, 1.96]) * se)
    return dict(n=n, r=r, ci_lo=lo, ci_hi=hi, p=p)

def table(rows, method, covars=None):
    t = pd.DataFrame([dict(variable=v, competency=c, **corr(d[v], d[c], method, None if covars is None else d[covars]))
                      for v in rows for c in COMP])
    t["q_fdr"] = stats.false_discovery_control(t.p)
    return t

def matrix(t, names):
    """Paper format: r with * for q < .05, rows = variables, columns = competencies."""
    s = t.assign(cell=[f"{r:.2f}".replace("0.", ".") + ("*" if q < .05 else "") for r, q in zip(t.r, t.q_fdr)])
    return s.pivot(index="variable", columns="competency", values="cell").reindex(index=list(names), columns=list(COMP)) \
            .rename(index=names, columns=COMP)

def heatmap(t, names, title, vmax, fname):
    r = t.pivot(index="variable", columns="competency", values="r").reindex(index=list(names), columns=list(COMP))
    q = t.pivot(index="variable", columns="competency", values="q_fdr").reindex(index=list(names), columns=list(COMP))
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(names) + 1.6))
    im = ax.imshow(r.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            ax.text(j, i, f"{r.iat[i, j]:.2f}".replace("0.", ".") + ("*" if q.iat[i, j] < .05 else ""), ha="center", va="center",
                    fontsize=8, color="white" if abs(r.iat[i, j]) > 0.6 * vmax else "black")
    ax.set_xticks(range(len(COMP)), [COMP[c].replace(" ", "\n", 1) for c in r.columns], fontsize=8)
    ax.set_yticks(range(len(names)), [names[v] for v in r.index], fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}.png", dpi=200)
    plt.close(fig)

def save(t, m, name, caption):
    t.round(4).to_csv(f"{OUT}/{name}.csv", index=False)
    m.to_latex(f"{OUT}/{name}.tex", caption=caption, label=f"tab:{name}", escape=True)

# T3a: HEXACO labels ↔ competencies
t3a = table(HEX, "pearson")
save(t3a, matrix(t3a, HEX), "t3a_hexaco_competencies",
     f"Pearson correlations between HEXACO labels and competency ratings (n = {t3a.n.min()}--{t3a.n.max()}). "
     "* q < .05 after Benjamini--Hochberg correction over the table.")
heatmap(t3a, HEX, f"T3a: HEXACO labels vs competencies (Pearson r, n ≈ {int(t3a.n.median())}; * FDR q < .05)", 0.45, "fig_t3a")
print(f"\nT3a HEXACO ↔ competencies: {(t3a.q_fdr < .05).sum()}/{len(t3a)} pairs q < .05 | r range {t3a.r.min():.2f} to {t3a.r.max():.2f}")
print(matrix(t3a, HEX).to_string())

# T3b: behaviour features ↔ competencies
t3b = table(FEAT, "spearman")
save(t3b, matrix(t3b, FEAT), "t3b_features_competencies",
     f"Spearman correlations between behaviour features and competency ratings (n = {t3b.n.min()}--{t3b.n.max()}). "
     "* q < .05 after Benjamini--Hochberg correction over the table.")
heatmap(t3b, FEAT, f"T3b: behaviour features vs competencies (Spearman ρ, n ≈ {int(t3b.n.median())}; * FDR q < .05)", 0.2, "fig_t3b")
print(f"\nT3b features ↔ competencies: {(t3b.q_fdr < .05).sum()}/{len(t3b)} pairs q < .05 | ρ range {t3b.r.min():.2f} to {t3b.r.max():.2f}")
print(matrix(t3b, FEAT).to_string())

# T3c: T3b controlling for observer-rated H, X, A, C
t3c = table(FEAT, "spearman", covars=OBS4)
save(t3c, matrix(t3c, FEAT), "t3c_features_competencies_partial",
     "Partial Spearman correlations between behaviour features and competency ratings, controlling for observer-rated "
     "Honesty-Humility, Extraversion, Agreeableness and Conscientiousness. * q < .05 after Benjamini--Hochberg correction.")
heatmap(t3c, FEAT, "T3c: as T3b, controlling for observer H, X, A, C (partial ρ; * FDR q < .05)", 0.2, "fig_t3c")
print(f"\nT3c partial (controlling for observer H/X/A/C): {(t3c.q_fdr < .05).sum()}/{len(t3c)} pairs q < .05 | "
      f"mean |ρ| {t3b.r.abs().mean():.3f} → {t3c.r.abs().mean():.3f}")
print(matrix(t3c, FEAT).to_string())

# T3d: prediction of competencies on the Testing split
rng = np.random.default_rng(0)
def metrics(g, y):
    g, y = np.asarray(g, float), np.asarray(y, float)
    out = dict(n=len(g), MAE=np.mean(np.abs(g - y)), RMSE=np.sqrt(np.mean((g - y) ** 2)), R2=1 - np.mean((g - y) ** 2) / np.var(y),
               r=np.nan, r_lo=np.nan, r_hi=np.nan)
    if g.std() > 1e-9:  # no r for a constant guess (mean baseline)
        boot = [stats.pearsonr(g[i], y[i])[0] for i in (rng.integers(0, len(g), len(g)) for _ in range(2000))]
        out.update(r=stats.pearsonr(g, y)[0], r_lo=np.nanpercentile(boot, 2.5), r_hi=np.nanpercentile(boot, 97.5))
    return out

model = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))
SETS = {"Behaviour features": list(FEAT), "Observer HEXACO (H, X, A, C)": OBS4, "Observer HEXACO + features": OBS4 + list(FEAT)}
rows = []
for c in COMP:
    m = d[["split", c] + OBS4 + list(FEAT)].dropna()
    tr, va, te = (m[m.split == s] for s in ["Training", "Validation", "Testing"])
    tv = pd.concat([tr, va])
    rows.append(dict(competency=COMP[c], predictors="Mean baseline", **metrics(np.full(len(te), tv[c].mean()), te[c])))
    for name, cols in SETS.items():
        a = min([0.1, 1, 10, 100, 1000, 10000], key=lambda a: metrics(model(a).fit(tr[cols], tr[c]).predict(va[cols]), va[c])["RMSE"])
        rows.append(dict(competency=COMP[c], predictors=name, alpha=a, **metrics(model(a).fit(tv[cols], tv[c]).predict(te[cols]), te[c])))
t3d = pd.DataFrame(rows)
t3d.round(4).to_csv(f"{OUT}/t3d_prediction.csv", index=False)
wide = t3d.assign(cell=[f"{r:.2f} [{lo:.2f}, {hi:.2f}]" if r == r else "—" for r, lo, hi in zip(t3d.r, t3d.r_lo, t3d.r_hi)]) \
          .pivot(index="predictors", columns="competency", values="cell").reindex(index=["Mean baseline"] + list(SETS), columns=list(COMP.values()))
wide.to_latex(f"{OUT}/t3d_prediction.tex", escape=True, label="tab:t3d_prediction",
              caption=f"Prediction of competency ratings on the Testing split (n = {int(t3d.n.median())}): Pearson r with 95\\% "
                      "bootstrap CI. Ridge; alpha chosen on Validation, refit on Training + Validation.")
pd.set_option("display.width", 220)
print(f"\nT3d prediction on Testing (n = {int(t3d.n.median())}): r [95% CI]")
print(wide.to_string())
print("\nR² on Testing:")
print(t3d.pivot(index="predictors", columns="competency", values="R2").reindex(index=["Mean baseline"] + list(SETS),
      columns=list(COMP.values())).round(3).to_string())
print("\nsaved to", OUT, ":", sorted(os.listdir(OUT)))

# %%
#@title T3e: does adding behaviour features to observer HEXACO improve prediction? Paired bootstrap on Testing (run after Task 3)
# Same models as T3d. Both models are scored on the same 5,000 resamples of the Testing participants, so the CI is for the gain.
# p_one_sided = share of resamples with gain ≤ 0. Holm correction over the 5 competencies.
from statsmodels.stats.multitest import multipletests
B = 5000
rng = np.random.default_rng(0)
r2 = lambda g, y: 1 - ((g - y) ** 2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)
def r_rows(g, y):
    g, y = g - g.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    return (g * y).sum(-1) / np.sqrt((g ** 2).sum(-1) * (y ** 2).sum(-1))
rows = []
for c in COMP:
    m = d[["split", c] + OBS4 + list(FEAT)].dropna()
    tr, va, te = (m[m.split == s] for s in ["Training", "Validation", "Testing"])
    tv, y = pd.concat([tr, va]), te[c].values
    pred = {}
    for name, cols in {"hex": OBS4, "both": OBS4 + list(FEAT)}.items():
        a = min([0.1, 1, 10, 100, 1000, 10000], key=lambda a: metrics(model(a).fit(tr[cols], tr[c]).predict(va[cols]), va[c])["RMSE"])
        pred[name] = model(a).fit(tv[cols], tv[c]).predict(te[cols])
    idx = rng.integers(0, len(y), (B, len(y)))
    yb, hb, bb = y[idx], pred["hex"][idx], pred["both"][idx]
    dr2, dr = r2(bb, yb) - r2(hb, yb), r_rows(bb, yb) - r_rows(hb, yb)
    rows.append(dict(competency=COMP[c], n=len(y), R2_hexaco=r2(pred["hex"], y), R2_both=r2(pred["both"], y),
                     dR2=r2(pred["both"], y) - r2(pred["hex"], y), dR2_lo=np.percentile(dr2, 2.5), dR2_hi=np.percentile(dr2, 97.5),
                     dr=r_rows(pred["both"], y) - r_rows(pred["hex"], y), dr_lo=np.percentile(dr, 2.5), dr_hi=np.percentile(dr, 97.5),
                     p_one_sided=(dr2 <= 0).mean()))
t3e = pd.DataFrame(rows)
t3e["p_holm"] = multipletests(t3e.p_one_sided, method="holm")[1]
t3e.round(4).to_csv(f"{OUT}/t3e_increment_bootstrap.csv", index=False)
tex = t3e.assign(**{"R² HEXACO": t3e.R2_hexaco.map("{:.3f}".format), "R² HEXACO + features": t3e.R2_both.map("{:.3f}".format),
                    "ΔR² [95% CI]": [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(t3e.dR2, t3e.dR2_lo, t3e.dR2_hi)],
                    "p (Holm)": t3e.p_holm.map("{:.3f}".format)}).set_index("competency").iloc[:, -4:]
tex.to_latex(f"{OUT}/t3e_increment_bootstrap.tex", escape=True, label="tab:t3e_increment",
             caption=f"Gain in Testing-split R² (n = {int(t3e.n.median())}) from adding the 13 behaviour features to observer-rated "
                     f"H, X, A, C (Ridge). 95\\% CI from {B:,} paired bootstrap resamples; one-sided p, Holm-corrected over competencies.")
print(f"T3e: gain from adding behaviour features to observer HEXACO (Testing n = {int(t3e.n.median())}, {B:,} paired bootstrap resamples)")
print(t3e[["competency", "R2_hexaco", "R2_both", "dR2", "dR2_lo", "dR2_hi", "dr", "dr_lo", "dr_hi", "p_one_sided", "p_holm"]].round(3).to_string(index=False))

# %%
#@title T3f: final incremental-prediction table (standalone; Noor 1 Nov, point 3C) → eval/task3/t3f_incremental_final.*
# For each competency on Testing (n = 130): r and R² with 95% CIs for (1) behaviour features, (2) observer HEXACO (H, X, A, C),
# (3) HEXACO + features; the gain of (3) over (2) as ΔR² and Δr with paired-bootstrap CIs, one-sided p and Holm-corrected p.
# Same models as T3d/T3e (Ridge, alpha chosen on Validation by RMSE, refit on Training + Validation). Held-out prediction, unlike
# the full-sample correlations in T3a–T3c.
import os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

PATH = next(p for p in ["/content/drive/MyDrive/ICT302/data/participant_features_with_labels.csv",
                        "data/participant_features_with_labels.csv"] if os.path.exists(p))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(PATH))), "eval", "task3")
os.makedirs(OUT, exist_ok=True)
COMP = {"mean_rating_Integr": "Integrity", "mean_rating_Colleg": "Collegiality", "mean_rating_Soc_vers": "Social versatility",
        "mean_rating_dev_orient": "Development orientation", "mean_rating_hirea": "Interview performance"}
FEATS = ["smile", "gaze_camera", "gaze_down", "gaze_side", "gaze_up", "head_frontal", "head_down", "head_tilted", "hands_visible",
         "gesture", "self_touch", "gaze_change", "head_change"]
OBS4 = [f"p_{t}_observer" for t in "HXAC"]
d = pd.read_csv(PATH, dtype={"participant_id": str}).set_index("participant_id")
FEATS = [f for f in FEATS if f in d]
SETS = {"features": FEATS, "hexaco": OBS4, "both": OBS4 + FEATS}
B = 5000
mk = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))
r2 = lambda g, y: 1 - ((g - y) ** 2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1)
def rr(g, y):
    g, y = g - g.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    return (g * y).sum(-1) / np.sqrt((g ** 2).sum(-1) * (y ** 2).sum(-1))
ci = lambda v: np.percentile(v, [2.5, 97.5])
rng = np.random.default_rng(0)
rows = []
for c, cname in COMP.items():
    m = d[["split", c] + OBS4 + FEATS].dropna()
    tr, va, te = (m[m.split == s] for s in ["Training", "Validation", "Testing"])
    tv, y = pd.concat([tr, va]), te[c].values
    pred = {}
    for name, cols in SETS.items():
        a = min([0.1, 1, 10, 100, 1000, 10000],
                key=lambda a: np.sqrt(np.mean((mk(a).fit(tr[cols], tr[c]).predict(va[cols]) - va[c].values) ** 2)))
        pred[name] = mk(a).fit(tv[cols], tv[c]).predict(te[cols])
    idx = rng.integers(0, len(y), (B, len(y)))
    yb = y[idx]
    row = dict(competency=cname, n=len(y))
    for name in SETS:
        pb = pred[name][idx]
        row.update({f"r_{name}": rr(pred[name], y), f"r_{name}_ci": ci(rr(pb, yb)),
                    f"R2_{name}": r2(pred[name], y), f"R2_{name}_ci": ci(r2(pb, yb))})
    dR2 = r2(pred["both"][idx], yb) - r2(pred["hexaco"][idx], yb)
    dr = rr(pred["both"][idx], yb) - rr(pred["hexaco"][idx], yb)
    row.update(dR2=row["R2_both"] - row["R2_hexaco"], dR2_ci=ci(dR2), dr=row["r_both"] - row["r_hexaco"], dr_ci=ci(dr),
               p_one_sided=float((dR2 <= 0).mean()))
    rows.append(row)
t3f = pd.DataFrame(rows)
t3f["p_holm"] = multipletests(t3f.p_one_sided, method="holm")[1]
f2 = lambda v, c: f"{v:.2f} [{c[0]:.2f}, {c[1]:.2f}]"
f3 = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
paper = pd.DataFrame({"Competency": t3f.competency,
                      "Features r": [f2(v, c) for v, c in zip(t3f.r_features, t3f.r_features_ci)],
                      "Features R²": [f3(v, c) for v, c in zip(t3f.R2_features, t3f.R2_features_ci)],
                      "HEXACO r": [f2(v, c) for v, c in zip(t3f.r_hexaco, t3f.r_hexaco_ci)],
                      "HEXACO R²": [f3(v, c) for v, c in zip(t3f.R2_hexaco, t3f.R2_hexaco_ci)],
                      "HEXACO + features r": [f2(v, c) for v, c in zip(t3f.r_both, t3f.r_both_ci)],
                      "HEXACO + features R²": [f3(v, c) for v, c in zip(t3f.R2_both, t3f.R2_both_ci)],
                      "ΔR² [95% CI]": [f3(v, c) for v, c in zip(t3f.dR2, t3f.dR2_ci)],
                      "p (Holm)": t3f.p_holm.map("{:.3f}".format)}).set_index("Competency")
flat = t3f.copy()
for col in [c for c in flat if c.endswith("_ci")]:
    flat[col.replace("_ci", "_lo")], flat[col.replace("_ci", "_hi")] = zip(*flat.pop(col))
flat.round(4).to_csv(f"{OUT}/t3f_incremental_final.csv", index=False)
paper.to_latex(f"{OUT}/t3f_incremental_final.tex", escape=True, label="tab:t3f_incremental",
               caption=f"Held-out prediction of competency ratings (Testing, n = {int(t3f.n.median())}). Ridge regression; alpha chosen on "
                       "Validation, refit on Training + Validation. 95\\% CIs and the one-sided test of ΔR² (HEXACO + features minus "
                       f"HEXACO) from {B:,} paired bootstrap resamples of Testing participants; p Holm-corrected over the five competencies.")
pd.set_option("display.width", 250)
print(paper.to_string())
