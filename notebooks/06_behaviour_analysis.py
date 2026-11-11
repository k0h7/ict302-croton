# %% [markdown]
# # 06_behaviour_analysis: behaviour features → X/C (H1) and ↔ competencies (H2)
# ICT302 Team Croton. Runs on the f4 output of `05_behaviour_features` (CPU only, ~1 min).
# 1. Aggregate per-frame labels → `data/behaviour_features.csv` (all 6 videos) and `data/behaviour_features_q36.csv` (q3–q6 only).
# 2. Task 2 method 3: StandardScaler + Ridge, alpha chosen on Validation (RMSE), refit on Training + Validation, scored on Testing.
#    Compared with the mean baseline and the direct VLM scores (V8/V16/V32) on the same 130 Testing participants.
#    95% CIs: 2,000 bootstrap resamples of the Testing participants.
# 3. H2: Spearman correlations of each feature with the 5 competencies (and X/C), all 646 participants, Benjamini–Hochberg FDR.
# **Data rules:** only aggregates are printed.

# %%
#@title Aggregate + Ridge (Task 2 method 3) + features ↔ competencies (H2)
import json, os, sys, importlib
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

ROOT = "/content/drive/MyDrive/ICT302"
N_FRAMES = 8
COMPETENCIES = ["mean_rating_Integr", "mean_rating_Colleg", "mean_rating_Soc_vers", "mean_rating_dev_orient", "mean_rating_hirea"]
sys.path.insert(0, "/content")
import features_lib as L
importlib.reload(L)
assert L.PROMPT_ID == "f4"

# participant_level.csv (03_evaluate): split, labels and the direct VLM scores V8/V16/V32
pl = pd.read_csv(f"{ROOT}/eval/participant_level.csv", dtype={"participant_id": str}).set_index("participant_id")
labels = pd.concat([pd.read_csv(f"/content/avi/{s}.csv", dtype={"id": str}).assign(split=s)
                    for s in ["Training", "Validation", "Testing"]]).set_index("id")

# 1. Aggregate
raw = pd.read_json(f"{ROOT}/results/features_raw.jsonl", lines=True, dtype={"participant_id": str})
raw = raw[(raw.prompt_id == L.PROMPT_ID) & (raw.n_frames == N_FRAMES) & (raw.status == "ok")].drop_duplicates("response_id", keep="last")
resp = L.response_table(raw)
resp["generic"] = resp.response_id.str.endswith(("_q1", "_q2"))
print(f"videos {len(resp)} | participants {resp.participant_id.nunique()} | frames with valid JSON "
      f"{raw.frames_json_ok.sum() / raw.n_frames.sum():.1%} | valid labels {raw.n_valid.sum() / (raw.n_frames.sum() * len(L.FRAME_ITEMS)):.1%}")
print(L.describe(resp).to_string())
print("not_observable rate per item:", resp[L.RATE_COLS].mean().round(3).rename(lambda c: c.replace("_not_observable_rate", "")).to_dict())

def features(r, name):
    part = L.participant_table(r, labels.split)
    part.index.name = "participant_id"
    keep = [c for c in L.FEATURE_COLS if part[c].notna().all() and part.loc[labels.index[labels.split == "Training"].intersection(part.index), c].std() > 0]
    part[keep].round(4).to_csv(f"{ROOT}/data/{name}.csv")
    print(f"{name}: {part[keep].shape} | left out: {sorted(set(L.FEATURE_COLS) - set(keep))}")
    return part[keep]

F = {"all 6 videos": features(resp, "behaviour_features"), "q3–q6 only": features(resp[~resp.generic], "behaviour_features_q36")}

# 2. Task 2 method 3
rng = np.random.default_rng(0)
def metrics(g, t):
    g, t = np.asarray(g, float), np.asarray(t, float)
    ok = ~np.isnan(g) & ~np.isnan(t)
    g, t = g[ok], t[ok]
    r = pearsonr(g, t)[0] if g.std() > 1e-9 else np.nan
    boot = [pearsonr(g[i], t[i])[0] for i in (rng.integers(0, len(g), len(g)) for _ in range(2000))] if g.std() > 1e-9 else [np.nan]
    return dict(n=len(g), MAE=np.mean(np.abs(g - t)), RMSE=np.sqrt(np.mean((g - t) ** 2)), r=r,
                r_lo=np.nanpercentile(boot, 2.5), r_hi=np.nanpercentile(boot, 97.5))

model = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
rows, coefs = [], {}
for target in ["p_X_observer", "p_C_observer", "X_self", "C_self"]:
    trait = target.removeprefix("p_")[0]
    data = pl[["split"]].join(labels[[target]] if target not in pl else pl[[target]]).dropna()
    tr, va, te = (data.index[data.split == s] for s in ["Training", "Validation", "Testing"])
    rows.append(dict(target=target, method="1. Mean of Training+Validation",
                     **metrics(np.full(len(te), data.loc[tr.append(va), target].mean()), data.loc[te, target])))
    for k in [8, 16, 32]:
        if f"V{k}:{trait}" in pl:
            rows.append(dict(target=target, method=f"2. VLM direct score V{k}", **metrics(pl.loc[te, f"V{k}:{trait}"], data.loc[te, target])))
    for fname, X in F.items():
        Xtr, Xva, Xte = X.loc[tr], X.loc[va], X.loc[te]
        best = min(ALPHAS, key=lambda a: metrics(model(a).fit(Xtr, data.loc[tr, target]).predict(Xva), data.loc[va, target])["RMSE"])
        m = model(best).fit(pd.concat([Xtr, Xva]), data.loc[tr.append(va), target])
        rows.append(dict(target=target, method=f"3. Behaviour features → Ridge ({fname})", alpha=best,
                         **metrics(m.predict(Xte), data.loc[te, target])))
        coefs[(target, fname)] = pd.Series(m[-1].coef_, X.columns)
res = pd.DataFrame(rows).round(3)
res.to_csv(f"{ROOT}/eval/task2_method3.csv", index=False)
pd.set_option("display.width", 200)
print("\nTask 2 (Testing, n = 130; r with 95% bootstrap CI)")
print(res.to_string(index=False))
print("\nStandardised Ridge coefficients (all 6 videos):")
print(pd.DataFrame({t: coefs[(t, "all 6 videos")] for t in ["p_X_observer", "p_C_observer"]}).round(3).to_string())

# 3. H2: features ↔ competencies (and X/C), all participants, BH-FDR over the whole table
X = F["all 6 videos"]
targets = COMPETENCIES + ["p_X_observer", "p_C_observer"]
h2 = []
for f in X.columns:
    for t in targets:
        d = X[[f]].join(labels[[t]]).dropna()
        rho, p = spearmanr(d[f], d[t])
        h2.append(dict(feature=f, target=t, n=len(d), rho=rho, p=p))
h2 = pd.DataFrame(h2)
h2["q_fdr"] = multipletests(h2.p, method="fdr_bh")[1]
h2 = h2.round(4)
h2.to_csv(f"{ROOT}/eval/h2_features_competencies.csv", index=False)
print(f"\nH2: {len(h2)} feature × target pairs | q < .05: {(h2.q_fdr < .05).sum()}")
print(h2.pivot(index="feature", columns="target", values="rho").round(2)[targets].to_string())
print("\nsignificant after FDR (q < .05):")
print(h2[h2.q_fdr < .05].sort_values("q_fdr").to_string(index=False))

# %%
#@title Sensitivity: alpha by 5-fold CV on Training+Validation (instead of the 64 Validation participants); in-sample check
from sklearn.model_selection import GridSearchCV, KFold
GRID = np.logspace(-2, 5, 29)
sens = []
for target in ["p_X_observer", "p_C_observer"]:
    data = pl[["split"]].join(pl[[target]]).dropna()
    tv, te = data.index[data.split != "Testing"], data.index[data.split == "Testing"]
    for fname, Xf in F.items():
        gs = GridSearchCV(model(1), {"ridge__alpha": GRID}, cv=KFold(5, shuffle=True, random_state=0),
                          scoring="neg_root_mean_squared_error").fit(Xf.loc[tv], data.loc[tv, target])
        cv_r = pearsonr(gs.best_estimator_.predict(Xf.loc[tv]), data.loc[tv, target])[0]
        sens.append(dict(target=target, features=fname, alpha=round(gs.best_params_["ridge__alpha"], 2),
                         cv_RMSE=round(-gs.best_score_, 3), train_r=round(cv_r, 3),
                         **{k: round(v, 3) for k, v in metrics(gs.predict(Xf.loc[te]), data.loc[te, target]).items()}))
sens = pd.DataFrame(sens)
sens.to_csv(f"{ROOT}/eval/task2_method3_cv_alpha.csv", index=False)
print(sens.to_string(index=False))

# %%
#@title Deliverable 1: participant features + labels (Drive only, not printed)
part = L.participant_table(resp, labels.split)
label_cols = [f"p_{t}_observer" for t in "HXAC"] + [f"{t}_self" for t in "HEXACO"] + [f"g_{t}_observer" for t in "HEXACO"] + COMPETENCIES
full = labels.loc[part.index, ["split"]].join(part.round(4)).join(labels[label_cols])
full.index.name = "participant_id"
full.to_csv(f"{ROOT}/data/participant_features_with_labels.csv")
print("saved data/participant_features_with_labels.csv", full.shape, "| videos per participant", part.n_videos.min(), "–", part.n_videos.max(),
      "| participants with a filled-in feature", (part.n_items_filled > 0).sum())
