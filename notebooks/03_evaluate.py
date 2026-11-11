# %% [markdown]
# # 03_evaluate: metrics, baselines, H1 / H2 tables and charts
# ICT302 Team Croton. A **CPU** runtime is enough. Reads the outputs of `02_vlm` from Drive and the labels from Hugging Face.
#
# - **Zero-shot** (H1): the model's 1–5 score vs the label of the trait its question activates (q3→H, q4→X, q5→A, q6→C).
# - **Ridge on embeddings** (H1): train on Training+Validation, test on Testing (subject-level split).
# - **Baselines:** mean predictor (training mean) and demographics-only ridge. Partial r controls for demographics.
# - **H2a:** HEXACO labels ↔ competency labels (CSV only, Benjamini–Hochberg FDR).
# - **H2b:** participant embedding (mean of q3–q6) → competencies, ridge.
#
# Labels are joined **only here**, so any label source can be evaluated without re-running the GPU.
# Outputs go to `eval/` on Drive. Cell outputs show **aggregate metrics only**.

# %%
#@title Settings
LABEL_SOURCES = "observer_p,self,observer_g"  #@param {type:"string"}
MAIN_CONDITION = "TV16"  #@param {type:"string"}
N_PERM = 5000  #@param {type:"integer"}
SHOW_PLOTS = False  #@param {type:"boolean"}

ROOT = "/content/drive/MyDrive/ICT302"
REPO = "APAL-SEU/AVI-Personality"
REVISION = "5842a024473a28dd8ac2c36fcbf22d21451652ba"
SPLITS = ["Training", "Validation", "Testing"]
TRAITS = ["H", "X", "A", "C"]
LABEL_COL = {"observer_p": "p_{t}_observer", "observer_g": "g_{t}_observer", "self": "{t}_self"}
COMPETENCIES = ["mean_rating_Integr", "mean_rating_Colleg", "mean_rating_Soc_vers", "mean_rating_dev_orient", "mean_rating_hirea"]
DEMOG_NUM = ["age", "work_experience", "english_proficiency", "accent_strength"]
DEMOG_CAT = ["gender", "education"]

# %%
#@title Metric functions (+ self-check on synthetic data)
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def metrics(pred, true, ref_mean=None, D=None):
    """Pearson r (+ permutation p), Spearman rho, MAE, R² vs a mean predictor, partial r controlling for D."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    ok = np.isfinite(pred) & np.isfinite(true)
    pred, true, D = pred[ok], true[ok], None if D is None else np.asarray(D, float)[ok]
    out = dict(n=len(true), mae=np.abs(pred - true).mean() if len(true) else np.nan)
    if len(true) < 3 or np.std(pred) == 0 or np.std(true) == 0:
        return out
    ref = true.mean() if ref_mean is None else ref_mean
    out.update(r=stats.pearsonr(pred, true).statistic,
               p_perm=stats.pearsonr(pred, true, method=stats.PermutationMethod(n_resamples=N_PERM, random_state=0)).pvalue,
               rho=stats.spearmanr(pred, true).statistic,
               r2=1 - ((true - pred) ** 2).sum() / ((true - ref) ** 2).sum())
    if D is not None and len(true) > D.shape[1] + 5:
        D1 = np.c_[np.ones(len(D)), D]
        res = lambda v: v - D1 @ np.linalg.lstsq(D1, v, rcond=None)[0]
        out["r_partial"] = stats.pearsonr(res(pred), res(true)).statistic
    return out

def ridge(Xtr, ytr, Xte):
    ok = np.isfinite(ytr)
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13)))
    return model.fit(Xtr[ok], ytr[ok]).predict(Xte)

# self-check: perfect, noisy and learnable synthetic predictions (no real data involved)
N_PERM_REAL, N_PERM = N_PERM, 200
_rng = np.random.default_rng(0)
_y = _rng.uniform(1, 5, 300)
assert abs(metrics(_y, _y)["r"] - 1) < 1e-9 and metrics(_y, _y)["mae"] == 0
assert metrics(_y + _rng.normal(0, 0.3, 300), _y)["r"] > 0.9
assert metrics(_rng.uniform(1, 5, 300), _y)["p_perm"] > 0.01
_X = np.c_[_y, _rng.normal(size=(300, 50))]
assert metrics(ridge(_X[:200], _y[:200], _X[200:]), _y[200:])["r"] > 0.9
N_PERM = N_PERM_REAL
print("self-check ok")

# %%
#@title Load predictions, embeddings and labels
import json, os
import matplotlib.pyplot as plt
from google.colab import drive, userdata
from huggingface_hub import hf_hub_download

drive.mount("/content/drive")
os.makedirs(f"{ROOT}/eval", exist_ok=True)
TOKEN = userdata.get("HF_TOKEN")
labels = pd.concat([pd.read_csv(hf_hub_download(REPO, f"{s}.csv", repo_type="dataset", revision=REVISION, token=TOKEN,
                                                local_dir="/content/avi"), dtype={"id": str}).assign(split=s) for s in SPLITS])
labels = labels.set_index("id")
demog = pd.concat([labels[DEMOG_NUM], pd.get_dummies(labels[DEMOG_CAT].astype("category"), drop_first=True)], axis=1).astype(float)
demog = demog.fillna(demog.median())

pred = pd.read_csv(f"{ROOT}/results/predictions.csv", dtype={"participant_id": str})
pred = pred[pred.status == "ok"].drop_duplicates(["experiment_id", "response_id"], keep="last")
exps = sorted(pred.experiment_id.unique())
cond_of = dict(zip(pred.experiment_id, pred.experiment_id.str.split("_").str[0]))
sources = [s.strip() for s in LABEL_SOURCES.split(",") if s.strip()]

def emb(exp, response_ids):
    return np.stack([np.load(f"{ROOT}/results/emb/{exp}/{r}.npy").astype(np.float32) for r in response_ids])

test_ids = set(labels.index[labels.split == "Testing"])
print(f"{len(pred)} ok predictions | {len(exps)} experiments | {pred.participant_id.nunique()} participants "
      f"({pred.drop_duplicates('participant_id').split.value_counts().to_dict()})")

# %%
#@title H1: zero-shot, ridge and baselines per trait × label source
rows = []
for t in TRAITS:
    for src in sources:
        col = LABEL_COL[src].format(t=t)
        y = labels[col]
        # baselines on the same test participants as the embeddings (all participants with a label)
        tr_ids = [i for i in labels.index if i not in test_ids]
        te_ids = sorted(test_ids)
        ref = y[tr_ids].mean()
        rows.append(dict(analysis="baseline", condition="mean", trait=t, label=src, eval_set="test",
                         **metrics(np.full(len(te_ids), ref), y[te_ids], ref)))
        rows.append(dict(analysis="baseline", condition="demographics", trait=t, label=src, eval_set="test",
                         **metrics(ridge(demog.loc[tr_ids].values, y[tr_ids].values, demog.loc[te_ids].values), y[te_ids], ref)))
        for exp in exps:
            d = pred[(pred.experiment_id == exp) & (pred.target == t)]
            for eval_set, dd in [("all", d), ("test", d[d.participant_id.isin(test_ids)])]:
                rows.append(dict(analysis="zero_shot", condition=cond_of[exp], experiment_id=exp, trait=t, label=src, eval_set=eval_set,
                                 **metrics(dd.predicted_score, y[dd.participant_id], ref, demog.loc[dd.participant_id])))
            tr, te = d[~d.participant_id.isin(test_ids)], d[d.participant_id.isin(test_ids)]
            if len(tr) >= 20 and len(te) >= 3:
                p = ridge(emb(exp, tr.response_id), y[tr.participant_id].values, emb(exp, te.response_id))
                rows.append(dict(analysis="ridge", condition=cond_of[exp], experiment_id=exp, trait=t, label=src, eval_set="test",
                                 **metrics(p, y[te.participant_id], ref, demog.loc[te.participant_id])))
h1 = pd.DataFrame(rows)
def add_fdr(df, by):  # Benjamini-Hochberg q within each family of tests
    df["q_fdr"] = np.nan
    if "p_perm" in df:
        for _, g in df[df.p_perm.notna()].groupby(by):
            df.loc[g.index, "q_fdr"] = stats.false_discovery_control(g.p_perm)
    return df
h1 = add_fdr(h1, ["analysis", "label", "eval_set"])
h1.to_csv(f"{ROOT}/eval/h1_metrics.csv", index=False)
show = h1[(h1.eval_set == "test") | (h1.analysis == "zero_shot")]
print(show.pivot_table(index=["analysis", "condition", "eval_set"], columns=["label", "trait"], values="r").round(2).to_string())
if (h1.analysis == "ridge").sum() == 0:
    print("ridge skipped: fewer than 20 training or 3 test participants with predictions (expected in the pilot)")

# %%
#@title H2a: HEXACO labels ↔ competencies (CSV only, all participants)
hex_cols = [c for c in labels.columns if c.endswith("_observer") or c.endswith("_self")]
r2a = []
for h in hex_cols:
    for c in COMPETENCIES:
        ok = labels[[h, c]].dropna()
        r = stats.pearsonr(ok[h], ok[c])
        r2a.append(dict(hexaco=h, competency=c, n=len(ok), r=r.statistic, p=r.pvalue))
h2a = pd.DataFrame(r2a)
h2a["q_fdr"] = stats.false_discovery_control(h2a.p)
h2a.to_csv(f"{ROOT}/eval/h2a_correlations.csv", index=False)
print(h2a.pivot(index="hexaco", columns="competency", values="r").round(2).to_string())
print(f"significant after FDR (q < .05): {(h2a.q_fdr < .05).sum()} / {len(h2a)}")

# %%
#@title H2b: participant embedding (mean of q3–q6) → competencies
r2b = []
tr_ids, te_ids = [i for i in labels.index if i not in test_ids], sorted(test_ids)
for c in COMPETENCIES:  # baselines on the same split
    y = labels[c]
    ref = y[tr_ids].mean()
    r2b.append(dict(condition="mean", competency=c, **metrics(np.full(len(te_ids), ref), y[te_ids], ref)))
    r2b.append(dict(condition="demographics", competency=c,
                    **metrics(ridge(demog.loc[tr_ids].values, y[tr_ids].values, demog.loc[te_ids].values), y[te_ids], ref)))
for exp in exps:
    d = pred[pred.experiment_id == exp]
    full = d.groupby("participant_id").filter(lambda g: len(g) == 4)
    pids = sorted(full.participant_id.unique())
    if not pids:
        continue
    X = np.stack([emb(exp, full[full.participant_id == p].sort_values("question").response_id).mean(0) for p in pids])
    is_te = np.array([p in test_ids for p in pids])
    if (~is_te).sum() < 20 or is_te.sum() < 3:
        continue
    for c in COMPETENCIES:
        y = labels.loc[pids, c].values
        r2b.append(dict(condition=cond_of[exp], experiment_id=exp, competency=c,
                        **metrics(ridge(X[~is_te], y[~is_te], X[is_te]), y[is_te], np.nanmean(y[~is_te]), demog.loc[np.array(pids)[is_te]])))
h2b = add_fdr(pd.DataFrame(r2b), ["condition"]) if r2b else pd.DataFrame(r2b)
h2b.to_csv(f"{ROOT}/eval/h2b_metrics.csv", index=False)
print(h2b.pivot(index="condition", columns="competency", values="r").round(2).to_string() if len(h2b)
      else "H2b skipped: too few participants with all four responses (expected in the pilot)")

# %%
#@title Participant-level and response-level tables with labels (Drive only, not printed)
lab_cols = [LABEL_COL[s].format(t=t) for s in sources for t in TRAITS] + COMPETENCIES
resp_lab = pred.merge(labels[lab_cols], left_on="participant_id", right_index=True, how="left")
for src in sources:
    resp_lab[f"label_{src}"] = [labels.at[p, LABEL_COL[src].format(t=t)] for p, t in zip(resp_lab.participant_id, resp_lab.target)]
resp_lab.to_csv(f"{ROOT}/eval/predictions_with_labels.csv", index=False)
wide = pred.assign(col=pred.experiment_id.map(cond_of) + ":" + pred.target).pivot_table(
    index="participant_id", columns="col", values="predicted_score")
wide.join(labels[["split"] + lab_cols]).to_csv(f"{ROOT}/eval/participant_level.csv")
print("saved:", sorted(os.listdir(f"{ROOT}/eval")))

# %%
#@title Charts → eval/*.png (shown only if SHOW_PLOTS). Tables behind every chart are the CSVs above
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODALITY_COLOR = {"T": "#1baf7a", "V": "#2a78d6", "TV": "#eb6834"}  # validated 3-slot categorical (all pairs, light)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#184f95", "#86b6ef", "#f0efec", "#f0a09f", "#b8302f"])
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

def finish(fig, name):
    fig.savefig(f"{ROOT}/eval/{name}.png", dpi=150, bbox_inches="tight")
    plt.show() if SHOW_PLOTS else plt.close(fig)

# H1: Pearson r per condition, small multiples (rows = label source, columns = trait); colour = modality
order = [c for c in ["T", "V8", "V16", "V32", "TV8", "TV16", "TV32"] if c in cond_of.values()]
for analysis in ["zero_shot", "ridge"]:
    d = h1[(h1.analysis == analysis) & (h1.eval_set == "test")]
    if "r" not in d or d.r.isna().all():
        continue
    fig, axes = plt.subplots(len(sources), 4, figsize=(13, 2.6 * len(sources)), sharey=True, squeeze=False)
    for row, src in zip(axes, sources):
        for ax, t in zip(row, TRAITS):
            r = d[(d.label == src) & (d.trait == t)].set_index("condition").r.reindex(order)
            ax.bar(range(len(order)), r.fillna(0), width=0.7, color=[MODALITY_COLOR[c.rstrip("0123456789")] for c in order])
            ax.axhline(0, color=INK2, lw=0.8)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xticks(range(len(order)), order, rotation=45)
            ax.set_title(f"{t} · {src}")
        row[0].set_ylabel("Pearson r (test)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in MODALITY_COLOR.values()]
    fig.tight_layout()
    fig.legend(handles, ["transcript only", "frames only", "frames + transcript"], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), title=f"H1 {analysis.replace('_', '-')}: model vs labels (test split)")
    finish(fig, f"fig_h1_{analysis}")

# Main condition: model score vs label, one panel per trait
d = resp_lab[resp_lab.experiment_id.map(cond_of) == MAIN_CONDITION]
if len(d):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True, sharey=True)
    for ax, t in zip(axes, TRAITS):
        dd = d[d.target == t]
        ax.plot([1, 5], [1, 5], color=GRID, lw=1, zorder=0)
        ax.scatter(dd.predicted_score, dd[f"label_{sources[0]}"], s=36, color=MODALITY_COLOR["TV"], alpha=0.7,
                   edgecolors="white", linewidths=0.8)
        ax.set(title=t, xlabel=f"{MAIN_CONDITION} model score", xlim=(1, 5), ylim=(1, 5))
    axes[0].set_ylabel(f"{sources[0]} label")
    fig.tight_layout()
    finish(fig, f"fig_scatter_{MAIN_CONDITION}")

# H2a: HEXACO labels × competencies, diverging around 0, * = FDR q < .05
r_ = h2a.pivot(index="hexaco", columns="competency", values="r").reindex(index=hex_cols, columns=COMPETENCIES)
q_ = h2a.pivot(index="hexaco", columns="competency", values="q_fdr").reindex(index=hex_cols, columns=COMPETENCIES)
lim = max(0.5, float(np.nanmax(np.abs(r_.values))))
fig, ax = plt.subplots(figsize=(7, 0.38 * len(r_) + 1.5))
im = ax.imshow(r_.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(len(COMPETENCIES)), [c.removeprefix("mean_rating_") for c in COMPETENCIES], rotation=30, ha="right")
ax.set_yticks(range(len(r_)), r_.index)
ax.spines[:].set_visible(False)
for i in range(r_.shape[0]):
    for j in range(r_.shape[1]):
        v = r_.iat[i, j]
        ax.text(j, i, f"{v:.2f}{'*' if q_.iat[i, j] < .05 else ''}", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 0.6 * lim else INK)
fig.colorbar(im, ax=ax, shrink=0.6, label="Pearson r")
ax.set_title(f"H2a: HEXACO labels vs competencies (n ≈ {int(h2a.n.median())}; * FDR q < .05)")
fig.tight_layout()
finish(fig, "fig_h2a_heatmap")
print("figures:", sorted(f for f in os.listdir(f"{ROOT}/eval") if f.endswith(".png")))
