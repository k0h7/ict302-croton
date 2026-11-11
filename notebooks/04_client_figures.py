# %% [markdown]
# # 04_client_figures: tables and charts for the client
# ICT302 Team Croton. Add these cells **at the bottom** of the main notebook. A **CPU** runtime is enough.
#
# Run first: the mount cell, then the 03 cells **Settings**, **Metric functions** and **Load predictions, embeddings and labels**.
# These cells reuse their variables (`labels`, `pred`, `demog`, `emb`, `ridge`, `test_ids`, `cond_of`, …) and the 03 tables on Drive.
#
# What they add (all on the **test split, 130 participants**, label = trained observers' rating `observer_p`):
# - **Table 1:** pipeline completeness (videos, frames, transcripts, model passes)
# - **Table 2:** ground truth vs model score, mean (SD) per trait
# - **Table 3:** headline results per input type: correlation, high/low accuracy, MAE, significance
# - **Charts:** accuracy by input type, correlation by input type, model vs ground truth scatter, score distributions, competencies (H2b)
#
# **High/low accuracy:** each participant is "high" or "low" on a trait (split at the median). We check how often the model puts them on the
# same side. **50 % = guessing.** The model's split point is the median of its own scores, so its tendency to rate high does not matter.
# Outputs: `eval/client/*.png` and `*.csv`. Cell outputs show **aggregates only**; charts are shown in the notebook (`SHOW_PLOTS`).

# %%
#@title Client 0 · Settings and helpers
import json, os
import matplotlib.pyplot as plt
LABEL = "observer_p"  #@param ["observer_p", "observer_g", "self"]
SHOW_PLOTS = True  #@param {type:"boolean"}
RIDGE = True  #@param {type:"boolean"}
# RIDGE = False skips the ridge probes: they read ~18,000 embedding files, which takes 30–60 min on a fresh Drive mount
OUT = f"{ROOT}/eval/client"
os.makedirs(OUT, exist_ok=True)

ORDER = ["T", "V8", "V16", "V32", "TV8", "TV16", "TV32"]
NAMES = {"T": "Transcript only", "V8": "Video 8 frames", "V16": "Video 16 frames", "V32": "Video 32 frames",
         "TV8": "Transcript + 8 frames", "TV16": "Transcript + 16 frames", "TV32": "Transcript + 32 frames",
         "demographics": "Demographics only (baseline)", "mean": "Average (baseline)"}
TRAIT_NAMES = {"H": "Honesty-Humility", "X": "Extraversion", "A": "Agreeableness", "C": "Conscientiousness"}
COMP_NAMES = {"mean_rating_Integr": "Integrity", "mean_rating_Colleg": "Collegiality", "mean_rating_Soc_vers": "Social versatility",
              "mean_rating_dev_orient": "Development orientation", "mean_rating_hirea": "Hireability"}
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e4e3df", "#9a9893"
MODALITY_COLOR = {"T": "#1baf7a", "V": "#2a78d6", "TV": "#eb6834"}  # same palette as the 03 charts
color = lambda c: MODALITY_COLOR.get(c.rstrip("0123456789"), BASE)
plt.rcParams.update({"axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

def finish(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight")
    plt.show() if SHOW_PLOTS else plt.close(fig)

def wilson(k, n, z=1.96):  # 95 % confidence interval for a proportion
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h

def high_low(pred_, true_, true_cut):
    """Share of participants the predictor puts on the same side of the median as the ground truth."""
    ok = np.isfinite(pred_) & np.isfinite(true_)
    p_hi, t_hi = pred_[ok] > np.median(pred_[ok]), true_[ok] > true_cut
    k, n = int((p_hi == t_hi).sum()), int(ok.sum())
    return k / n if n else np.nan, *wilson(k, n), n

h1_saved = pd.read_csv(f"{ROOT}/eval/h1_metrics.csv")
h2b_saved = pd.read_csv(f"{ROOT}/eval/h2b_metrics.csv")
conds = [c for c in ORDER if c in set(cond_of.values())]
exp_of = {v: k for k, v in cond_of.items()}
print("label:", LABEL, "| conditions:", conds, "| test participants:", len(test_ids))

# %%
#@title Client 1 · Table 1: pipeline completeness
resp_meta = pd.read_csv(f"{ROOT}/data/responses.csv", dtype={"participant_id": str})
tr_meta = pd.read_json(f"{ROOT}/data/transcripts.jsonl", lines=True)
all_pred = pd.read_csv(f"{ROOT}/results/predictions.csv", dtype={"participant_id": str})
prof_path = f"{ROOT}/results/profiles.jsonl"
prof = pd.read_json(prof_path, lines=True) if os.path.exists(prof_path) else pd.DataFrame(columns=["json_ok"])
words = tr_meta.text.fillna("").str.split().str.len()
t1 = pd.DataFrame([
    ("Participants", f"{resp_meta.participant_id.nunique()}", ", ".join(f"{k} {v}" for k, v in resp_meta.drop_duplicates("participant_id").split.value_counts().items())),
    ("Interview answers (q3–q6)", f"{len(resp_meta)}", "4 per participant, one per trait"),
    ("Frames extracted", f"{(resp_meta.frames_status == 'ok').sum()} / {len(resp_meta)}", "32 frames per answer"),
    ("Transcripts (Whisper)", f"{(tr_meta.status == 'ok').sum()} / {len(tr_meta)}", f"empty: {(words == 0).sum()}, median {int(words.median())} words"),
    *[(f"Model passes · {NAMES[c]}", f"{((all_pred.experiment_id == exp_of[c]) & (all_pred.status == 'ok')).sum()} / {len(resp_meta)}", "")
      for c in conds],
    ("Behaviour profiles (test split)", f"{len(prof)}", f"valid JSON {prof.json_ok.mean():.0%}" if len(prof) else ""),
], columns=["Step", "Done", "Notes"])
t1.to_csv(f"{OUT}/table1_pipeline.csv", index=False)
print(t1.to_string(index=False))

# %%
#@title Client 2 · Table 2: ground truth vs model score (test split)
te = sorted(test_ids)
rows = []
for t in TRAITS:
    y = labels.loc[te, LABEL_COL[LABEL].format(t=t)]
    row = {"Trait": TRAIT_NAMES[t], "Ground truth": f"{y.mean():.2f} ({y.std():.2f})"}
    for c in conds:
        d = pred[(pred.experiment_id == exp_of[c]) & (pred.target == t) & pred.participant_id.isin(test_ids)]
        row[NAMES[c]] = f"{d.predicted_score.mean():.2f} ({d.predicted_score.std():.2f})"
    rows.append(row)
t2 = pd.DataFrame(rows)
t2.to_csv(f"{OUT}/table2_ground_truth_vs_model.csv", index=False)
print("mean (SD) on the 1–5 scale, test split, label:", LABEL)
print(t2.to_string(index=False))

# %%
#@title Client 3 · Predictions on the test split (zero-shot, ridge, baselines) and Table 3
tr_all = [i for i in labels.index if i not in test_ids]
long = []
for t in TRAITS:
    col = LABEL_COL[LABEL].format(t=t)
    y = labels[col]
    cut = y[tr_all].median()  # "high" = above the training-set median
    te_ok = [i for i in te if np.isfinite(y[i])]
    base = {"mean": np.full(len(te_ok), y[tr_all].mean()),
            "demographics": ridge(demog.loc[tr_all].values, y[tr_all].values, demog.loc[te_ok].values)}
    for b, p_ in base.items():
        long += [dict(trait=t, method="baseline", condition=b, pid=i, pred=v, true=y[i], cut=cut) for i, v in zip(te_ok, p_)]
    for c in conds:
        d = pred[(pred.experiment_id == exp_of[c]) & (pred.target == t)]
        dte = d[d.participant_id.isin(test_ids)]
        long += [dict(trait=t, method="zero_shot", condition=c, pid=i, pred=v, true=y[i], cut=cut)
                 for i, v in zip(dte.participant_id, dte.predicted_score)]
        if not RIDGE:
            continue
        print(f"ridge {t} · {c} …", flush=True)
        dtr = d[~d.participant_id.isin(test_ids)]
        p_ = ridge(emb(exp_of[c], dtr.response_id), y[dtr.participant_id].values, emb(exp_of[c], dte.response_id))
        long += [dict(trait=t, method="ridge", condition=c, pid=i, pred=v, true=y[i], cut=cut) for i, v in zip(dte.participant_id, p_)]
long = pd.DataFrame(long)

acc = []
for (t, m, c), g in long.groupby(["trait", "method", "condition"]):
    a, lo, hi, n = high_low(g.pred.values, g.true.values, g.cut.iat[0])
    e = (g.pred - g.true).abs()
    acc.append(dict(trait=t, method=m, condition=c, n=n, accuracy=a, acc_lo=lo, acc_hi=hi, mae=e.mean(), within_1=(e <= 1).mean(),
                    r=g[["pred", "true"]].corr().iat[0, 1] if g.pred.std() > 0 else np.nan))
acc = pd.DataFrame(acc)
q = h1_saved[(h1_saved.label == LABEL) & (h1_saved.eval_set == "test")][["analysis", "condition", "trait", "q_fdr"]]
acc = acc.merge(q.rename(columns={"analysis": "method"}), on=["method", "condition", "trait"], how="left")
acc.to_csv(f"{OUT}/accuracy_all.csv", index=False)

pick = [("zero_shot", "T"), ("zero_shot", "V16"), ("zero_shot", "TV16"), ("ridge", "V16"), ("baseline", "demographics")]
t3 = []
for m, c in pick:
    for t in TRAITS:
        g = acc[(acc.method == m) & (acc.condition == c) & (acc.trait == t)]
        if not len(g):
            continue
        g = g.iloc[0]
        t3.append({"Input": NAMES[c] + ("" if m == "baseline" else f" · {m.replace('_', '-')}"), "Trait": TRAIT_NAMES[t],
                   "Correlation r": f"{g.r:.2f}", "High/low accuracy": f"{g.accuracy:.0%} [{g.acc_lo:.0%}–{g.acc_hi:.0%}]",
                   "Mean abs. error": f"{g.mae:.2f}", "Within ±1 point": f"{g.within_1:.0%}",
                   "Significant (FDR q < .05)": "" if pd.isna(g.q_fdr) else ("yes" if g.q_fdr < .05 else "no")})
t3 = pd.DataFrame(t3)
t3.to_csv(f"{OUT}/table3_headline.csv", index=False)
print(f"test split, n = {int(acc.n.median())} per trait | chance accuracy = 50 % | [95 % CI]")
print(t3.to_string(index=False))

# %%
#@title Client 4 · Chart: high/low accuracy and correlation by input type
for metric, ylab, chance, name in [("accuracy", "High/low accuracy (test)", 0.5, "fig_client_accuracy"),
                                   ("r", "Correlation with ground truth (r, test)", 0.0, "fig_client_correlation")]:
    methods = ["zero_shot", "ridge"] if RIDGE else ["zero_shot"]
    fig, axes = plt.subplots(len(methods), 4, figsize=(14, 3.1 * len(methods)), sharey=True, squeeze=False)
    for row, m in zip(axes, methods):
        for ax, t in zip(row, TRAITS):
            d = acc[(acc.method == m) & (acc.trait == t)].set_index("condition").reindex(conds)
            dem = acc[(acc.method == "baseline") & (acc.condition == "demographics") & (acc.trait == t)][metric].iat[0]
            x = np.arange(len(conds))
            ax.bar(x, d[metric] - chance, bottom=chance, width=0.72, color=[color(c) for c in conds])
            if metric == "accuracy":
                ax.errorbar(x, d.accuracy, yerr=[d.accuracy - d.acc_lo, d.acc_hi - d.accuracy], fmt="none", ecolor=INK2, lw=0.8, capsize=2)
            for xi, (c, s) in enumerate(zip(conds, d.q_fdr)):
                if pd.notna(s) and s < .05:
                    top = d.acc_hi.iat[xi] if metric == "accuracy" else d[metric].iat[xi]
                    ax.text(xi, top + 0.01, "*", ha="center", va="bottom", color=INK, fontsize=11)
            ax.axhline(dem, color=BASE, lw=1.4, ls="--")
            ax.axhline(chance, color=INK2, lw=0.8)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xticks(x, conds, rotation=45)
            ax.set_title(f"{TRAIT_NAMES[t]} · {m.replace('_', '-')}")
        row[0].set_ylabel(ylab)
    if metric == "accuracy":
        axes[0, 0].set_ylim(0.3, 1.0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in MODALITY_COLOR.values()] + [plt.Line2D([], [], color=BASE, ls="--", lw=1.4)]
    fig.tight_layout()
    fig.legend(handles, ["transcript only", "video frames only", "transcript + frames", "demographics-only baseline"],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               title=f"{ylab} · label: {LABEL} · * = significant after FDR" + (" · 50 % = guessing" if metric == "accuracy" else ""))
    finish(fig, name)

# %%
#@title Client 5 · Chart: model score vs ground truth (test, zero-shot)
show = [c for c in ["T", "V16", "TV16"] if c in conds]
fig, axes = plt.subplots(len(show), 4, figsize=(13, 3.1 * len(show)), sharex=True, sharey=True, squeeze=False)
for row, c in zip(axes, show):
    for ax, t in zip(row, TRAITS):
        g = long[(long.method == "zero_shot") & (long.condition == c) & (long.trait == t)]
        ax.plot([1, 5], [1, 5], color=GRID, lw=1, zorder=0)
        ax.scatter(g.pred, g.true, s=22, color=color(c), alpha=0.65, edgecolors="white", linewidths=0.6)
        ax.set(xlim=(1, 5), ylim=(1, 5), title=f"{TRAIT_NAMES[t]} · {c} · r = {g[['pred', 'true']].corr().iat[0, 1]:.2f}")
    row[0].set_ylabel("Ground truth")
for ax in axes[-1]:
    ax.set_xlabel("Model score (1–5)")
fig.tight_layout()
finish(fig, "fig_client_scatter")

# %%
#@title Client 6 · Chart: distribution of model scores vs ground truth (test)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.3), sharey=True)
bins = np.linspace(1, 5, 17)
for ax, t in zip(axes, TRAITS):
    g = long[(long.method == "zero_shot") & (long.trait == t)]
    ax.hist(g[g.condition == conds[0]].true, bins=bins, color=BASE, alpha=0.45, label="Ground truth")
    for c in show:
        ax.hist(g[g.condition == c].pred, bins=bins, histtype="step", lw=1.8, color=color(c), label=NAMES[c])
    ax.set(title=TRAIT_NAMES[t], xlabel="Score (1–5)")
axes[0].set_ylabel("Participants")
axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
finish(fig, "fig_client_distributions")

# %%
#@title Client 7 · Chart and table: competencies (H2b, test)
d = h2b_saved[h2b_saved.condition.isin(conds + ["demographics"])]
cmp_order = [c for c in COMP_NAMES if c in set(d.competency)]
fig, ax = plt.subplots(figsize=(11, 3.6))
cs = conds + ["demographics"]
w = 0.8 / len(cs)
for i, c in enumerate(cs):
    r_ = d[d.condition == c].set_index("competency").r.reindex(cmp_order)
    ax.bar(np.arange(len(cmp_order)) + (i - len(cs) / 2 + 0.5) * w, r_, width=w * 0.92, color=color(c) if c != "demographics" else BASE,
           alpha=1.0 if c in ("T", "V16", "TV16", "demographics") else 0.55, label=NAMES[c])
ax.set_xticks(range(len(cmp_order)), [COMP_NAMES[c] for c in cmp_order])
ax.set_ylabel("Correlation with recruiter rating (r, test)")
ax.axhline(0, color=INK2, lw=0.8)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.set_title("H2b: predicting recruiter competency ratings from the model's representation of all four answers")
finish(fig, "fig_client_competencies")
t4 = d.assign(Input=d.condition.map(NAMES), Competency=d.competency.map(COMP_NAMES)).pivot(index="Input", columns="Competency", values="r")
t4 = t4.reindex([NAMES[c] for c in cs])[[COMP_NAMES[c] for c in cmp_order]].round(2)
t4.to_csv(f"{OUT}/table4_competencies.csv")
print(t4.to_string())
print("saved:", sorted(os.listdir(OUT)))
