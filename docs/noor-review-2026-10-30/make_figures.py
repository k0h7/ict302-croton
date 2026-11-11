"""Figures for the 30 Oct review report, drawn from the final aggregate results (eval/task2_method3.csv, eval/task3/*.csv).

Values are copied from those CSVs (Colab run of 27–28 Oct); no participant-level data is used.
Run:  uv run --with numpy,matplotlib python docs/noor-review-2026-10-30/make_figures.py
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY = "#2c4c9c", "#8a93a3"

# Figure 1: methodology
fig, ax = plt.subplots(figsize=(12.5, 2.8))
ax.set_xlim(0, 102.5); ax.set_ylim(0, 30); ax.axis("off")
boxes = [("Interview videos", "646 participants × 6 answers\n(q1–q2 generic, q3–q6 HEXACO)\nvideo frames only"),
         ("Frame sampling", "8 evenly spaced frames\nper video\n(31,008 frames)"),
         ("Qwen3-VL-4B", "one frame per prompt\nfixed JSON, 6 labels\n+ not_observable"),
         ("Features (code)", "share of frames per label\n+ change between frames\nmean over 6 videos → 13"),
         ("Analysis", "H1: Ridge → X, C\nvs mean and direct scores\nH2: correlations, FDR")]
w, gap = 18.0, 2.5
for i, (title, body) in enumerate(boxes):
    x = 1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 3), w, 24, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#eef2fa" if i != 2 else "#dfe7f7",
                                ec=BLUE, lw=1))
    ax.text(x + w / 2, 22.5, title, ha="center", va="center", fontsize=9.5, weight="bold", color="#1b2230")
    ax.text(x + w / 2, 12, body, ha="center", va="center", fontsize=7.6, color="#1b2230", linespacing=1.45)
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x + w + gap - 0.4, 15), xytext=(x + w + 0.6, 15), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
fig.savefig(OUT / "fig1_pipeline.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# Figure 2: H1 forest plot (Testing n = 130, r with 95% bootstrap CI)
rows = [("Direct score, 8 frames", (.231, .022, .418), (.351, .198, .502), False),
        ("Direct score, 16 frames", (.325, .119, .495), (.398, .264, .530), False),
        ("Direct score, 32 frames", (.338, .137, .513), (.402, .251, .537), False),
        ("Features → Ridge, 6 videos", (.199, -.020, .400), (.168, .026, .354), True),
        ("Features → Ridge, q3–q6", (.153, -.065, .345), (.171, .036, .332), True)]
fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
for k, (ax, trait) in enumerate(zip(axes, ["Extraversion (X)", "Conscientiousness (C)"])):
    for i, (name, x, c, ours) in enumerate(rows):
        r, lo, hi = (x, c)[k]
        y = len(rows) - 1 - i
        col = BLUE if ours else GREY
        ax.plot([lo, hi], [y, y], color=col, lw=2)
        ax.plot(r, y, "o", color=col, ms=6)
        ax.text(hi + .015, y, f"{r:.2f}".replace("0.", "."), va="center", fontsize=8, color="#1b2230")
    ax.axvline(0, color="#555", ls="--", lw=.8)
    ax.set_xlim(-.15, .65)
    ax.set_title(f"Observer {trait}", fontsize=9.5)
    ax.set_xlabel("Pearson r with observer rating (95% CI)")
    ax.grid(axis="x", color="#e3e6eb", lw=.6)
axes[0].set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
fig.tight_layout()
fig.savefig(OUT / "fig2_h1_forest.png", dpi=220)
plt.close(fig)

COMP = ["Integrity", "Collegiality", "Social\nversatility", "Development\norientation", "Interview\nperformance"]

def heatmap(names, cells, vmax, title, fname):
    r = np.array([[float(c.rstrip("*")) for c in row] for row in cells])
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(names) + 1.4))
    im = ax.imshow(r, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            ax.text(j, i, c.replace("0.", "."), ha="center", va="center", fontsize=8,
                    color="white" if abs(r[i, j]) > .6 * vmax else "#1b2230", weight="bold" if c.endswith("*") else "normal")
    ax.set_xticks(range(5), COMP, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=220)
    plt.close(fig)

# Figure 3: T3a HEXACO labels ↔ competencies (Pearson r)
t3a = {"H observer (p)": ".37* .21* .17* .18* .22*", "X observer (p)": ".17* .38* .32* .29* .40*",
       "A observer (p)": ".18* .32* .41* .25* .31*", "C observer (p)": ".26* .20* .19* .42* .30*",
       "H observer (g)": ".31* .28* .20* .17* .21*", "E observer (g)": ".06 .18* .07 -.00 .09*",
       "X observer (g)": ".18* .30* .35* .26* .38*", "A observer (g)": ".12* .31* .29* .10* .24*",
       "C observer (g)": ".29* .26* .23* .40* .33*", "O observer (g)": ".11* .10* .16* .15* .19*",
       "H self": ".09* -.02 -.01 -.04 -.03", "E self": ".03 .13* .07 -.02 .04", "X self": ".11* .25* .22* .21* .26*",
       "A self": ".04 .11* .15* .09* .10*", "C self": ".11* .05 .06 .17* .11*", "O self": ".07 .13* .12* .11* .10*"}
heatmap(list(t3a), [[c.replace(".", "0.", 1) if not c.startswith("-") else c.replace("-.", "-0.") for c in v.split()] for v in t3a.values()],
        .45, "HEXACO labels vs competency ratings (Pearson r, n = 643–644; bold * = FDR q < .05)", "fig3_t3a_hexaco.png")

# Figure 4: T3b behaviour features ↔ competencies (Spearman ρ)
t3b = {"Smile": ".04 .07 .09 .06 .08", "Gaze at camera": ".06 .01 .02 .05 .02", "Gaze down": "-.14* -.07 -.11* -.14* -.12*",
       "Gaze side": "-.10* .00 -.01 -.00 .01", "Gaze up": ".02 -.01 -.01 -.01 -.00", "Head frontal": ".15* .06 .07 .11* .08",
       "Head down": "-.14* -.08 -.08 -.14* -.12*", "Head tilted": "-.05 -.02 -.04 -.04 -.04", "Hands visible": "-.10* -.08 -.09 -.11* -.09",
       "Gesture": "-.08 -.05 -.08 -.09 -.06", "Self-touch": "-.13* -.09 -.11* -.16* -.12*", "Gaze change": "-.05 -.01 -.02 -.05 -.02",
       "Head change": "-.15* -.06 -.07 -.11* -.08"}
heatmap(list(t3b), [[c.replace(".", "0.", 1) if not c.startswith("-") else c.replace("-.", "-0.") for c in v.split()] for v in t3b.values()],
        .2, "Behaviour features vs competency ratings (Spearman ρ, n = 644; bold * = FDR q < .05)", "fig4_t3b_features.png")

# Figure 5: T3d prediction of competencies on Testing (r with 95% CI)
sets = {"Behaviour features": [(.17, .05, .28), (.19, -.04, .40), (.32, .14, .47), (.29, .12, .44), (.32, .15, .47)],
        "Observer HEXACO": [(.35, .22, .49), (.45, .28, .59), (.46, .28, .60), (.49, .35, .62), (.47, .32, .59)],
        "HEXACO + features": [(.36, .24, .49), (.45, .28, .59), (.51, .36, .65), (.50, .38, .62), (.52, .39, .64)]}
fig, ax = plt.subplots(figsize=(8.5, 3))
cols = [BLUE, GREY, "#5b8a72"]
for k, (name, vals) in enumerate(sets.items()):
    x = np.arange(5) + (k - 1) * .26
    r = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    ax.bar(x, r, .24, color=cols[k], label=name)
    ax.errorbar(x, r, yerr=err, fmt="none", ecolor="#333", lw=.8, capsize=2)
ax.set_xticks(range(5), COMP, fontsize=8)
ax.set_ylabel("Pearson r on Testing (n = 130)")
ax.axhline(0, color="#555", lw=.8)
ax.set_ylim(-.1, .75)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
ax.grid(axis="y", color="#e3e6eb", lw=.6)
fig.tight_layout()
fig.savefig(OUT / "fig5_t3d_prediction.png", dpi=220)
plt.close(fig)
print("figures:", sorted(p.name for p in OUT.iterdir()))
