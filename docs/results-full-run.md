# Full run results (2026-10-18)

Run: Colab Pro, Tesla T4, Murdoch account Drive (`MyDrive/ICT302`). Qwen3-VL-4B-Instruct @ `ebb281e`, fp16, prompt p1, zero-shot (no fine-tuning).
Data: AVI-Personality @ `5842a024`, 646 participants (Training 452 / Validation 64 / Testing 130), q3–q6 → 2,584 responses.

These are aggregates only. Interpretation is **proposed** and must be agreed with Dr Mosanya (decision rules in the runbook are still proposed). Wording: "statistically associated with", never "reveals personality".

## Pipeline completion
| Step | Result | Time (T4) |
|---|---|---|
| Download | 2,584 videos | 5 min |
| Frames (32 per video, 448 px) | 2,584 ok; all 640×480; duration 30–189 s (median 70) | 3.1 h (CPU) |
| Whisper large-v3-turbo | 2,584 ok, 0 empty; 40 / 163 / 502 words (min / median / max) | 1.8 h |
| Qwen, 7 conditions | 18,088 passes, all `ok`, 0 NaN | 13.3 h incl. profiles |
| Profiles (TV16, Testing only) | 520, 100 % valid JSON, median 13 s | (included above) |

Median seconds per pass: T 0.24, V8 0.81, V16 1.87, V32 4.51, TV8 1.02, TV16 2.11, TV32 5.16. Mean predicted score: V ≈ 3.4, T 3.75, TV ≈ 4.0 (the model rates high when it has a transcript).

## H1: visual cues → selected HEXACO (test split, n = 130 participants)
Pearson r, Benjamini–Hochberg q in brackets. Labels: `observer_p` = `p_{t}_observer`, `observer_g` = `g_{t}_observer`, `self` = `{t}_self` (see `dataset.md`).

**Video only (V8 / V16 / V32), zero-shot, observer_p:**
- C: r = .35–.40, q < .001
- H: r = .33–.37, q < .001
- X: r = .23–.34, q ≤ .009
- A: r = .10–.14, not significant

**Video only, ridge on embeddings (train on Training+Validation), observer_p:** C .28–.31, H .24–.27, X .22–.28 (all q < .02), A ns. Test R² = .04–.09, versus mean baseline 0 and demographics baseline .01–.05.

**observer_g:** V zero-shot A .20–.26, C .26–.28, X .24–.36 (q < .05), H ns. **Self-report:** weak. V zero-shot is ns except X-V16 (.21). V ridge C .20–.25 (q < .05).

**Modality comparison (observer_p, zero-shot test):** T: A .51, C .68, H .39, X .67. TV8/16/32 are almost identical to T (C .70, X .67). Adding frames to the transcript does not change the zero-shot score. With ridge, TV is lower than T (TV16 C .43 vs T .70): visual tokens dilute the embedding.

**Proposed reading:** H1 is **partly supported**. Video-only input is statistically associated with observer-rated C, H and X above both baselines, but not A, and only weakly with self-reports. Most of the predictive signal comes from the transcript.

## H2: HEXACO / video ↔ competencies
**H2a (labels only, n = 643–644):** 65 / 80 HEXACO × competency pairs are significant after FDR. Strongest pairs: p_C_observer–dev_orient .42, p_A_observer–Soc_vers .41, p_X_observer–hireability .40, g_C_observer–dev_orient .40, p_H_observer–Integrity .37. Self-report is weaker (max X_self–hireability .26). Caveat: observers and recruiters rated the same videos (shared method).

**H2b (participant embedding = mean of q3–q6 → competencies, ridge, test n = 130):**
| Condition | r range over 5 competencies | R² |
|---|---|---|
| T | .50–.61 | .25–.37 |
| TV8 | .33–.42 | .09–.18 |
| TV16 | .25–.34 | .06–.11 |
| V8 / V16 / V32 | .20–.28 | .03–.08 |
| Demographics baseline | .17–.26 | .02–.06 |

All model conditions are q < .05. **Proposed reading:** H2 is **supported**. HEXACO labels relate to competencies, and model representations predict competencies. Video-only representations are only at about the level of the demographics baseline, while transcript-based ones are clearly above it.

## Files (Murdoch Drive, `MyDrive/ICT302/`)
`data/responses.csv`, `data/frames/*.zip`, `data/transcripts.jsonl`, `results/predictions.csv`, `results/experiments.csv`, `results/emb/<exp>/*.npy`, `results/profiles.jsonl`, `eval/h1_metrics.csv`, `eval/h2a_correlations.csv`, `eval/h2b_metrics.csv`, `eval/participant_level.csv`, `eval/predictions_with_labels.csv`, `eval/fig_h1_zero_shot.png`, `eval/fig_h1_ridge.png`, `eval/fig_h2a_heatmap.png`, `eval/fig_scatter_TV16.png`, `logs/env_*.txt`.

## Caveats for the write-up
- Single prompt (p1), single model, zero-shot. No prompt or model sensitivity check.
- Test split n = 130. Permutation p uses 5,000 resamples (smallest p ≈ .0002).
- Observer labels and competencies come from raters who watched the same videos, so shared method variance inflates H2a and the observer-based H1.
- The model's scores skew high (mean ≈ 4 with a transcript).
- qwen-vl-utils frame timestamps run about half a segment early (see log, 2026-10-07).
