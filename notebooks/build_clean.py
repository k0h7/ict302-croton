"""Build the clean walkthrough notebook `Croton_Pipeline_Walkthrough.ipynb` from `08_full_pipeline.ipynb`.

The walkthrough is for reading and presenting the code. It keeps every code cell that produced a reported result, verbatim
(only some `#@title` lines are reworded), drops development-only cells (pilot runs, the superseded manual-check sheet, the
superseded T3e table), and replaces the notes with a short explanation and the key result of each part.

Run `python notebooks/build.py` first (it writes 08_full_pipeline.ipynb), then `python notebooks/build_clean.py`.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).parent
full = json.loads((HERE / "08_full_pipeline.ipynb").read_text(encoding="utf-8"))["cells"]


_cursor = [-1]


def code(title_prefix, new_title=None):
    """The next code cell of the full notebook (after the previously taken one) whose title starts with `title_prefix`.
    Searching forward keeps the original order and tells apart the per-part `Settings` cells."""
    i = next(i for i, c in enumerate(full) if i > _cursor[0] and c["cell_type"] == "code"
             and c["source"].startswith(f"#@title {title_prefix}"))
    _cursor[0] = i
    src = full[i]["source"]
    if new_title:
        src = f"#@title {new_title}\n" + src.split("\n", 1)[1]
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def part(letter, title, what, inputs, outputs, runtime, result):
    return md(f"""
---
## Part {letter}. {title}

{what}

| | |
|---|---|
| **Input** | {inputs} |
| **Output** (Drive `ICT302/`) | {outputs} |
| **Compute** | {runtime} |
| **Key result** | {result} |
""")


cells = [
    md("""
# Visual Behaviour in Video Interviews: full pipeline

**ICT302 Team Croton, Murdoch University Dubai.** Client: Dr Magdalena Mosanya (Psychology). Supervisor: Dr Noor Alkhateeb (IT).

Can a vision-language model, used zero-shot and constrained to describe what it can see, find visible behaviour in asynchronous
video interviews that is statistically associated with HEXACO personality ratings and recruiter-rated job competencies?

- **Data:** AVI-Personality, 646 candidates × 6 answers = 3,876 videos. Official split: Training 452 / Validation 64 / Testing 130.
- **Model:** Qwen3-VL-4B-Instruct (open weights, revision `ebb281e`), zero-shot, on a single Google Colab T4 GPU.
- **Stage 1:** the model rates a trait directly (1–5) from the transcript, from video frames, or from both.
- **Stage 2:** the model labels six visible behaviours frame by frame; 13 behaviour features are computed in code.

### Why the cells have no outputs
This copy is shown **without outputs on purpose**:
1. **Data terms.** AVI-Personality is gated (academic, non-commercial use). Outputs would contain frames, transcripts or
   per-participant rows, which must not be shared. The code only ever prints aggregates.
2. **Compute.** The GPU parts take about 24 hours on a T4 (Part B ~13 h, Part D ~11 h) and need an approved Hugging Face access token.
3. **The results are already saved.** The final aggregate tables are in the repository under `eval/` (`h1_final.csv`,
   `task3/`, `feature_validation.csv`), and every number in the report and the presentation comes from them.

To reproduce the tables without the GPU, run Part D *Settings* and *Setup*, the `features_lib.py` cell, then Parts E, F and G.
The cells are identical to `08_full_pipeline.ipynb`, which also keeps the development cells (pilot runs, earlier checks).

### Contents
| Part | Step | Hypothesis | Compute |
|---|---|---|---|
| A | Data preparation: download, frames, transcripts | | CPU + T4 |
| B | Stage 1: direct trait ratings (7 input conditions) | H1a | T4 ~13 h |
| C | Evaluation of the direct ratings | H1a, H2a | CPU |
| D | Stage 2: frame-by-frame behaviour labels | | T4 ~11 h |
| E | 13 behaviour features → Extraversion and Conscientiousness | H1b | CPU ~1 min |
| F | Personality and behaviour ↔ competencies | H2a, H2b, H2c | CPU ~1 min |
| G | Calibration of the direct ratings; final H1 table | H1 | CPU ~1 min |
| H | Validation of the behaviour labels against two human annotators | | CPU |

**Data rules:** raw videos are downloaded only to the temporary Colab machine and never copied to Drive or sent to any external
service. Frames and transcripts stay on the team's private university Drive. Results are statistical associations, not evidence
that a model "reveals" personality.

Fixed versions: dataset revision `5842a02`, model revision `ebb281e`, `transformers` 5.18.0, `qwen-vl-utils` 0.0.14, seed 0.
"""),

    part("A", "Data preparation",
         "Downloads the four trait-targeted answers (q3 → Honesty-Humility, q4 → Extraversion, q5 → Agreeableness, "
         "q6 → Conscientiousness) of every candidate, extracts 32 evenly spaced frames per video and transcribes the speech with "
         "Whisper large-v3-turbo (the dataset ships no transcripts). Every step is resumable.",
         "AVI-Personality on Hugging Face (gated)",
         "`data/responses.csv`, `data/frames/`, `data/transcripts.jsonl`",
         "CPU ~3.5 h (frames) + T4 ~2 h (Whisper)",
         "2,584 videos (646 × 4), 30–189 s long, all transcribed"),
    code("Settings"),
    code("Setup: mount Drive (click the Google sign-in popup), HF token"),
    code("Select participants and download"),
    code("Metadata + frames"),
    code("Transcripts with Whisper"),

    part("B", "Stage 1: direct trait ratings",
         "The same prompt asks the model to rate the trait that each question targets on a 1–5 scale. Only the input changes: "
         "transcript only (`T`), 8 / 16 / 32 frames only (`V8`, `V16`, `V32`), or frames and transcript together "
         "(`TV8`, `TV16`, `TV32`). The score is the probability-weighted mean of the answer tokens 1–5. No fine-tuning.",
         "frames and transcripts from Part A",
         "`results/predictions.csv`, `results/emb/`",
         "T4 ~13 h, 18,088 model passes",
         "all 18,088 passes valid"),
    code("Settings"),
    code("Setup: mount Drive, install qwen-vl-utils, load the model"),
    code("Prompts (p1)"),
    code("Run (resumable)"),

    part("C", "Evaluation of the direct ratings (H1a, H2a)",
         "Compares the zero-shot ratings with the observer-rated trait of the same question on the 130 Testing candidates, "
         "against a mean and a demographics baseline. Also correlates the HEXACO ratings with the five competencies (H2a).",
         "Part B predictions, labels from Hugging Face",
         "`eval/h1_metrics.csv`, `eval/h2a_correlations.csv`, `eval/participant_level.csv`",
         "CPU, minutes",
         "Testing r: transcript .39–.68 (all four traits); video only H .33–.37, X .23–.34, C .35–.40, A n.s."),
    code("Settings"),
    code("Metric functions"),
    code("Load predictions, embeddings and labels"),
    code("H1: zero-shot, ridge and baselines"),
    code("H2a: HEXACO labels"),
    code("H2b: participant embedding"),
    code("Participant-level and response-level tables"),
    code("Charts"),

    part("D", "Stage 2: frame-by-frame behaviour labels",
         "All six videos of every candidate, video only. Each of 8 evenly spaced frames is shown to the model **on its own**, "
         "and the model fills a fixed JSON form: smiling, gaze direction, head position, hands visible, gesturing, self-touch. "
         "Every label can be `not_observable`; the prompt forbids inferring emotions or personality and judging appearance. "
         "One frame per prompt because, in the pilot, questions about a whole video gave the same answer for almost every video. "
         "`features_lib.py` holds the prompt and the feature code; the two jobs run in the background and resume after a disconnect.",
         "frames from Part A, plus q1–q2 frames made here",
         "`results/features_raw.jsonl`, `data/behaviour_features.csv`",
         "T4 ~11 h",
         "31,008 frames labelled (3,876 videos × 8)"),
    code("Settings"),
    code("Setup: mount Drive (click the Google sign-in popup), install, labels"),
    code("features_lib.py", "features_lib.py: label schema, prompt f4, parser and feature aggregation"),
    code("q12_frames.py"),
    code("features_run.py"),
    code("Start the q1–q2 frame job"),
    code("FULL RUN in the background", "Labelling run in the background: all 646 participants, q3–q6 first, then q1–q2"),
    code("Status (safe to re-run"),
    code("Aggregate → Deliverable 1 CSVs",
         "Aggregate per-frame labels into video and participant features (Drive only, not printed)"),

    part("E", "Behaviour features → Extraversion and Conscientiousness (H1b)",
         "13 features per candidate (share of frames per label, gaze and head change rates), averaged over the six videos. "
         "StandardScaler + Ridge; alpha chosen on Validation, refit on Training + Validation, scored once on Testing (n = 130), "
         "with 95% bootstrap confidence intervals. The same cell gives the Spearman correlations of the features with the competencies.",
         "Part D labels, Part C participant table",
         "`data/participant_features_with_labels.csv`, `eval/task2_method3.csv`",
         "CPU ~1 min",
         "observer X r = .20, C r = .17, R² ≈ 0 (no better than the mean); self-reports no signal"),
    code("Aggregate + Ridge", "Behaviour features → Ridge for X and C, and features ↔ competencies"),
    code("Sensitivity: alpha by 5-fold CV",
         "Robustness check: alpha by 5-fold CV on Training + Validation instead of the Validation split"),
    code("Deliverable 1", "Save participant features with labels (Drive only, not printed)"),

    part("F", "Personality and behaviour ↔ competencies (H2)",
         "T3a: observer and self-rated HEXACO ↔ the five recruiter-rated competencies (Pearson, FDR). "
         "T3b: behaviour features ↔ competencies (Spearman, FDR). T3c: T3b controlling for observer-rated H, X, A, C. "
         "T3d: prediction on Testing. T3f: do behaviour features add to observer HEXACO? (ΔR², paired bootstrap, Holm over five competencies).",
         "`data/participant_features_with_labels.csv` (Part E)",
         "`eval/task3/` (CSV, LaTeX, heatmaps)",
         "CPU ~1 min",
         "T3a 65/80 pairs significant, r up to .42; T3b 18/65; T3c 11/65; T3f ΔR² .057 (interview performance) and "
         ".054 (social versatility), not significant after Holm"),
    code("Task 3: tables T3a–T3d", "H2: tables T3a–T3d, LaTeX tables and heatmaps → eval/task3/"),
    code("T3f", "H2c: incremental prediction, behaviour features beyond observer HEXACO → eval/task3/t3f_incremental_final.*"),

    part("G", "Calibration of the direct ratings; final H1 table",
         "Raw direct ratings were on the wrong scale (negative R²). Candidate calibrations are fitted on Training only, the best "
         "one is chosen on Validation, and it is scored once on Testing. This is reported as a follow-up analysis.",
         "Part C participant table, Part E features",
         "`eval/h1_final.csv`",
         "CPU ~1 min",
         "observer X: MAE .384 vs .416 (mean), R² .10; observer C: MAE .344 vs .368, R² .08; self-reports R² ≤ .02"),
    code("Final H1 table", "Final H1 table: mean / direct / calibrated direct / behaviour Ridge × X, C × observer, self"),

    part("H", "Validation of the behaviour labels",
         "144 frames from 144 different candidates, balanced over the six questions, were labelled independently by two team "
         "members (Mahsa Mohammad Ahrari and Sackaria Joby) with the same definitions as the prompt and without seeing the "
         "model's answers. Agreement: Cohen's κ, % agreement, F1 and the share of `not_observable`, with bootstrap CIs. "
         "**Do not re-run the sampling cell**: it would overwrite the annotation workbooks. The agreement cell is standalone.",
         "Part D labels and frames, the two returned workbooks",
         "`eval/feature_validation.csv`",
         "CPU, minutes",
         "human–human κ .50–.99 (with the hand rule); model vs consensus κ .37–.64; F1 hands .97, smiling .96, "
         "self-touch .96, gesturing .88, gaze .67, head .49"),
    code("Settings"),
    code("Sample 144 frames", "Sample 144 frames and write the two annotation workbooks (already done; do not re-run)"),
    code("Agreement analysis"),

    md("""
---
## Summary of the hypotheses

| Hypothesis | Result | Verdict |
|---|---|---|
| H1a: video ratings beat demographics | video r = .33–.40 for H and C, .23–.34 for X; A n.s. | Supported (not A) |
| H1b: behaviour features predict X and C | X r = .20, C r = .17; no gain over the mean | Partly supported |
| H2a: HEXACO ↔ competencies | 65 of 80 pairs significant, r up to .42 | Supported |
| H2b: behaviour features ↔ competencies | 18 of 65 pairs, all small; prediction r = .17–.32 | Supported, small |
| H2c: behaviour adds value beyond personality | ΔR² ≈ .05, not significant after Holm | Not supported |

The model can describe what candidates do on camera, but this visible behaviour says little about who they are.
"""),
]

# Settings is used by several parts; make sure each part got its own cell, in order.
nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 0}
out = HERE / "Croton_Pipeline_Walkthrough.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{out.name}: {len(cells)} cells ({sum(c['cell_type'] == 'code' for c in cells)} code)")
