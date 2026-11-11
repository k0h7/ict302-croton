# Pipeline: answers for the report (pilot of 7 Oct 2026)

These figures come from the pilot run on Google Colab (Tesla T4): 5 participants (3 Training, 2 Testing), 20 videos (q3–q6), 7 input conditions, structured profiles for TV16.
The pilot only checks the pipeline. **Its scores are not results** (n = 5). The H2a correlations are the exception: they use the label CSVs only, n ≈ 644.
IDs in the examples are masked. Do not put real participant IDs, transcript text or label values in the report.

---

## 1. Drive folder structure and the files the code creates

```
MyDrive/ICT302/
├── data/                                   ← 01_prepare
│   ├── responses.csv                       one row per video: duration, fps, resolution, audio, frames status
│   ├── transcripts.jsonl                   one Whisper transcript per video
│   └── frames/<participant_id>_q<n>.zip    32 JPEG frames per video (448 px long side, ~0.7 MB)
├── results/                                ← 02_vlm
│   ├── experiments.csv                     one row per run × condition: configuration, prompt, model, versions
│   ├── predictions.csv                     one row per response × condition: probabilities, score, status
│   ├── profiles.jsonl                      structured behaviour profile per response (TV16, Testing split only)
│   └── emb/<experiment_id>/<response_id>.npy   embedding: 2,560 values, float16
├── eval/                                   ← 03_evaluate
│   ├── h1_metrics.csv                      zero-shot, ridge and baseline metrics per condition × trait × label source
│   ├── h2a_correlations.csv                HEXACO labels × competencies (r, p, FDR q)
│   ├── h2b_metrics.csv                     embeddings → competencies (ridge)
│   ├── predictions_with_labels.csv         response-level predictions joined with the labels
│   ├── participant_level.csv               one row per participant: all scores + labels
│   └── fig_h1_zero_shot.png, fig_h1_ridge.png, fig_scatter_TV16.png, fig_h2a_heatmap.png
├── logs/env_01_<time>.txt, env_02_<time>.txt   nvidia-smi + pip freeze for every run
└── archive/pilot1_nested_vision/           first pilot run, kept for the record (before the prompt-format fix)
```

- Raw videos are downloaded only to the temporary Colab VM (`/content/avi`), never to Drive (dataset User Agreement).
- Size: the pilot uses 16 MB. The full run is estimated at ~2 GB: frames ~1.8 GB, embeddings ~90 MB.
- `fig_h1_*.png` need the full run: with 2 test participants in the pilot, test r cannot be computed. `fig_h2a_heatmap.png` already uses the real labels.
- **Screenshot:** drive.google.com → My Drive → ICT302, with the `data`, `results` and `eval` folders open.

## 2. One example row from each output file

### `data/responses.csv` (one row per video)

| response_id | participant_id | split | question | target | video | duration_s | fps | width | height | has_audio | size_mb | n_frames | frames_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `<pid>_q3` | `<pid>` | Training | 3 | H | `Training/<pid>_q3_personality.mp4` | 98.52 | 30 | 640 | 480 | True | 6.22 | 32 | ok |

- **target:** the trait the question activates (q3→H, q4→X, q5→A, q6→C).
- **frames_status:** ok, or the reason extraction failed.

### `data/transcripts.jsonl` (one record per video)

`{"response_id": "<pid>_q3", "text": "<246 words>", "source": "openai/whisper-large-v3-turbo", "status": "ok", "seconds": 6.24}`

- **status:** ok / no_audio / error.
- **seconds:** transcription time.

### `results/experiments.csv` (one row per run × condition: the ERD's *Experiment* entity)

Columns:
- experiment_id, condition, modality, n_frames
- prompt_id, prompt_template, profile, profile_template
- model, model_revision, dtype, gpu, python, torch, transformers, qwen_vl_utils
- n_responses, run_started

Example values:
- `TV16_p1_Qwen3-VL-4B-Instruct` · TV16 · TV · 16 · p1
- (prompt text) · True · (profile prompt text)
- Qwen/Qwen3-VL-4B-Instruct · `ebb281e…` · float16 · Tesla T4 · 3.13.15 · 2.11.0+cu130 · 5.18.0 · 0.0.14
- 20 · 20261007-…

### `results/predictions.csv` (one row per response × condition: the ERD's *ExperimentInput* and *ModelPrediction*)

| Column | Meaning | Example (TV16) |
|---|---|---|
| experiment_id | condition + prompt + model | `TV16_p1_Qwen3-VL-4B-Instruct` |
| participant_id, response_id | masked IDs | `<pid>`, `<pid>_q3` |
| split, question, target | official split, question number, trait rated | Training, 3, H |
| modality, n_frames | T / V / TV; frames shown to the model | TV, 16 |
| transcript_source | which ASR produced the transcript (empty for V) | openai/whisper-large-v3-turbo |
| model, model_revision, prompt_id | exact model commit and prompt version | Qwen/Qwen3-VL-4B-Instruct, `ebb281e…`, p1 |
| p1 … p5 | the model's probability for each answer "1"…"5" (renormalised over the five) | ≈0, ≈0, .0034, .2559, .7406 |
| predicted_score | expected value Σ k·p_k, a continuous 1–5 score | 4.737 |
| confidence | the largest of p1…p5 | .741 |
| n_input_tokens | prompt length incl. vision tokens | 1,599 |
| status | ok / error message (errors are retried on resume) | ok |
| seconds, timestamp | time for this forward pass; when it ran | ~2 s (median for TV16), 2026-10-07 … |

There is no ground truth in this file on purpose. Labels are joined only in `03_evaluate`, so no label can leak into the model step.

### `results/profiles.jsonl` (TV16 only)

`{"experiment_id": "TV16_p1_…", "participant_id": "<pid>", "response_id": "<pid>_q3", "target": "H", "profile": "<JSON text, ~105 words>", "json_ok": true, "seconds": 12.8, "timestamp": "…"}`

The profile is JSON with the keys `nonverbal`, `verbal` and `trait_cues`. All 20 of 20 pilot profiles were valid JSON.

### `results/emb/<experiment_id>/<response_id>.npy`

A vector of 2,560 float16 values: the mean of the model's last hidden layer over all input tokens. The ridge models in `03_evaluate` use it.

### `eval/h1_metrics.csv`

Columns: analysis (zero_shot / ridge / baseline), condition, experiment_id, trait, label (observer_p / self / observer_g), eval_set (test / all), n, mae, r, p_perm, rho, r2, r_partial.

- **r:** Pearson r between model and label.
- **p_perm:** permutation-test p-value.
- **rho:** Spearman.
- **mae:** mean absolute error on the 1–5 scale.
- **r2:** R² against the training-mean predictor.
- **r_partial:** r after controlling for demographics.

### `eval/h2a_correlations.csv`

Columns: hexaco, competency, n, r, p, q_fdr.

Example: `p_C_observer`, `mean_rating_dev_orient`, n ≈ 644, r = .423, q < .05.

`q_fdr` is the p-value after Benjamini–Hochberg correction over all 80 pairs.

### `eval/h2b_metrics.csv`

The same metric columns as h1, per condition × competency. It is empty in the pilot, because it needs ≥ 20 training participants.

### `eval/predictions_with_labels.csv` and `eval/participant_level.csv`

- `predictions_with_labels.csv`: the predictions columns, plus the HEXACO and competency label columns, plus `label_observer_p` / `label_self` / `label_observer_g` (the label of the rated trait).
- `participant_level.csv`: one row per participant, with one `condition:trait` score column per condition and trait (28), the split, and the label columns.

These files hold the ground truth and the evaluation result for each assessment, as the R&A's *result storage* requirement asks.

## 3. Notebook screenshots to take (Colab)

1. **Settings cell (form view):** the `02_vlm` Settings form (conditions, profile condition, prompt, model, participant limit). Optionally also the `01_prepare` form (pilot/all, frames, Whisper model).
2. **A run:**
   - the output of the `02_vlm` Run cell: progress lines and a summary table per condition (n, ok, seconds, tokens, score mean/sd);
   - the `01_prepare` metadata cell output (durations, resolution, audio).
3. **Outputs:**
   - the `03_evaluate` self-check line;
   - the H2a correlation table (real labels, n ≈ 644). Pilot H1 values are not meaningful.
4. **Charts:**
   - `eval/fig_h2a_heatmap.png`: the meaningful chart now, from real labels;
   - `eval/fig_scatter_TV16.png`: the pilot, 5 participants only; label it as a pilot;
   - `fig_h1_zero_shot.png` / `fig_h1_ridge.png`: only after the full run.

Do not screenshot anything that shows transcript or profile text, and blur participant IDs.

## 4. Exact prompt and an example model answer

**Score prompt `p1`** (TV16 shown; the model's chat template adds the `<|im_start|>` lines):

```
<|im_start|>user
<3.1 seconds><|vision_start|>[140 video tokens]<|vision_end|><15.4 seconds><|vision_start|>[140 video tokens]<|vision_end|> … (8 blocks, 2 frames each) …
This is a candidate's answer in an asynchronous video job interview. The question was about a decision that affected their status or income.

Transcript of the answer (automatic speech recognition):
"""<transcript>"""

Rate the candidate's Honesty-Humility (sincerity, fairness, greed avoidance and modesty: being genuine rather than manipulative and not seeking special status or privileges) as shown in this answer, on a scale from 1 (very low) to 5 (very high). Judge only observable behaviour and what the candidate says, not appearance. Answer with a single digit.<|im_end|>
<|im_start|>assistant
```

- **T:** the same prompt without the video blocks.
- **V:** the same prompt without the transcript block.
- **Other questions:** the trait name and description, and the question topic, change with the question:
  - q4: X, "joining a new team"
  - q5: A, "a time when someone annoyed them"
  - q6: C, "a time when their work or workspace was disorganised"

  The topics are short paraphrases of the interview questions.
- **No text is generated for the score.** We read the model's next-token probabilities for "1"–"5" in a single forward pass.

**Example answer** (one masked Training participant, q3, trait H):

| Condition | p3 | p4 | p5 | Score | Confidence | Input tokens |
|---|---|---|---|---|---|---|
| T | .010 | .973 | .017 | 4.01 | .97 | 408 |
| V8 | .073 | .370 | .556 | 4.48 | .56 | 707 |
| V16 | .042 | .327 | .631 | 4.59 | .63 | 1,303 |
| V32 | .040 | .302 | .659 | 4.62 | .66 | 2,494 |
| TV8 | .003 | .256 | .741 | 4.74 | .74 | 1,003 |
| TV16 | .003 | .256 | .741 | 4.74 | .74 | 1,599 |
| TV32 | .004 | .256 | .741 | 4.74 | .74 | 2,790 |

p1 and p2 are ≈ 0 in every condition.

**Profile prompt** (TV16 only; it uses the same intro and transcript, then):

> Write a short structured profile of the observable behaviour in this answer as JSON with exactly these keys: "nonverbal" (facial expressions, gaze, posture, gestures, energy), "verbal" (main content and style of the answer), "trait_cues" (cues relevant to Honesty-Humility). One or two sentences per key. Describe behaviour only; do not guess identity, age, ethnicity or other attributes from appearance.

- Pilot answers were valid JSON 20 of 20 times, with a median of ~100 words.
- For a report example: open `results/profiles.jsonl` yourselves, pick one, and remove anything personal from the "verbal" part before quoting it.

## 5. GPU, time per video, versions

**GPU:** NVIDIA Tesla T4, 15 GB, driver 580.82.07, CUDA 13.0. The model runs in float16 and uses 8.9 GB. Peak GPU memory was 13.4 GB.

**Time per video (T4, medians):**

| Step | Time |
|---|---|
| Download from Hugging Face | 9 s for 20 videos |
| Frame extraction, 32 frames (CPU) | 4.9 s |
| Whisper large-v3-turbo transcript | 2.2 s |
| T / V8 / V16 / V32 (one forward pass) | 0.23 / 0.74 / 1.74 / 4.31 s |
| TV8 / TV16 / TV32 | 0.92 / 1.95 / 4.84 s |
| Structured profile (TV16) | 13 s |
| All 7 conditions + profile for one response | ~28–30 s |
| Model load (first time, incl. 8.9 GB download) | ~7.5 min |

**Full run (2,584 responses), extrapolated:**
- 7 conditions ≈ 10.6 GPU-hours
- profiles for the Testing split (520 responses) ≈ 1.9 GPU-hours. All 2,584 responses would take ≈ 9.3 h.
- Whisper ≈ 1.9 GPU-hours
- frames ≈ 3.5 h on a CPU runtime

That is ≈ 14.5 T4-hours of GPU in total, about half that on an L4. It fits within Colab Pro's 100 compute units, or 2–3 free-tier sessions, because runs resume where they stopped.

**Versions:**

| Component | Version |
|---|---|
| Python | 3.13.15 |
| PyTorch | 2.11.0+cu130 |
| transformers | 5.18.0 |
| qwen-vl-utils | 0.0.14 |
| huggingface_hub | 1.33.0 |
| OpenCV | 4.14.0 |
| Qwen3-VL-4B-Instruct revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Whisper | `openai/whisper-large-v3-turbo` (via transformers, float16) |
| AVI-Personality dataset revision | `5842a024473a28dd8ac2c36fcbf22d21451652ba` |

The full `pip freeze` is saved in `logs/` for every run.

## 6. Fine-tuning or prompting? Conditions? Baseline?

- **Prompting only, no fine-tuning.** The Qwen3-VL-4B weights are never changed.
  1. **Zero-shot:** the model is prompted to rate the trait 1–5, and we take the expected value of its probabilities over "1"–"5".
  2. **Linear probe:** a ridge regression is trained on the model's frozen embeddings, on Training+Validation, and tested on Testing. This is a linear probe, not fine-tuning.
- **All three input conditions:**
  - transcript only (T)
  - frames only (V8 / V16 / V32)
  - frames + transcript in one prompt (TV8 / TV16 / TV32)

  TV is the headline result. V tests H1 (visual cues). T shows what the text alone contributes.
- **Baselines:**
  - the mean predictor (training-set mean), as before;
  - a demographics-only ridge baseline (age, gender, education, work experience, English proficiency, accent strength);
  - partial correlations controlling for demographics, because the model sees appearance.

  The two demographic items are proposed and still to confirm with the Psychology team.

## Notes for the discussion (pilot observations, not results)

- **The model skews high.** It almost never chooses "1", and TV scores average ~4.3. This affects MAE but not correlation, and the ridge probe recalibrates it.
- **TV8, TV16 and TV32 give almost identical scores**, while V scores change with the number of frames. When a transcript is present, the text dominates the rating. This supports using the V conditions as the test of H1 and reporting TV vs T as the added value of visual input. It matches the R&A's stated constraint that combined input makes the visual contribution hard to isolate.
- **H2a, real labels (n ≈ 644):**
  - 65 of 80 HEXACO × competency pairs are significant after FDR correction.
  - The strongest pairs are observer C (targeted questions) ↔ development orientation, r = .42, observer A ↔ social versatility, r = .41, and observer C (generic questions) ↔ development orientation, r = .40.
  - Caveat: observer personality and recruiter competencies were rated from the same videos, so shared method variance inflates these.
- **Known minor implementation details:**
  - transformers 5.18 added an extra vision wrapper token pair. We remove it so the input matches Qwen's reference format, and the pilot was re-run after this fix.
  - Frame timestamps given to the model start about half a segment early, because qwen-vl-utils assumes the first frame is at 0 s. Relative timing is correct.
