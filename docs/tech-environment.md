# Hardware, Software & Computing Environment

**Decision (Timur, 4 Oct 2026): Colab Pro on one account as insurance. Small budget, must be quick to implement.**
Implementers: Timur (Colab Pro, main GPU runs) + Zhanibek (free Colab: development, pilot, backup). Code written with Claude.
Facts checked 4 Oct 2026. Timings are estimates until the pilot.

## Design in one line
One small open model (**Qwen3-VL-4B-Instruct**) that runs on any Colab GPU, including the free T4. Videos are turned into frames + transcripts **once**. Then each condition is **one forward pass per video**, giving a 1–5 rating and an embedding. Evaluation runs on CPU.

Why 4B even with Pro: it is identical on Pro (L4/A100) and free (T4). If compute units run out, we continue on free with the same model and the same numbers.

## Conditions (from the project brief)
| ID | Input to Qwen3-VL-4B | Brief's condition |
|----|----------------------|-------------------|
| T | transcript only | Transcript → LLM |
| V8 / V16 / V32 | 8 / 16 / 32 frames | Frames → VLM + temporal ablation |
| TV8 / TV16 / TV32 | transcript + frames | Multimodal VLM |

The same model is used everywhere, so differences between conditions come from the modality, not from the model.
Optional, only if compute units are left over: re-run the best condition with **Qwen3-VL-8B** on an L4 as a model-size check.

## Platform & hardware
- **Colab Pro**: $9.99/month on one account. Subscribe for 1 month, then cancel. The 100 compute units (CU) stay valid for 90 days.
  - Gives priority access to L4 (24 GB) / A100 (40 GB), but they are not guaranteed. Also 24 h sessions and high-RAM.
  - **No background execution** (that is Pro+): the browser tab must stay open and the laptop awake.
  - CU burn (approximate, rates vary): T4 ≈ 1.8 CU/h (~55 h per 100 CU), L4 ≈ 1.7–4.8 CU/h (~20–55 h), A100 ≈ 15 CU/h (~7 h). Check the live rate in Colab → Resources. **Use L4, not A100.**
- **Free Colab** (Zhanibek, and fallback): T4 16 GB, fp16 only, 12 h cap, 90 min idle timeout, GPU not guaranteed.
- Precision: L4/A100 → `bfloat16`. T4 → `float16` (~10 GB, fits). `attn_implementation="sdpa"`.
- ⚠ Pilot check on T4: if fp16 gives NaN or garbage, use 8-bit or `Qwen3-VL-2B-Instruct`.
- CPU-only steps (frame extraction, evaluation) run on a **CPU runtime** so they don't burn CU.

## Software
- **Pinned after the pilot:** transformers 5.18.0, qwen-vl-utils 0.0.14, Qwen3-VL-4B-Instruct revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, dataset revision `5842a024…`.
- **Checked on Colab T4, 2026-10-07:** Tesla T4 15 GB, driver 580.82.07, CUDA 13.0, Python 3.13.15, torch 2.11.0+cu130, transformers 5.18.0 (`Qwen3VLForConditionalGeneration` imports), accelerate 1.15.0, datasets 4.8.5, cv2 4.14.0. Must be installed: `av`, `qwen-vl-utils`, `faster-whisper`. /content has ~75 GB free, RAM 13 GB.
- Python: Colab default is 3.13 (since 16 Sep 2026). If an install fails, switch the runtime version to **26.07** (Python 3.12).
- `transformers>=4.57` (needed for Qwen3-VL), `accelerate`, `qwen-vl-utils`, `av` (PyAV), Whisper via `transformers` (`openai/whisper-large-v3-turbo`; already installed, so faster-whisper is not needed), `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`. `torch` and `ffmpeg` are preinstalled.
- Pin versions in `requirements.txt` and save `pip freeze` with each run.

## Pipeline (3 notebooks)
1. **`01_prepare`** (CPU runtime; Whisper part on GPU)
   - Download the q3–q6 videos into the Colab VM. Raw videos are never stored on Drive.
   - Extract **32 frames per answer**, uniformly spaced, 448 px on the long side, JPEG to Drive. The 8- and 16-frame conditions are every 4th / every 2nd of these, so extraction happens only once.
   - Transcripts: the release has none (checked 2026-10-07), so Whisper `large-v3-turbo` (one GPU pass, est. ~1–2 h).
2. **`02_vlm`** (GPU)
   - Each video maps to its question's trait: q3→H, q4→X, q5→A, q6→C.
   - Prompt: rate this trait 1–5. **No text generation.** Read the probabilities of tokens "1"–"5" and take the expected value → a continuous score. In the same pass, save the mean-pooled last hidden state (embedding).
   - Resumable: append to a CSV on Drive after every video and skip IDs already done. A disconnect loses at most one video.
3. **`03_evaluate`** (CPU)
   - Zero-shot: Pearson r / Spearman ρ / MAE between scores and labels, per trait and condition.
   - Trained: ridge regression on the embeddings, train → test (452 / 130 split).
   - **Label-agnostic:** any label (self vs observer, competencies) can be evaluated **without re-running the GPU**. The hypothesis can be decided with the Psychology team later.

## Alignment with the R&A report (`R&A report template.pdf`, v1.0, 5 Oct 2026)
The notebooks must follow the R&A report. Already consistent: one model (Qwen3-VL-4B), 8/16/32 evenly spaced frames at 448 px, q3–q6, frames and transcript in one prompt, transcript-only / frames-only / both as conditions (sequence diagram), subject-level splits, results saved per video, resumable runs.

Gaps the implementation has to close (proposed, 2026-10-07):
1. **Structured profile.** The R&A promises "a structured profile of the observable behaviour and response content" plus score estimates. The plan above has no text generation. Proposal: scores come from token probabilities in **all** conditions, as planned. The profile is a separate generation pass for the **main TV condition only**, short JSON with ~150 tokens max. Cost to be measured in the pilot. Profiles are stored on Drive and never printed back to Claude.
2. **Output schema, following the ERD and the "result storage" requirement.** Each prediction row holds `experiment_id, participant_id, question, response_id, target, modality (T/V/TV), n_frames, transcript_source, model, model_revision, prompt_id, predicted_score, confidence, status, timestamp`. `confidence` is the probability of the most likely rating 1–5, taken from the same logits. One `experiments.csv` row per run holds the config, the date and the versions. Ground truth is joined only in `03_evaluate`, which writes per-prediction and per-participant tables with the labels.
3. **Notebook UI.** A Colab form (`#@param`) at the top of `02_vlm`, with participant subset, frame count, modality, prompt id and targets. The config is saved as JSON next to the results.
4. **Response metadata (R&A constraint: the CSVs have no durations).** `01_prepare` records duration, fps, resolution and whether each video has an audio track (`InterviewResponse` in the ERD).
5. **Response level and participant level.** `03_evaluate` scores per response and per participant. For HEXACO, each trait has one response (q3→H … q6→C). For competencies, the average across q3–q6.
6. **Model estimates of competencies** ("if agreed"): the target list is config-driven, so prompts like "rate Integrity 1–5" can be added without code changes.
7. **R&A text out of date** (only if it can still be edited): "dataset transcripts or Whisper" should now read **Whisper**, because the release has none.

## Mapping to the working hypotheses (meeting summary, 5 Oct 2026)
Both hypotheses fit this environment. No new hardware, model or paid tier is needed.

| | What we run | GPU cost |
|---|---|---|
| **H1**: video → selected HEXACO above a baseline | Conditions V8 / V16 / V32 (frames only), scores + ridge on embeddings vs labels | Already in the plan |
| **H2a**: HEXACO labels ↔ competency labels | Correlations / regressions on the CSV (e.g. H–Integrity, A–Collegiality, X–Social versatility, C–Dev. orientation) | **None** (CSV only) |
| **H2b**: video representations → competencies | Ridge on the same embeddings, averaged per participant → `mean_rating_*`. Optional two-stage: video → predicted traits → competencies | **None** (reuses embeddings) |

- "Selected HEXACO" = **H, X, A, C**, from the trait-activated q3–q6 (Trait Activation Theory). Adding E and O requires the q1–q2 generic videos: +1,292 videos (+50% GPU, ~15–18 T4-hours in total), which still fits within 100 CU.
- Baselines (all CPU): mean predictor; **demographics-only** (age, gender, education, English proficiency, accent); text-only condition T. The demographics baseline matters because a VLM sees appearance. Report partial correlations controlling for demographics, which matches the meeting's "not from appearance" caution.
- Metrics: Pearson r, Spearman ρ, MAE, R² vs the mean predictor, permutation test for r. Use FDR correction for the H2a correlation table.
- Caveat for interpretation: observer personality and recruiter competencies were rated **from these same videos**, while self-report is independent of them. Expect video ↔ observer to be stronger than video ↔ self.
- Optional, CPU only: MediaPipe face/pose features (blendshapes such as smile and brow raise, head/hand movement) as an interpretable "which cues" baseline, if the Psychology side wants named behaviours. Needs Python 3.12 runtime (26.07).

## Audio
- Qwen3-VL takes frames only, no sound. Audio enters as **speech content** via the transcript (dataset's own or Whisper).
- Tone, pitch and pauses are **not modelled**. Report this as a limitation or future work.

## Compute: measured in the pilot (T4, 2026-10-07, 20 responses)
| Step | T4 measured | Full run (2,584 responses) |
|---|---|---|
| Frame extraction (CPU, cv2 seek) | 4.9 s/video | ~3.5 h (use a CPU runtime) |
| Whisper large-v3-turbo | 2.2 s/video (median) | ~1.9 h GPU |
| T / V8 / V16 / V32 | 0.23 / 0.76 / 1.76 / 4.35 s per pass | |
| TV8 / TV16 / TV32 | 0.93 / 1.96 / 4.84 s per pass | all 7 conditions ≈ 10.6 h GPU |
| TV16 profile (≈100 words) | 12.9 s/video | ~1.9 h GPU (Testing split only, 520; all 2,584 would be ~9.3 h) |
| Qwen3-VL-4B load (first time incl. 8.9 GB download) | 459 s | per session |

- Total ≈ **14.5 T4-hours of GPU** (+3.5 h of CPU for frames), with profiles for the Testing split only. The 7 conditions alone (10.6 h) are within the old 8–12 h estimate. The profile (added for the R&A) is the new big cost. On L4, expect roughly half. Pro at ~1.8 CU/h on a T4 ≈ 40 CU, which fits in 100 CU. Free tier: 2–3 sessions (12 h cap), resumable.
- Peak GPU memory 13.4 GB of 15.4 GB on the T4 (TV32, up to ~3k tokens). An answer near 150 s could run out of memory; it would be logged as an error and retried on resume. L4 (24 GB) has headroom.
- Input tokens per pass (median): T 302, V8 704, V16 1,299, V32 2,490, TV16 1,494. Frames 640×480 → 448×320, 140 tokens per 2-frame block.

### Old estimate (before the pilot)
- Videos: 646 participants × 4 targeted answers = **2,584**.
- On T4: T ≈ 0.3 s and V/TV ≈ 1–2 s per pass, so all 7 conditions ≈ **8–12 GPU-hours**. On L4, expect roughly half.
- Plus Whisper ~1–2 h (needed, since there are no transcripts). Total fits in 100 CU with room to spare, even at the highest L4 rate.

## Storage
| What | Where | Size |
|------|-------|------|
| Raw videos | Temporary, inside the Colab VM only (deleted when the session ends) | ~22.5 GB |
| Frames (JPEG) + transcripts | Private Google Drive folder, shared only with listed team members | ~2–3 GB, fits the free 15 GB |
| Scores CSV + embeddings (.npy, fp16) | Same Drive folder | < 200 MB |
| Code | Private GitHub repo (no videos, frames or labels) | small |

- Permitted: the agreement allows academic, non-commercial use and bans redistribution and re-identification. Private storage restricted to listed contributors fits that. No public / "anyone with link" sharing and no third-party AI APIs.

## Limits & backup plan
1. Pro GPU not available, or CU run out → continue on free T4 (same model, same code, resumable).
2. Too slow / OOM → 8/16 frames only, or `Qwen3-VL-2B-Instruct`.
3. Still short on time → zero-shot on the **test set only** (130 × 4 = 520 videos, ~1 h).
4. Extra CU if ever needed: a one-off Pay-As-You-Go top-up ($9.99 = 100 CU).

## Open items
- Who pays for Pro / can the university reimburse? Which account subscribes (proposed: Timur's)?
- ~~Full video release? Transcripts?~~ Resolved 2026-10-07: the full release is on HF (3,876 mp4), with no transcripts, so Whisper.
- Is the User Agreement signed (Noor/Magdalena) with all students listed?
- Need `Training/Validation/Testing.csv` + 1–2 sample videos in `data/` to build and test the notebooks locally.
