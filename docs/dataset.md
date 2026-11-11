# AVI-Personality: dataset digest

Full audit: `../AVI_Personality_Dataset_Audit (1).pdf`. This file is the short version.

## Source & access
- Hugging Face: `APAL-SEU/AVI-Personality` (gated). GitHub: `APAL-SEU/AVI6`. Paper: arXiv 2608.25316.
- Related: ACM MM **AVI Challenge 2026** (avichallenge.github.io). Track 1 = HEXACO regression, Track 2 = cognitive-ability classification.
- Access: a **User Agreement** must be signed by a researcher with a permanent position (Noor / Magdalena). Students are listed as contributors. Send the PDF to t.zhang@seu.edu.cn, subject "AVI-Personality Dataset Access Request".
- Terms: academic, non-commercial, not-for-profit research only. **No video redistribution. No re-identification attempts.**
- Size: ~22.5 GB (HF page). 3,876 videos ≈ 85 h.
- **HF repo as of 2026-10-07** (Timur has gated access, `main`, 22 commits, latest `5842a02` 2026-09-23): folders `Training/`, `Validation/`, `Testing/` (≈ all 22.5 GB, so the videos look released) + `Training.csv` 84 kB, `Validation.csv` 12 kB, `Testing.csv` 25 kB, `CODEBOOK.md`, `CODEBOOK_zh.md`, `README.md`, `user_agreement.pdf`. Copies of the repo docs are in `docs/hf/`.
- **Verified in Colab, 2026-10-07** (pin revision `5842a024473a28dd8ac2c36fcbf22d21451652ba`, gated = manual):
  - **The release is complete.** 3,876 mp4 = 22.53 GB: `Training/` 2,712 (15.52 GB), `Validation/` 384 (2.11 GB), `Testing/` 780 (4.90 GB). The folders are flat and contain **nothing but mp4**.
  - All filenames match `{id}_q{1-6}_{generic|personality}.mp4`. Every ID has exactly 6 videos. q1–q2 are always generic and q3–q6 always personality.
  - IDs: 452 / 64 / 130. No ID appears in two splits. The CSV IDs match the video IDs 1:1 in every split.
  - mp4 size (MB, min / median / max): train 0.4 / 5.1 / 28.0, val 1.9 / 5.0 / 15.4, test 1.9 / 5.6 / 26.2. ⚠ The 0.4 MB train file is probably a very short clip; check it in the pilot.
  - CSVs: 33 identical columns. Missing values only in train: 1 row has no `g_*_observer`, 2 rows have no `mean_rating_*`. `g_level` counts (high / normal / low): train 162 / 147 / 143, val 25 / 17 / 22, test 54 / 31 / 45.
- ⚠ The repo docs are **stale**. The README says "Videos will be added in a later release", and its `load_dataset` config points to `train.csv / validation.csv / test.csv`. CODEBOOK.md says `splits/train.csv`. The real files are `Training.csv / Validation.csv / Testing.csv`. Checked: `load_dataset` fails with FileNotFoundError, so download the CSVs with `hf_hub_download`.
- CODEBOOK.md matches the audit: 1 train ID is missing generic-observer scores, 2 train IDs are missing competency scores, and the `g_level` cutoffs are the same. README claims the release includes "video, audio, transcripts", but the repo has **no transcripts and no separate audio files**, so transcripts come from Whisper. ⚠ The pilot must still check that the mp4s contain an audio track.

- **Pilot sample (20 videos, 2026-10-07):** all 640×480 at 30 fps, all with an audio track, 50–136 s (median 61 s). Whisper transcripts: 115–405 words (median 164).

## Structure
- 646 participants, one CSV row each. 33 columns. Split 452 / 64 / 130 (train / val / test), subject-level.
- 6 videos per participant: `{id}_q{1-6}_{generic|personality}.mp4`. Each answer should be 1–2 min (prompted if <30 s or >150 s).

| Q | Type | Targets | Prompt (short) |
|---|------|---------|----------------|
| q1 | generic | none | Strengths & weaknesses as an employee |
| q2 | generic | none | How would your best friend describe you |
| q3 | personality | **H** Honesty-Humility | Decisions affecting your status/income |
| q4 | personality | **X** Extraversion | Joining a new team |
| q5 | personality | **A** Agreeableness | When someone annoyed you |
| q6 | personality | **C** Conscientiousness | When work/workspace was disorganised |

Design rationale: **Trait Activation Theory**. Each targeted question creates a situation where the trait should show.

## Labels (all 1–5 continuous unless noted)
- **Self-report HEXACO** (participant questionnaire, separate from the interview): `H_self E_self X_self A_self C_self O_self`. Domain means only, no facet columns.
- **Observer, targeted questions** (trained raters, BARS): `p_H_observer p_X_observer p_A_observer p_C_observer`.
- **Observer, generic questions:** `g_H/E/X/A/C/O_observer`. The only observer source for E and O.
- **Recruiter competencies** (after all 6 answers): `mean_rating_Integr`, `_Colleg`, `_Soc_vers`, `_dev_orient`, `_hirea` (overall performance/hireability).
- **Cognitive ability:** `g_level` = low / normal / high (ICAR g_total 4–11 / 12–16 / 17–27). Raw g_total is not released.
- **Demographic / controls:** `gender`(1–4), `age`, `work_experience`, `education`(1–7), `ethnicity`, `job_applications`, `video_interviews`, `english_proficiency`(1–6), `accent`(1–18, map incomplete), `accent_strength`(1–5).

## Gotchas
- Train has 452 rows vs 450 in the challenge docs. 2 IDs are missing competency scores (`631685f7d6d6fcb196e87f0a`, `632f7d0761bce49001d13953`). 1 ID is missing generic observer scores (`56e6a66af6ed900006a5867c`).
- The CSVs contain **no** durations, timestamps, transcripts or audio paths. These must come from the video release.
- The paper and README say transcripts are included, but the HF repo has none (checked 2026-10-07), so we generate them with Whisper.
- Prior work (arXiv 2606.11930): CLIP + Whisper-base + RoBERTa embeddings, frames at 0.5–2 FPS (16–120 frames). Best Track-1 val MSE 0.27. The cognitive-ability track barely beat a demographics-only baseline (shortcut risk).
