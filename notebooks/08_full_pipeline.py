# %% [markdown]
# # ICT302 Team Croton: full pipeline (AVI-Personality × Qwen3-VL)
# One notebook with every step behind the results, in the order they were run. Each part is also available as its own notebook
# (`01_prepare` … `07_task3_h2`); this file is built from them by `build.py`, so the code is identical.
#
# | Part | What it does | Runtime | Main outputs (Drive `ICT302/`) |
# |---|---|---|---|
# | A. Prepare | download videos (q3–q6) to the VM, 32 frames per video, Whisper transcripts | CPU ~3.5 h + GPU ~2 h | `data/responses.csv`, `data/frames/`, `data/transcripts.jsonl` |
# | B. Direct scores | Qwen3-VL-4B rates H/X/A/C from T, V8/16/32, TV8/16/32 | T4 ~13 h | `results/predictions.csv`, `results/emb/` |
# | C. Evaluate | H1 zero-shot and ridge, H2a, H2b, participant table | CPU minutes | `eval/participant_level.csv`, `eval/h1_metrics.csv` |
# | D. Task 1: behaviour features | q1–q2 frames; per-frame labels (prompt f4) for all 6 videos | T4 ~11 h | `results/features_raw.jsonl` |
# | E. Task 2: aggregation + H1 | 13 features per participant; mean vs direct scores vs features → Ridge for X, C | CPU ~1 min | `data/behaviour_features.csv`, `data/participant_features_with_labels.csv`, `eval/task2_method3.csv` |
# | F. Task 3: H2 | HEXACO and features ↔ competencies, partial correlations, prediction, paired bootstrap | CPU ~1 min | `eval/task3/` (CSV, LaTeX, PNG) |
# | G. Follow-up: calibration | direct Qwen3-VL scores calibrated (fit on Training, chosen on Validation, scored once on Testing); final H1 table, observer and self-report | CPU ~1 min | `eval/h1_final.*` |
# | H. Feature validation | 144 frames for two human raters; human–human and Qwen–human agreement (κ, F1, % not observable) | CPU minutes | `eval/manual_check/`, `eval/feature_validation.csv` |
#
# **To reproduce the reported tables without re-running the GPU parts** (their outputs are on Drive): run the Settings and Setup
# cells of Part D (mount Drive, labels) and the `features_lib.py` cell, then Parts E and F. To redo everything, run all parts in order;
# every GPU step is resumable and skips finished work.
#
# Fixed versions: dataset revision `5842a02`, Qwen3-VL-4B-Instruct revision `ebb281e`, transformers 5.18.0, qwen-vl-utils 0.0.14, seed 0.
# Needs a Hugging Face token with access to the gated dataset in Colab Secrets (`HF_TOKEN`). `drive.mount` asks for a click.
#
# **Data rules:** academic, non-commercial use only. Raw videos stay on the temporary Colab VM and are never copied to Drive or any
# external service. Cell outputs show aggregates only; never print frames, transcripts, model outputs or per-participant rows.

# %% [markdown]
# ---
# # Part A. Prepare: frames and transcripts (q3–q6)

#@cells 01_prepare.py | SUBSET = "pilot"  #@param => SUBSET = "all"  #@param

# %% [markdown]
# ---
# # Part B. Direct personality scores from Qwen3-VL (October run, method 2 of Task 2)

#@cells 02_vlm.py

# %% [markdown]
# ---
# # Part C. Evaluate the direct scores (H1, H2a, H2b; writes `eval/participant_level.csv` used in Part E)

#@cells 03_evaluate.py

# %% [markdown]
# ---
# # Part D. Task 1: behaviour features with Qwen3-VL (all 6 videos)

#@cells 05_behaviour_features.py

# %% [markdown]
# ---
# # Part E. Task 2: participant features and H1 (needs Part D Settings, Setup and the `features_lib.py` cell)

#@cells 06_behaviour_analysis.py

# %% [markdown]
# ---
# # Part F. Task 3: H2 tables (needs the CSV written at the end of Part E)

#@cells 07_task3_h2.py

# %% [markdown]
# ---
# # Part G. Follow-up: calibrated direct scores and the final H1 table (needs Part C and Part E outputs)

#@cells 09_h1_calibration.py

# %% [markdown]
# ---
# # Part H. Human validation of the frame labels (needs Part D Settings, Setup and the `features_lib.py` cell)

#@cells 10_feature_validation.py
