# ICT302 Team Croton: VLM-extracted behaviour features, personality and competencies

Murdoch University Dubai, ICT302 capstone (Psychology × IT). Client: Dr Magdalena Mosanya. Supervisor: Dr Noor Alkhateeb.

**Question.** Do observable behavioural features extracted by a vision-language model (Qwen3-VL-4B-Instruct) from asynchronous video
interviews add information about personality judgments and recruiter-rated competencies, beyond trained psychologists' personality ratings?
Dataset: AVI-Personality (646 participants; Training 452 / Validation 64 / Testing 130).

## Repository layout

| Path | Content |
|---|---|
| `notebooks/08_full_pipeline.ipynb` | **The full reproducible notebook** (Parts A–H). Open it in Google Colab. |
| `notebooks/01_…` – `10_….py` | Source of each part (`.py` is the source of truth; `python notebooks/build.py` rebuilds the `.ipynb` files). |
| `notebooks/features_lib.py`, `features_run.py`, `q12_frames.py` | Helpers for frame labelling and feature aggregation. |
| `notebooks/test_*_synthetic.py` | Tests on synthetic data (no dataset needed). |
| `eval/` | Final aggregate results: `h1_final.csv` (H1), `task3/` (H2: T3a–T3f tables, LaTeX, heatmaps), `feature_validation.csv`. |
| `docs/results-tables-2026-11-11/` | Paper-ready results tables (Word + LaTeX) and the script that builds them (`docs/make_results_tables.py`). |
| `docs/` | Dataset digest, computing environment, variable definitions, H2 statistical review, annotation guides, validation table. |

## Pipeline (Parts of `08_full_pipeline`)

| Part | Step | Compute |
|---|---|---|
| A | Download videos to the Colab VM, extract 32 frames per video, Whisper transcripts | CPU + T4 |
| B | Direct Qwen3-VL personality scores (T, V8/16/32, TV8/16/32) | T4 ~13 h |
| C | Evaluate direct scores (H1 zero-shot and Ridge, H2a) | CPU |
| D | Per-frame behaviour labels for all six videos (prompt f4) | T4 ~11 h |
| E | Aggregate 13 behaviour features per participant; H1 (mean vs direct vs features → Ridge) | CPU ~1 min |
| F | H2: HEXACO and features ↔ competencies, partial correlations, incremental prediction | CPU ~1 min |
| G | Calibration of direct scores; final H1 table | CPU ~1 min |
| H | Validation of behaviour labels against two human annotators (κ, F1, % not observable) | CPU |

**Reproduce the reported tables without the GPU parts:** run Setup, the `features_lib.py` cell, then Parts E–G (and H if you have the
annotation sheets). Fixed versions: dataset revision `5842a02`, Qwen3-VL-4B-Instruct revision `ebb281e`, `transformers` 5.18.0,
`qwen-vl-utils` 0.0.14, seed 0.

## Running

- **Colab:** File → Open notebook → GitHub → this repository → `notebooks/08_full_pipeline.ipynb`. Add a Hugging Face token with access
  to the gated dataset as the Colab secret `HF_TOKEN`; mount Google Drive when asked. Intermediate files are written to `MyDrive/ICT302/`.
- **Locally (CPU parts, tests):** `pip install -r requirements.txt`, then e.g. `python notebooks/test_07_synthetic.py`.

## Data and ethics

AVI-Personality is used under its academic, non-commercial terms. **This repository contains no videos, frames, transcripts, model
outputs or per-participant data**, only code and aggregate results. Do not commit any of those (the `.gitignore` is an allow-list).
Access to the data requires your own approved Hugging Face access request. Results are reported as statistical associations, not as
evidence that a model "reveals" personality.

## Team

Maryam Asif, Tomiris Shaikenova, Teimur Bairamaliev, Zhanibek Shaikenov, Sacaria, Mahsa Mohammad Ahrari.
