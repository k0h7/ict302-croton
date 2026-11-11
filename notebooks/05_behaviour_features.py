# %% [markdown]
# # 05_behaviour_features: observable behaviour features with Qwen3-VL (Task 1)
# ICT302 Team Croton. Noor's direction (21 Oct): the model **describes observable behaviour** with a fixed prompt and a fixed JSON
# format, instead of scoring personality. Every label has a `not_observable` option. No personality, emotion or state inference.
# All **6 videos** per participant (q1–q2 generic + q3–q6 personality), video only.
#
# **Prompt f4 (used for the full run):** each of 8 evenly spaced frames per video (the V8 subset of `02_vlm`) is shown to the model
# on its own, and the model labels smiling, gaze direction, head position, hands visible, gesturing and self-touch (JSON).
# We compute the video features from these labels (share of frames, share of neighbouring frames that change), then the mean over
# a participant's 6 videos. Earlier pilots on the same 24 videos (4 Testing participants): f1 = one prompt over 16 frames with
# frequency words (7 of 15 items had the same answer for every video), f2 = frame counts (only 0 or all frames),
# f3 = per-frame on 16 frames (no constant features, but 24.5 s/video). Details in `docs/log.md`.
#
# Helper scripts (single source in `notebooks/`, inlined by `build.py`): `features_lib.py` (schema, prompt, parser, aggregation),
# `q12_frames.py` (download q1–q2 + frames, CPU), `features_run.py` (batched, resumable extraction, GPU). Both jobs run as
# background processes, so the notebook stays usable and a lost browser connection does not stop them.
# Outputs: `results/features_raw.jsonl`, `results/feature_runs.csv`, `data/responses_q12.csv`,
# `data/behaviour_features.csv` (features only, Task 2 drop-in), `data/participant_features_with_labels.csv` (Deliverable 1).
# **Data rules:** never print frames, single model outputs or per-participant rows. Only aggregates.

# %%
#@title Settings
ROOT = "/content/drive/MyDrive/ICT302"
REPO = "APAL-SEU/AVI-Personality"
REVISION = "5842a024473a28dd8ac2c36fcbf22d21451652ba"  # pinned dataset commit (2026-09-23)
VIDEO_DIR = "/content/avi"
SPLITS = ["Training", "Validation", "Testing"]
TRAITS6 = ["H", "E", "X", "A", "C", "O"]
COMPETENCIES = ["mean_rating_Integr", "mean_rating_Colleg", "mean_rating_Soc_vers", "mean_rating_dev_orient", "mean_rating_hirea"]
N_FRAMES = 8  # must match features_run.py (default 8)

# %%
#@title Setup: mount Drive (click the Google sign-in popup), install, labels
%pip install -q qwen-vl-utils==0.0.14 transformers==5.18.0  # versions used in 02_vlm
import json, os, subprocess, sys, time
import pandas as pd
from google.colab import drive, userdata
from huggingface_hub import hf_hub_download

drive.mount("/content/drive")
for d in ["data/frames", "results", "logs", "eval"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)
with open(f"{ROOT}/logs/env_05_{time.strftime('%Y%m%d-%H%M%S')}.txt", "w") as f:
    f.write(subprocess.run("nvidia-smi; python --version; pip freeze", shell=True, capture_output=True, text=True).stdout)
labels = pd.concat([pd.read_csv(hf_hub_download(REPO, f"{s}.csv", repo_type="dataset", revision=REVISION,
                                                token=userdata.get("HF_TOKEN"), local_dir=VIDEO_DIR),
                                dtype={"id": str}).assign(split=s) for s in SPLITS]).set_index("id")
JOB_ENV = {**os.environ, "HF_TOKEN": userdata.get("HF_TOKEN")}
print(f"{len(labels)} participants | {labels.split.value_counts().to_dict()}")

# %%
#@title features_lib.py: schema, prompt, parser, aggregation
#@include features_lib.py

# %%
#@title q12_frames.py: download q1–q2 videos (into /content only) + 32 frames each → Drive
#@include q12_frames.py

# %%
#@title features_run.py: batched, resumable per-frame extraction (GPU)
#@include features_run.py

# %%
#@title Start the q1–q2 frame job in the background (CPU, ~2.5 h for 1,292 videos; log /content/q12_frames.log)
q12_job = subprocess.Popen("nohup python /content/q12_frames.py > /content/q12_frames.log 2>&1", shell=True, env=JOB_ENV)
print("started, pid", q12_job.pid)

# %%
#@title Optional pilot: the 4 Testing participants (24 videos), blocking, ~5 min
r = subprocess.run("python /content/features_run.py", shell=True, capture_output=True, text=True, env={**JOB_ENV, "SUBSET": "pilot"})
print("\n".join(l for l in r.stdout.splitlines() if not l.startswith("[transformers]")), r.stderr[-1500:] if r.returncode else "")

# %%
#@title FULL RUN in the background: all 646 participants, q3–q6 first, then q1–q2 (log /content/features_run.log)
full_job = subprocess.Popen("nohup python /content/features_run.py > /content/features_run.log 2>&1", shell=True,
                            env={**JOB_ENV, "SUBSET": "all"})
print("started, pid", full_job.pid)

# %%
#@title Status (safe to re-run any time): progress of both background jobs, aggregates only
def tail(p, n=3):
    try:
        return [l for l in open(p).read().splitlines() if not l.startswith("[transformers]")][-n:]
    except FileNotFoundError:
        return ["(no log yet)"]
print("frames q1–q2:", *tail("/content/q12_frames.log", 1))
print("features:", *tail("/content/features_run.log", 3), sep="\n  ")
rows = [json.loads(l) for l in open(f"{ROOT}/results/features_raw.jsonl")]
cur = [r for r in rows if r["prompt_id"] == "f4" and r["n_frames"] == N_FRAMES]
ok = [r for r in cur if r["status"] == "ok"]
print(f"f4 videos: {len(cur)} ({len(ok)} ok) of 3,876 | frames with valid JSON "
      f"{sum(r['frames_json_ok'] for r in ok) / max(sum(r['n_frames'] for r in ok), 1):.0%}")
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout.strip())

# %%
#@title Aggregate → Deliverable 1 CSVs (Drive only, not printed). Can run on partial results (e.g. q3–q6 only)
sys.path.insert(0, "/content")
import importlib, features_lib as L
importlib.reload(L)
raw = pd.read_json(f"{ROOT}/results/features_raw.jsonl", lines=True, dtype={"participant_id": str})
raw = raw[(raw.prompt_id == L.PROMPT_ID) & (raw.n_frames == N_FRAMES) & (raw.status == "ok")].drop_duplicates("response_id", keep="last")
resp = L.response_table(raw)
part = L.participant_table(resp, labels.split)
part.index.name = "participant_id"
never_seen = [c for c in L.FEATURE_COLS if part[c].isna().all()]
keep = [c for c in L.FEATURE_COLS if c not in never_seen]
part[keep].round(4).to_csv(f"{ROOT}/data/behaviour_features.csv")  # Task 2 drop-in: features only, no missing values
label_cols = [f"p_{t}_observer" for t in ["H", "X", "A", "C"]] + [f"{t}_self" for t in TRAITS6] \
             + [f"g_{t}_observer" for t in TRAITS6] + COMPETENCIES
full = labels.loc[part.index, ["split"]].join(part.round(4)).join(labels[label_cols])
full.index.name = "participant_id"
full.to_csv(f"{ROOT}/data/participant_features_with_labels.csv")
print(L.describe(resp).to_string())
print(f"\nvideos {len(resp)} | participants {len(part)} ({full.split.value_counts().to_dict()}) | videos per participant "
      f"{part.n_videos.min()}–{part.n_videos.max()} | participants with filled features {(part.n_items_filled > 0).sum()}")
if never_seen:
    print("left out of behaviour_features.csv (never observable):", never_seen)
print("saved: data/behaviour_features.csv", part[keep].shape, "| data/participant_features_with_labels.csv", full.shape)

# %%
#@title Manual check sheet: teammates label the same frames as the model (frame level → agreement, e.g. Cohen's kappa)
MC = f"{ROOT}/eval/manual_check"
os.makedirs(MC, exist_ok=True)
pilot = sorted(raw.response_id[raw.participant_id.isin(labels.index[labels.split == "Testing"])])[:24]
step = 32 // N_FRAMES
used = [f"{i:02d}.jpg" for i in range(32)][step // 2::step]
sheet = pd.DataFrame([dict(response_id=r, frame_file=f) for r in pilot for f in used])
for k in L.FRAME_ITEMS:
    sheet[k] = ""
sheet.to_csv(f"{MC}/sheet_blank.csv", index=False)
pd.DataFrame([dict(item=k, what_to_judge=q, allowed=", ".join(lv + [L.NOT_OBS])) for k, (lv, q) in L.FRAME_ITEMS.items()]
             ).to_csv(f"{MC}/codebook.csv", index=False)
print(f"manual check: {len(pilot)} videos × {len(used)} frames → eval/manual_check/sheet_blank.csv + codebook.csv "
      "(frames are in data/frames/<response_id>.zip; raters do not look at the model's answers)")
