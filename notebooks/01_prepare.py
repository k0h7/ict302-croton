# %% [markdown]
# # 01_prepare: metadata, frames and transcripts
# ICT302 Team Croton. AVI-Personality, q3–q6 (trait-activated questions). Run on a Colab **GPU** runtime (T4 is enough).
# Full run tip: frame extraction is CPU-bound (~5 s/video, ~3.5 h for 2,584 videos). Run the cells up to frames on a **CPU** runtime,
# then switch to GPU for the Whisper cell. Re-run Settings, Setup and Download first; finished work is skipped.
#
# 1. Downloads the selected videos from Hugging Face into `/content`. This is the temporary VM: raw videos are **never** copied to Drive.
# 2. Records duration, fps, resolution and whether there is an audio track → `data/responses.csv`
# 3. Extracts 32 evenly spaced frames per video (448 px long side) → one zip per video in `data/frames/`. The 8- and 16-frame conditions in `02_vlm` reuse a subset of these.
# 4. Transcribes speech with Whisper large-v3-turbo (the release has no transcripts) → `data/transcripts.jsonl`
#
# Resumable: re-running skips videos that are already done.
# **Data rules:** academic use only. No redistribution, no re-identification. Never display frames, transcripts or per-participant labels in cell outputs.

# %%
#@title Settings
SUBSET = "pilot"  #@param ["pilot", "all"]
PILOT_PER_SPLIT = "Training:3,Validation:0,Testing:2"  #@param {type:"string"}
SEED = 0  #@param {type:"integer"}
N_FRAMES = 32  #@param {type:"integer"}
FRAME_LONG_SIDE = 448  #@param {type:"integer"}
WHISPER_MODEL = "openai/whisper-large-v3-turbo"  #@param {type:"string"}

REPO = "APAL-SEU/AVI-Personality"
REVISION = "5842a024473a28dd8ac2c36fcbf22d21451652ba"  # pinned dataset commit (2026-09-23)
ROOT = "/content/drive/MyDrive/ICT302"
VIDEO_DIR = "/content/avi"
SPLITS = ["Training", "Validation", "Testing"]
QUESTIONS = {3: "H", 4: "X", 5: "A", 6: "C"}  # trait activated by each question

# %%
#@title Setup: mount Drive (click the Google sign-in popup), HF token from Colab Secrets
%pip install -q transformers==5.18.0  # version used in the pilot (Whisper)
import io, json, os, random, subprocess, time, zipfile
import cv2, numpy as np, pandas as pd, torch
from google.colab import drive, userdata
from huggingface_hub import hf_hub_download, snapshot_download

drive.mount("/content/drive")
TOKEN = userdata.get("HF_TOKEN")
for d in ["data/frames", "logs"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
with open(f"{ROOT}/logs/env_01_{stamp}.txt", "w") as f:
    f.write(subprocess.run("nvidia-smi; python --version; pip freeze", shell=True, capture_output=True, text=True).stdout)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")

# %%
#@title Select participants and download their videos (into /content only)
ids = {}
for s in SPLITS:
    df = pd.read_csv(hf_hub_download(REPO, f"{s}.csv", repo_type="dataset", revision=REVISION, token=TOKEN, local_dir=VIDEO_DIR), dtype={"id": str})
    ids[s] = sorted(df["id"].astype(str))
if SUBSET == "pilot":
    n = {k: int(v) for k, v in (x.split(":") for x in PILOT_PER_SPLIT.split(","))}
    rng = random.Random(SEED)
    ids = {s: rng.sample(ids[s], n.get(s, 0)) for s in SPLITS}

resp = pd.DataFrame([
    dict(response_id=f"{pid}_q{q}", participant_id=pid, split=s, question=q, target=t, video=f"{s}/{pid}_q{q}_personality.mp4")
    for s in SPLITS for pid in ids[s] for q, t in QUESTIONS.items()
])
t0 = time.time()
snapshot_download(REPO, repo_type="dataset", revision=REVISION, token=TOKEN, local_dir=VIDEO_DIR, allow_patterns=list(resp.video))
print({s: len(v) for s, v in ids.items()}, "participants |", len(resp), "videos | download", f"{time.time() - t0:.0f}s")

# %%
#@title Metadata + frames → Drive (resumable)
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,avg_frame_rate",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = map(int, v["avg_frame_rate"].split("/"))
    return dict(duration_s=round(float(info["format"]["duration"]), 2), fps=round(num / den, 2) if den else None,
                width=v["width"], height=v["height"], has_audio=any(s["codec_type"] == "audio" for s in info["streams"]))

def extract_frames(path, n, long_side):
    """n frames at the centres of n equal time segments, resized so the long side is <= long_side. Returns JPEG bytes."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n))
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        s = min(1.0, long_side / max(h, w))
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    cap.release()
    return frames

META = f"{ROOT}/data/responses.csv"
old = pd.read_csv(META) if os.path.exists(META) else pd.DataFrame(columns=["response_id"])
todo = resp[~resp.response_id.isin(old.response_id)]
new, t0 = [], time.time()

def save():
    pd.concat([old, pd.DataFrame(new)]).to_csv(META, index=False)

for r in todo.itertuples():
    path, row = f"{VIDEO_DIR}/{r.video}", r._asdict()
    row.pop("Index")
    try:
        row.update(probe(path), size_mb=round(os.path.getsize(path) / 1e6, 2))
        frames = extract_frames(path, N_FRAMES, FRAME_LONG_SIDE)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:  # stored, JPEGs are already compressed
            for i, b in enumerate(frames):
                z.writestr(f"{i:02d}.jpg", b)
        zpath = f"{ROOT}/data/frames/{r.response_id}.zip"
        with open(zpath + ".tmp", "wb") as f:
            f.write(buf.getvalue())
        os.replace(zpath + ".tmp", zpath)
        row.update(n_frames=len(frames), frames_status="ok" if len(frames) == N_FRAMES else f"only {len(frames)} frames")
    except Exception as e:
        row.update(frames_status=f"error: {type(e).__name__}: {e}"[:200])
    new.append(row)
    if len(new) % 50 == 0:
        save()
save()

m = pd.read_csv(META)
print(f"{len(new)} new videos in {time.time() - t0:.0f}s | total {len(m)} | frames ok {(m.frames_status == 'ok').sum()} | no audio {(~m.has_audio.astype(bool)).sum()}")
print("duration s:", m.duration_s.describe()[["min", "50%", "max"]].round(1).to_dict(),
      "| <30 s:", int((m.duration_s < 30).sum()), "| >150 s:", int((m.duration_s > 150).sum()))
print("resolution:", m.groupby(["width", "height"]).size().to_dict())

# %%
#@title Transcripts with Whisper (GPU, resumable). Text goes to Drive only and is never printed
from transformers import AutoProcessor, WhisperForConditionalGeneration

TRANSCRIPTS = f"{ROOT}/data/transcripts.jsonl"
done = set()
if os.path.exists(TRANSCRIPTS):
    done = {json.loads(l)["response_id"] for l in open(TRANSCRIPTS)}
m = pd.read_csv(META)
todo = m[(m.frames_status == "ok") & ~m.response_id.isin(done)]

wproc = AutoProcessor.from_pretrained(WHISPER_MODEL)
wmodel = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL, dtype=torch.float16).to("cuda").eval()

def load_audio(path, sr=16000):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768

@torch.no_grad()
def transcribe(path):
    audio = load_audio(path)
    kw = dict(sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    inp = wproc(audio, truncation=False, padding="longest", **kw)  # long-form (> 30 s): Whisper's own sequential decoding
    if inp.input_features.shape[-1] < 3000:  # short-form must be padded to 30 s
        inp = wproc(audio, **kw)
    out = wmodel.generate(**inp.to("cuda", torch.float16), language="en", task="transcribe", return_timestamps=True)
    return wproc.batch_decode(out, skip_special_tokens=True)[0].strip()

t0, words = time.time(), []
for r in todo.itertuples():
    t1 = time.time()
    try:
        text, status = (transcribe(f"{VIDEO_DIR}/{r.video}"), "ok") if r.has_audio else ("", "no_audio")
    except Exception as e:
        text, status = "", f"error: {type(e).__name__}"
    words.append(len(text.split()))
    with open(TRANSCRIPTS, "a") as f:
        f.write(json.dumps(dict(response_id=r.response_id, text=text, source=WHISPER_MODEL, status=status,
                                seconds=round(time.time() - t1, 2))) + "\n")
print(f"{len(todo)} transcribed in {time.time() - t0:.0f}s"
      + (f" | words per answer min/median/max {min(words)}/{int(np.median(words))}/{max(words)} | empty {words.count(0)}" if words else ""))
del wmodel
torch.cuda.empty_cache()
