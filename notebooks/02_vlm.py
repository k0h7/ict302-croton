# %% [markdown]
# # 02_vlm: Qwen3-VL-4B scores, embeddings and profiles
# ICT302 Team Croton. Run on a Colab **GPU** runtime. Needs the outputs of `01_prepare` on Drive.
#
# Conditions: the same model and the same prompt; only the input changes:
# - `T`: transcript only
# - `V8` / `V16` / `V32`: 8 / 16 / 32 frames only
# - `TV8` / `TV16` / `TV32`: frames and transcript **in one prompt**
#
# For each response (q3→H, q4→X, q5→A, q6→C), one forward pass gives:
# - **score**: the probabilities of the answer tokens "1"–"5" → expected value (continuous 1–5); confidence = top probability
# - **embedding**: mean-pooled last hidden state, used by the ridge models in `03_evaluate`
# - **structured profile** (JSON text): generated **only** for `PROFILE_CONDITION` on the `PROFILE_SPLITS` responses, to save GPU time
#
# This is prompting only: **no fine-tuning**. Results are appended to Drive after every response, so a re-run resumes.
# Never print profiles, transcripts or frames in cell outputs.

# %%
#@title Settings
CONDITIONS = "T,V8,V16,V32,TV8,TV16,TV32"  #@param {type:"string"}
PROFILE_CONDITION = "TV16"  #@param {type:"string"}
PROFILE_SPLITS = "Testing"  #@param ["Testing", "Training,Validation,Testing"]
PROMPT_ID = "p1"  #@param ["p1"]
MODEL = "Qwen/Qwen3-VL-4B-Instruct"  #@param {type:"string"}
MAX_PARTICIPANTS = 0  #@param {type:"integer"}
PROFILE_MAX_TOKENS = 200  #@param {type:"integer"}

ROOT = "/content/drive/MyDrive/ICT302"
N_EXTRACTED = 32  # frames per video saved by 01_prepare

# check the settings here, before the model loads
VALID = ["T", "V8", "V16", "V32", "TV8", "TV16", "TV32"]
_conds = [c.strip() for c in CONDITIONS.split(",") if c.strip()]
assert _conds and set(_conds) <= set(VALID), f"Unknown condition(s) {sorted(set(_conds) - set(VALID))}; allowed: {VALID}"
assert PROFILE_CONDITION in _conds + [""], f"PROFILE_CONDITION must be one of {_conds}, or empty for no profiles"
assert MAX_PARTICIPANTS >= 0, "MAX_PARTICIPANTS must be 0 (all) or a positive number"
assert PROFILE_MAX_TOKENS > 0, "PROFILE_MAX_TOKENS must be a positive number"

# %%
#@title Setup: mount Drive, install qwen-vl-utils, load the model
%pip install -q qwen-vl-utils==0.0.14 transformers==5.18.0  # versions used in the pilot
import json, os, platform, shutil, subprocess, time, zipfile
from importlib.metadata import version
import numpy as np, pandas as pd, torch
from google.colab import drive
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

drive.mount("/content/drive")
for d in ["results/emb", "logs"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
with open(f"{ROOT}/logs/env_02_{stamp}.txt", "w") as f:
    f.write(subprocess.run("nvidia-smi; python --version; pip freeze", shell=True, capture_output=True, text=True).stdout)

MODEL_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"  # Qwen3-VL-4B-Instruct commit, pinned after the pilot (2026-10-07)
GPU = torch.cuda.get_device_name(0)
DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # T4 (sm75) has no native bf16
t0 = time.time()
proc = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REV)
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=MODEL_REV, dtype=DTYPE, device_map="cuda",
                                                        attn_implementation="sdpa").eval()
DIGITS = [proc.tokenizer.convert_tokens_to_ids(str(k)) for k in range(1, 6)]
assert all(len(proc.tokenizer.encode(str(k), add_special_tokens=False)) == 1 for k in range(1, 6))
print(f"{MODEL} @ {MODEL_REV[:7]} | {GPU} | {DTYPE} | load {time.time() - t0:.0f}s | "
      f"GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB")

# %%
#@title Prompts (p1). The same text in every condition, only the inputs differ
TRAITS = {
    "H": ("Honesty-Humility", "sincerity, fairness, greed avoidance and modesty: being genuine rather than manipulative and not seeking special status or privileges"),
    "X": ("Extraversion", "social self-esteem, social boldness, sociability and liveliness: confidence, enthusiasm and energy in social situations"),
    "A": ("Agreeableness", "forgiveness, gentleness, flexibility and patience: being tolerant, lenient and cooperative and keeping one's temper"),
    "C": ("Conscientiousness", "organization, diligence, perfectionism and prudence: being organized, disciplined, careful and deliberate"),
}
TOPIC = {  # short paraphrases of the interview questions (docs/dataset.md)
    3: "a decision that affected their status or income",
    4: "joining a new team",
    5: "a time when someone annoyed them",
    6: "a time when their work or workspace was disorganised",
}
INTRO = "This is a candidate's answer in an asynchronous video job interview. The question was about {topic}."
TRANSCRIPT = 'Transcript of the answer (automatic speech recognition):\n"""{transcript}"""'
SCORE_TASK = ("Rate the candidate's {name} ({desc}) as shown in this answer, on a scale from 1 (very low) to 5 (very high). "
              "Judge only observable behaviour and what the candidate says, not appearance. Answer with a single digit.")
PROFILE_TASK = ("Write a short structured profile of the observable behaviour in this answer as JSON with exactly these keys: "
                '"nonverbal" (facial expressions, gaze, posture, gestures, energy), "verbal" (main content and style of the answer), '
                '"trait_cues" (cues relevant to {name}). One or two sentences per key. Describe behaviour only; '
                "do not guess identity, age, ethnicity or other attributes from appearance.")

def build_text(task, trait, q, transcript):
    name, desc = TRAITS[trait]
    parts = [INTRO.format(topic=TOPIC[q])]
    if transcript is not None:
        parts.append(TRANSCRIPT.format(transcript=transcript))
    parts.append(task.format(name=name, desc=desc))
    return "\n\n".join(parts)

def messages(text, frame_paths, duration_s):
    content = []
    if frame_paths:
        content.append({"type": "video", "video": [f"file://{p}" for p in frame_paths],
                        "sample_fps": len(frame_paths) / duration_s, "min_pixels": 64 * 32 * 32, "max_pixels": 448 * 448})
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]

def prepare(msgs):
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    # transformers 5.18 expands only <|video_pad|>, leaving an extra outer <|vision_start|>…<|vision_end|> around the
    # per-frame blocks. Drop it so the input matches Qwen's reference format (timestamp + own vision_start/end per block).
    text = text.replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>")
    images, videos, vkw = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    meta = None
    if videos is not None:
        videos, meta = map(list, zip(*videos))
    return proc(text=text, images=images, videos=videos, video_metadata=meta, do_resize=False,
                return_tensors="pt", **vkw).to(model.device)

@torch.no_grad()
def score(msgs):
    inputs = prepare(msgs)
    out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
    p = torch.softmax(out.logits[0, -1, DIGITS].float(), -1).cpu().numpy()
    emb = out.hidden_states[-1][0].float().mean(0).cpu().numpy().astype(np.float16)
    return p, emb, inputs["input_ids"].shape[1]

@torch.no_grad()
def profile(msgs):
    inputs = prepare(msgs)
    ids = model.generate(**inputs, max_new_tokens=PROFILE_MAX_TOKENS, do_sample=False)
    return proc.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

# %%
#@title Run (resumable). Prints progress only, never content
conds = [c.strip() for c in CONDITIONS.split(",") if c.strip()]
MODEL_TAG = MODEL.split("/")[-1]
exp_id = {c: f"{c}_{PROMPT_ID}_{MODEL_TAG}" for c in conds}

PRED = f"{ROOT}/results/predictions.csv"
PROFILES = f"{ROOT}/results/profiles.jsonl"
done = set()
if os.path.exists(PRED):
    d = pd.read_csv(PRED)
    done = set(zip(d.experiment_id[d.status == "ok"], d.response_id[d.status == "ok"]))
prof_done = {json.loads(l)["response_id"] for l in open(PROFILES)} if os.path.exists(PROFILES) else set()

resp = pd.read_csv(f"{ROOT}/data/responses.csv", dtype={"participant_id": str}).query("frames_status == 'ok'")
if MAX_PARTICIPANTS:
    resp = resp[resp.participant_id.isin(resp.participant_id.drop_duplicates()[:MAX_PARTICIPANTS])]
tr = {}
for l in open(f"{ROOT}/data/transcripts.jsonl"):
    j = json.loads(l)
    tr[j["response_id"]] = j

# one row per (run, condition): the ERD's Experiment entity
runs = pd.DataFrame([dict(
    experiment_id=exp_id[c], condition=c, modality=c.rstrip("0123456789"), n_frames=int(c.lstrip("TV") or 0),
    prompt_id=PROMPT_ID, prompt_template=" | ".join([INTRO, TRANSCRIPT, SCORE_TASK]),
    profile=PROFILE_SPLITS if c == PROFILE_CONDITION else "", profile_template=PROFILE_TASK if c == PROFILE_CONDITION else "",
    model=MODEL, model_revision=MODEL_REV, dtype=str(DTYPE), gpu=GPU, python=platform.python_version(),
    torch=torch.__version__, transformers=version("transformers"), qwen_vl_utils=version("qwen-vl-utils"),
    n_responses=len(resp), run_started=stamp) for c in conds])
EXP = f"{ROOT}/results/experiments.csv"
runs.to_csv(EXP, mode="a", header=not os.path.exists(EXP), index=False)

TMP = "/content/frames_tmp"
t_start, n_passes = time.time(), 0
for i, r in enumerate(resp.itertuples(), 1):
    want_profile = PROFILE_CONDITION in conds and r.split in PROFILE_SPLITS and r.response_id not in prof_done
    if all((exp_id[c], r.response_id) in done for c in conds) and not want_profile:
        continue
    shutil.rmtree(TMP, ignore_errors=True)
    zipfile.ZipFile(f"{ROOT}/data/frames/{r.response_id}.zip").extractall(TMP)
    all_frames = sorted(f"{TMP}/{f}" for f in os.listdir(TMP))
    t = tr.get(r.response_id, {})
    for c in conds:
        modality, n = c.rstrip("0123456789"), int(c.lstrip("TV") or 0)
        step = N_EXTRACTED // n if n else 0
        frames = all_frames[step // 2::step] if n else []  # evenly spaced subset of the 32 extracted frames
        transcript = t.get("text") if "T" in modality else None
        row = dict(experiment_id=exp_id[c], participant_id=r.participant_id, split=r.split, question=r.question,
                   response_id=r.response_id, target=r.target, modality=modality, n_frames=len(frames),
                   transcript_source=t.get("source", "") if transcript is not None else "",
                   model=MODEL, model_revision=MODEL_REV, prompt_id=PROMPT_ID)
        if (exp_id[c], r.response_id) not in done:
            t1 = time.time()
            try:
                if transcript is not None and t.get("status") != "ok":
                    raise ValueError(f"no transcript ({t.get('status', 'missing')})")
                p, emb, n_tok = score(messages(build_text(SCORE_TASK, r.target, r.question, transcript), frames, r.duration_s))
                os.makedirs(f"{ROOT}/results/emb/{exp_id[c]}", exist_ok=True)
                np.save(f"{ROOT}/results/emb/{exp_id[c]}/{r.response_id}.npy", emb)
                row.update({f"p{k}": round(float(v), 4) for k, v in zip(range(1, 6), p)},
                           predicted_score=round(float(np.dot(p, range(1, 6))), 4), confidence=round(float(p.max()), 4),
                           n_input_tokens=n_tok, status="ok" if np.isfinite(p).all() else "nan")
            except Exception as e:
                torch.cuda.empty_cache()
                row.update(status=f"error: {type(e).__name__}: {e}"[:200])
            row.update(seconds=round(time.time() - t1, 2), timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
            pd.DataFrame([row]).to_csv(PRED, mode="a", header=not os.path.exists(PRED), index=False)
            n_passes += 1
        if c == PROFILE_CONDITION and want_profile and t.get("status") == "ok":
            t1 = time.time()
            try:
                text = profile(messages(build_text(PROFILE_TASK, r.target, r.question, t["text"]), frames, r.duration_s))
            except Exception as e:
                torch.cuda.empty_cache()
                text = f"error: {type(e).__name__}"
            try:
                json_ok = isinstance(json.loads(text.strip("`").removeprefix("json")), dict)
            except ValueError:
                json_ok = False
            with open(PROFILES, "a") as f:
                f.write(json.dumps(dict(experiment_id=exp_id[c], participant_id=r.participant_id, response_id=r.response_id,
                                        target=r.target, profile=text, json_ok=json_ok, seconds=round(time.time() - t1, 2),
                                        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    if i % 10 == 0 or i == len(resp):
        print(f"{i}/{len(resp)} responses | {n_passes} passes | {time.time() - t_start:.0f}s")

d = pd.read_csv(PRED)
d = d[d.experiment_id.isin(exp_id.values())]
print(d.groupby("experiment_id").agg(n=("status", "size"), ok=("status", lambda s: (s == "ok").sum()),
                                     sec_median=("seconds", "median"), tokens_median=("n_input_tokens", "median"),
                                     score_mean=("predicted_score", "mean"), score_sd=("predicted_score", "std")).round(2).to_string())
if os.path.exists(PROFILES):
    pr = pd.read_json(PROFILES, lines=True)
    print(f"profiles: {len(pr)} | valid JSON {pr.json_ok.mean():.0%} | median {pr.seconds.median():.1f}s")
