"""Batched, resumable behaviour-feature extraction with Qwen3-VL (Task 1). Runs as a background process in Colab:

    SUBSET=all BATCH=4 nohup python /content/features_run.py > /content/features_run.log 2>&1 &

q3–q6 run first (frames from 01_prepare); q1–q2 follow as q12_frames.py finishes them. Results: results/features_raw.jsonl.
Prints progress and aggregates only.
"""
import json, os, platform, random, shutil, sys, time, zipfile
from importlib.metadata import version
import numpy as np, pandas as pd, torch
from huggingface_hub import hf_hub_download
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_lib import PROMPT_ID, ITEMS, build_prompt, parse_output

SUBSET = os.environ.get("SUBSET", "pilot")
PILOT_PARTICIPANTS = int(os.environ.get("PILOT_PARTICIPANTS", 4))
N_FRAMES = int(os.environ.get("N_FRAMES", 16))
BATCH = int(os.environ.get("BATCH", 4))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 256))
SEED = 0
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"  # same as 02_vlm
REPO, REVISION = "APAL-SEU/AVI-Personality", "5842a024473a28dd8ac2c36fcbf22d21451652ba"
ROOT, VIDEO_DIR, SPLITS = "/content/drive/MyDrive/ICT302", "/content/avi", ["Training", "Validation", "Testing"]
N_EXTRACTED = 32
RAW, RUNS = f"{ROOT}/results/features_raw.jsonl", f"{ROOT}/results/feature_runs.csv"
Q12_DONE = f"{ROOT}/logs/q12_frames_done.txt"
assert N_FRAMES in (8, 16, 32)

labels = pd.concat([pd.read_csv(hf_hub_download(REPO, f"{s}.csv", repo_type="dataset", revision=REVISION,
                                                token=os.environ.get("HF_TOKEN"), local_dir=VIDEO_DIR),
                                dtype={"id": str}).assign(split=s) for s in SPLITS]).set_index("id")
if SUBSET == "pilot":  # same participants as the pilot in 05_behaviour_features
    pids = set(random.Random(SEED).sample(sorted(labels.index[labels.split == "Testing"]), PILOT_PARTICIPANTS))
else:
    pids = set(labels.index)

GPU = torch.cuda.get_device_name(0)
DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # T4 (sm75) has no native bf16
t0 = time.time()
proc = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REV)
proc.tokenizer.padding_side = "left"  # batched generation
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=MODEL_REV, dtype=DTYPE, device_map="cuda",
                                                        attn_implementation="sdpa").eval()
print(f"{SUBSET} | {len(pids)} participants | {PROMPT_ID} | {N_FRAMES} frames | batch {BATCH} | {GPU} | load {time.time() - t0:.0f}s",
      flush=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
pd.DataFrame([dict(run_started=stamp, prompt_id=PROMPT_ID, n_frames=N_FRAMES, batch=BATCH, max_new_tokens=MAX_NEW_TOKENS,
                   subset=SUBSET, n_participants=len(pids), prompt_template=build_prompt(N_FRAMES, 0), items=json.dumps(ITEMS),
                   model=MODEL, model_revision=MODEL_REV, dtype=str(DTYPE), gpu=GPU, python=platform.python_version(),
                   torch=torch.__version__, transformers=version("transformers"), qwen_vl_utils=version("qwen-vl-utils"))
              ]).to_csv(RUNS, mode="a", header=not os.path.exists(RUNS), index=False)

def messages(text, frame_paths, duration_s):  # same video input as 02_vlm
    return [{"role": "user", "content": [
        {"type": "video", "video": [f"file://{p}" for p in frame_paths], "sample_fps": len(frame_paths) / duration_s,
         "min_pixels": 64 * 32 * 32, "max_pixels": 448 * 448},
        {"type": "text", "text": text}]}]

@torch.no_grad()
def generate(batch_msgs):
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             .replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>") for m in batch_msgs]  # fix as in 02_vlm
    images, videos, vkw = process_vision_info(batch_msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    meta = None
    if videos is not None:
        videos, meta = map(list, zip(*videos))
    inputs = proc(text=texts, images=images, videos=videos, video_metadata=meta, do_resize=False, padding=True,
                  return_tensors="pt", **vkw).to(model.device)
    ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_ids = ids[:, inputs["input_ids"].shape[1]:]
    outs = proc.batch_decode(new_ids, skip_special_tokens=True)
    n_out = (new_ids != proc.tokenizer.pad_token_id).sum(1).tolist()
    return [o.strip() for o in outs], inputs["attention_mask"].sum(1).tolist(), n_out

def done_ids():
    done = set()
    if os.path.exists(RAW):
        for l in open(RAW):
            j = json.loads(l)
            if j["status"] == "ok" and j["prompt_id"] == PROMPT_ID and j["n_frames"] == N_FRAMES and j["model_revision"] == MODEL_REV:
                done.add(j["response_id"])
    return done

def todo():
    parts = [pd.read_csv(f"{ROOT}/data/responses.csv", dtype={"participant_id": str})]
    if os.path.exists(f"{ROOT}/data/responses_q12.csv"):
        parts.append(pd.read_csv(f"{ROOT}/data/responses_q12.csv", dtype={"participant_id": str}))
    m = pd.concat(parts)
    m = m[m.participant_id.isin(pids) & (m.frames_status == "ok") & ~m.response_id.isin(done_ids())]
    return m.assign(generic=m.question <= 2).sort_values(["generic", "split", "participant_id", "question"])  # q3–q6 first

step = N_EXTRACTED // N_FRAMES
TMP = "/content/frames_run"
t_start, n_run, secs = time.time(), 0, []
while True:
    queue = todo()
    if queue.empty:
        if SUBSET == "pilot" or os.path.exists(Q12_DONE):
            break
        print("waiting for q1–q2 frames …", flush=True)
        time.sleep(300)
        continue
    remaining = len(queue)
    for b in range(0, len(queue), BATCH):
        rows = list(queue.iloc[b:b + BATCH].itertuples())
        shutil.rmtree(TMP, ignore_errors=True)
        batch_msgs = []
        for j, r in enumerate(rows):
            zipfile.ZipFile(f"{ROOT}/data/frames/{r.response_id}.zip").extractall(f"{TMP}/{j}")
            frames = sorted(f"{TMP}/{j}/{f}" for f in os.listdir(f"{TMP}/{j}"))[step // 2::step]  # same subset as 02_vlm
            batch_msgs.append(messages(build_prompt(len(frames), r.duration_s), frames, r.duration_s))
        t1 = time.time()
        try:
            results = list(zip(*generate(batch_msgs)))
        except torch.cuda.OutOfMemoryError:  # fall back to one video at a time
            torch.cuda.empty_cache()
            results = []
            for msg in batch_msgs:
                try:
                    results.append(tuple(x[0] for x in generate([msg])))
                except Exception as e:
                    torch.cuda.empty_cache()
                    results.append(e)
        except Exception as e:
            torch.cuda.empty_cache()
            results = [e] * len(rows)
        per_video = (time.time() - t1) / len(rows)
        with open(RAW, "a") as f:
            for r, res in zip(rows, results):
                row = dict(response_id=r.response_id, participant_id=r.participant_id, split=r.split, question=int(r.question),
                           prompt_id=PROMPT_ID, n_frames=N_FRAMES, batch=len(rows), model=MODEL, model_revision=MODEL_REV)
                if isinstance(res, Exception):
                    row.update(output="", json_ok=False, n_valid=0, status=f"error: {type(res).__name__}: {res}"[:200])
                else:
                    out, n_in, n_out = res
                    vals, ok = parse_output(out, N_FRAMES)
                    row.update(output=out, json_ok=ok, n_valid=sum(v is not None for v in vals.values()), n_input_tokens=int(n_in),
                               n_new_tokens=int(n_out), status="ok")
                row.update(seconds=round(per_video, 2), timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
                f.write(json.dumps(row) + "\n")
        n_run += len(rows)
        secs.append(per_video)
        if n_run % 40 < BATCH or b + BATCH >= len(queue):
            rate = np.median(secs[-50:])
            print(f"{n_run} done this run | {remaining - b - len(rows)} left in queue | {rate:.1f}s/video | "
                  f"ETA {(remaining - b - len(rows)) * rate / 3600:.1f} h | {time.time() - t_start:.0f}s", flush=True)

raw = pd.read_json(RAW, lines=True, dtype={"participant_id": str})
raw = raw[(raw.prompt_id == PROMPT_ID) & (raw.n_frames == N_FRAMES) & raw.participant_id.isin(pids)].drop_duplicates("response_id", keep="last")
print(f"FINISHED | videos {len(raw)} | ok {(raw.status == 'ok').mean():.0%} | valid JSON {raw.json_ok.mean():.0%} | "
      f"valid items {raw.n_valid.mean():.1f}/{len(ITEMS)} | median {raw.seconds.median():.1f}s/video | {time.time() - t_start:.0f}s", flush=True)
