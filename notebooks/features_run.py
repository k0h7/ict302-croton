"""Per-frame behaviour annotation with Qwen3-VL (Task 1, prompt f4). Batched and resumable; runs as a background process in Colab:

    SUBSET=all nohup python /content/features_run.py > /content/features_run.log 2>&1 &

Each video: N_FRAMES frames (same subset as 02_vlm), each frame asked on its own, all frames of VIDEOS_PER_BATCH videos in one batch.
q3–q6 run first (frames from 01_prepare); q1–q2 follow as q12_frames.py finishes them.
Results: results/features_raw.jsonl, one row per video, `output` = JSON list of per-frame answers. Prints aggregates only.
"""
import json, os, platform, random, shutil, sys, time, zipfile
from importlib.metadata import version
import numpy as np, pandas as pd, torch
from huggingface_hub import hf_hub_download
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_lib import PROMPT_ID, PROMPT_TEXT, FRAME_ITEMS, parse_frame

SUBSET = os.environ.get("SUBSET", "pilot")
PILOT_PARTICIPANTS = int(os.environ.get("PILOT_PARTICIPANTS", 4))
N_FRAMES = int(os.environ.get("N_FRAMES", 8))
VIDEOS_PER_BATCH = int(os.environ.get("VIDEOS_PER_BATCH", 2))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 72))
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
print(f"{SUBSET} | {len(pids)} participants | {PROMPT_ID} | {N_FRAMES} frames/video | {VIDEOS_PER_BATCH} video(s)/batch | "
      f"{GPU} | load {time.time() - t0:.0f}s", flush=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
pd.DataFrame([dict(run_started=stamp, prompt_id=PROMPT_ID, n_frames=N_FRAMES, videos_per_batch=VIDEOS_PER_BATCH,
                   max_new_tokens=MAX_NEW_TOKENS, subset=SUBSET, n_participants=len(pids), prompt_template=PROMPT_TEXT,
                   model=MODEL, model_revision=MODEL_REV, dtype=str(DTYPE), gpu=GPU, python=platform.python_version(),
                   torch=torch.__version__, transformers=version("transformers"), qwen_vl_utils=version("qwen-vl-utils"))
              ]).to_csv(RUNS, mode="a", header=not os.path.exists(RUNS), index=False)

def frame_msg(path):
    return [{"role": "user", "content": [
        {"type": "image", "image": f"file://{path}", "min_pixels": 64 * 32 * 32, "max_pixels": 448 * 448},
        {"type": "text", "text": PROMPT_TEXT}]}]

@torch.no_grad()
def generate(paths):
    msgs = [frame_msg(p) for p in paths]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    images, _ = process_vision_info(msgs, image_patch_size=16)
    inputs = proc(text=texts, images=images, do_resize=False, padding=True, return_tensors="pt").to(model.device)
    ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_ids = ids[:, inputs["input_ids"].shape[1]:]
    return [o.strip() for o in proc.batch_decode(new_ids, skip_special_tokens=True)]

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
    for b in range(0, len(queue), VIDEOS_PER_BATCH):
        rows = list(queue.iloc[b:b + VIDEOS_PER_BATCH].itertuples())
        shutil.rmtree(TMP, ignore_errors=True)
        paths = []
        for j, r in enumerate(rows):
            zipfile.ZipFile(f"{ROOT}/data/frames/{r.response_id}.zip").extractall(f"{TMP}/{j}")
            paths.append(sorted(f"{TMP}/{j}/{f}" for f in os.listdir(f"{TMP}/{j}"))[step // 2::step])  # same subset as 02_vlm
        t1 = time.time()
        try:
            flat = generate([p for ps in paths for p in ps])
            results, k = [], 0
            for ps in paths:
                results.append(flat[k:k + len(ps)])
                k += len(ps)
        except Exception as e:  # incl. out of memory: record the error, the video is retried on the next run
            torch.cuda.empty_cache()
            results = [e] * len(rows)
        per_video = (time.time() - t1) / len(rows)
        with open(RAW, "a") as f:
            for r, ps, res in zip(rows, paths, results):
                row = dict(response_id=r.response_id, participant_id=r.participant_id, split=r.split, question=int(r.question),
                           prompt_id=PROMPT_ID, n_frames=len(ps), model=MODEL, model_revision=MODEL_REV)
                if isinstance(res, Exception):
                    row.update(output="[]", frames_json_ok=0, n_valid=0, status=f"error: {type(res).__name__}: {res}"[:200])
                else:
                    parsed = [parse_frame(o) for o in res]
                    row.update(output=json.dumps(res), frames_json_ok=sum(ok for _, ok in parsed),
                               n_valid=sum(v is not None for vals, _ in parsed for v in vals.values()), status="ok")
                row.update(seconds=round(per_video, 2), timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
                f.write(json.dumps(row) + "\n")
        n_run += len(rows)
        secs.append(per_video)
        left = remaining - b - len(rows)
        if n_run % 40 < VIDEOS_PER_BATCH or left == 0:
            rate = np.median(secs[-50:])
            print(f"{n_run} done this run | {left} left in queue | {rate:.1f}s/video | ETA {left * rate / 3600:.1f} h | "
                  f"{time.time() - t_start:.0f}s", flush=True)

raw = pd.read_json(RAW, lines=True, dtype={"participant_id": str})
raw = raw[(raw.prompt_id == PROMPT_ID) & (raw.n_frames == N_FRAMES) & raw.participant_id.isin(pids)].drop_duplicates("response_id", keep="last")
ok = raw[raw.status == "ok"]
print(f"FINISHED | videos {len(raw)} | ok {len(ok) / max(len(raw), 1):.0%} | frames with valid JSON "
      f"{ok.frames_json_ok.sum() / max(ok.n_frames.sum(), 1):.0%} | valid labels {ok.n_valid.sum() / max(ok.n_frames.sum() * len(FRAME_ITEMS), 1):.0%} | "
      f"median {raw.seconds.median():.1f}s/video | {time.time() - t_start:.0f}s", flush=True)
