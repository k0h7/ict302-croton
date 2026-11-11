# Full run, step 1 (background, CPU): download all q1–q2 videos and extract 32 frames each → Drive. Resumable.
import io, json, os, subprocess, time, zipfile
import cv2, pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

REPO = "APAL-SEU/AVI-Personality"
REVISION = "5842a024473a28dd8ac2c36fcbf22d21451652ba"
ROOT = "/content/drive/MyDrive/ICT302"
VIDEO_DIR = "/content/avi"
SPLITS = ["Training", "Validation", "Testing"]
N_EXTRACTED, FRAME_LONG_SIDE = 32, 448
TOKEN = os.environ["HF_TOKEN"]

labels = pd.concat([pd.read_csv(hf_hub_download(REPO, f"{s}.csv", repo_type="dataset", revision=REVISION, token=TOKEN,
                                                local_dir=VIDEO_DIR), dtype={"id": str}).assign(split=s) for s in SPLITS]).set_index("id")

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,avg_frame_rate",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = map(int, v["avg_frame_rate"].split("/"))
    return dict(duration_s=round(float(info["format"]["duration"]), 2), fps=round(num / den, 2) if den else None,
                width=v["width"], height=v["height"], has_audio=any(s["codec_type"] == "audio" for s in info["streams"]))

def extract_frames(path, n, long_side):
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

META_Q12 = f"{ROOT}/data/responses_q12.csv"
old = pd.read_csv(META_Q12, dtype={"participant_id": str}) if os.path.exists(META_Q12) else pd.DataFrame(columns=["response_id"])
resp12 = pd.DataFrame([dict(response_id=f"{p}_q{q}", participant_id=p, split=labels.at[p, "split"], question=q,
                            video=f"{labels.at[p, 'split']}/{p}_q{q}_generic.mp4") for p in sorted(labels.index) for q in [1, 2]])
todo = resp12[~resp12.response_id.isin(old.response_id)]
t0 = time.time()
snapshot_download(REPO, repo_type="dataset", revision=REVISION, token=TOKEN, local_dir=VIDEO_DIR, allow_patterns=list(todo.video))
print(f"{len(todo)} to process | download {time.time() - t0:.0f}s", flush=True)

new, t0 = [], time.time()
def save():
    pd.concat([old, pd.DataFrame(new)]).to_csv(META_Q12 + ".tmp", index=False)
    os.replace(META_Q12 + ".tmp", META_Q12)  # atomic, the GPU job reads this file

for r in todo.itertuples():
    path, row = f"{VIDEO_DIR}/{r.video}", r._asdict()
    row.pop("Index")
    try:
        row.update(probe(path), size_mb=round(os.path.getsize(path) / 1e6, 2))
        frames = extract_frames(path, N_EXTRACTED, FRAME_LONG_SIDE)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for i, b in enumerate(frames):
                z.writestr(f"{i:02d}.jpg", b)
        zpath = f"{ROOT}/data/frames/{r.response_id}.zip"
        with open(zpath + ".tmp", "wb") as f:
            f.write(buf.getvalue())
        os.replace(zpath + ".tmp", zpath)
        row.update(n_frames=len(frames), frames_status="ok" if len(frames) == N_EXTRACTED else f"only {len(frames)} frames")
    except Exception as e:
        row.update(frames_status=f"error: {type(e).__name__}: {e}"[:200])
    new.append(row)
    if len(new) % 25 == 0:
        save()
        print(f"{len(new)}/{len(todo)} | {time.time() - t0:.0f}s", flush=True)
save()
m = pd.read_csv(META_Q12)
print(f"DONE {len(new)} new in {time.time() - t0:.0f}s | total {len(m)} | frames ok {(m.frames_status == 'ok').sum()}", flush=True)
open(f"{ROOT}/logs/q12_frames_done.txt", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
