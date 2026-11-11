"""Behaviour features, prompt f4: the model annotates each frame on its own; we turn the per-frame labels into video features.

Why per frame: with all 16 frames in one prompt, f1 (frequency words) gave the same level for every pilot video on 7 of 15 items,
and f2 (frame counts) gave only 0 or all frames. Single-image questions are what the model does reliably; shares and change rates
are then computed by us, so they are exact and reproducible.
f3 (16 frames, 8 items) was the per-frame pilot; f4 drops face_visible and lean (one value in almost every pilot frame) and
uses 8 frames per video, so the full run fits on one T4 overnight.
"""
import json, re
import numpy as np, pandas as pd

PROMPT_ID = "f4"
NOT_OBS = "not_observable"
FRAME_ITEMS = {  # per-frame label: (allowed values, what to look at)
    "smiling": (["yes", "no"], "is the candidate smiling (corners of the mouth raised)"),
    "gaze": (["camera", "left", "right", "up", "down", "eyes_closed"],
             "where the candidate's eyes are looking (left and right as seen in the image)"),
    "head": (["frontal", "turned_left", "turned_right", "tilted", "down", "up"],
             "the position of the head (left and right as seen in the image)"),
    "hands_visible": (["yes", "no"], "is at least one hand visible"),
    "gesturing": (["yes", "no"], "is a hand raised in front of the body as in a gesture, rather than resting"),
    "self_touch": (["yes", "no"], "is a hand touching the candidate's own face, hair or neck"),
}

PROMPT = """This is one frame from a candidate's answer in an asynchronous video job interview.
Describe only what is visible in this frame. Do not infer personality, emotions, mental states or intentions, and do not judge appearance, age, gender or ethnicity.
If an item cannot be judged in this frame, answer "not_observable".
Reply with one JSON object only, no other text, with exactly these keys:

{items}"""
PROMPT_TEXT = PROMPT.format(items="\n".join(
    f'"{k}": {q}. Allowed: ' + ", ".join(f'"{v}"' for v in lv + [NOT_OBS]) for k, (lv, q) in FRAME_ITEMS.items()))

def norm(v):
    return re.sub(r"[\s\-]+", "_", str(v).strip().lower())

def parse_frame(text):
    """Model text for one frame → ({item: value | NOT_OBS | None}, json_ok). Missing or invalid values become None."""
    raw, json_ok = {}, False
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                raw, json_ok = obj, True
        except ValueError:
            pass
    if not json_ok:  # salvage "key": "value" pairs from broken JSON
        raw = dict(re.findall(r'"(\w+)"\s*:\s*"([^"]*)"', text or ""))
    vals = {}
    for k, (lv, _) in FRAME_ITEMS.items():
        v = norm(raw.get(k, ""))
        vals[k] = v if v in lv or v == NOT_OBS else None
    return vals, json_ok

# Video-level features from the frame labels (shares are over the frames where the item was observable)
SHARES = {  # feature: (item, value)
    "smile": ("smiling", "yes"),
    "gaze_camera": ("gaze", "camera"),
    "gaze_down": ("gaze", "down"),
    "gaze_side": ("gaze", ("left", "right")),
    "gaze_up": ("gaze", "up"),
    "head_frontal": ("head", "frontal"),
    "head_down": ("head", "down"),
    "head_tilted": ("head", "tilted"),
    "hands_visible": ("hands_visible", "yes"),
    "gesture": ("gesturing", "yes"),
    "self_touch": ("self_touch", "yes"),
}
CHANGES = {"gaze_change": "gaze", "head_change": "head"}  # share of neighbouring frame pairs that differ
FEATURE_COLS = list(SHARES) + list(CHANGES)
RATE_COLS = [f"{k}_not_observable_rate" for k in FRAME_ITEMS]

def video_features(outputs):
    """List of per-frame model texts (time order) → (feature dict, n_frames_json_ok, n_valid_labels)."""
    frames = [parse_frame(o) for o in outputs]
    labels = pd.DataFrame([v for v, _ in frames])
    feat = {}
    for f, (item, val) in SHARES.items():
        x = labels[item][labels[item].notna() & (labels[item] != NOT_OBS)]
        feat[f] = float(x.isin(val if isinstance(val, tuple) else [val]).mean()) if len(x) else np.nan
    for f, item in CHANGES.items():
        x = labels[item].where(labels[item] != NOT_OBS)
        pairs = [(a, b) for a, b in zip(x[:-1], x[1:]) if isinstance(a, str) and isinstance(b, str)]
        feat[f] = float(np.mean([a != b for a, b in pairs])) if pairs else np.nan
    for item in FRAME_ITEMS:
        x = labels[item].dropna()
        feat[f"{item}_not_observable_rate"] = float((x == NOT_OBS).mean()) if len(x) else np.nan
    return feat, sum(ok for _, ok in frames), int(labels.notna().sum().sum())

def response_table(raw):
    """One row per video (raw.output holds the JSON list of per-frame texts)."""
    rows = []
    for r in raw.itertuples():
        feat, n_ok, n_valid = video_features(json.loads(r.output))
        rows.append(dict(response_id=r.response_id, participant_id=r.participant_id, frames_json_ok=n_ok, n_valid=n_valid, **feat))
    return pd.DataFrame(rows)

def participant_table(resp, split):
    """Mean over a participant's videos. Features never observable for a participant are filled with the Training-split median
    (no Validation/Testing information is used; overall median if there is no Training data)."""
    g = resp.groupby("participant_id")
    part = g[FEATURE_COLS + RATE_COLS].mean()
    part.insert(0, "n_videos", g.size())
    train = part.index.isin(split.index[split == "Training"])
    med = part.loc[train, FEATURE_COLS].median() if train.any() else part[FEATURE_COLS].median()
    part["n_items_filled"] = part[FEATURE_COLS].isna().sum(axis=1)
    part[FEATURE_COLS] = part[FEATURE_COLS].fillna(med)
    return part

def describe(resp):
    """Aggregate spread per feature across videos (no single-video values)."""
    x = resp[FEATURE_COLS]
    return pd.DataFrame({"observable": x.notna().mean().map("{:.0%}".format), "distinct": x.nunique(),
                         "mean": x.mean().round(2), "sd": x.std().round(2)})

# self-check on made-up outputs (no real data involved)
_v, _j = parse_frame('```json\n{"smiling": "Yes", "gaze": "eyes closed", "head": "sideways", '
                     '"hands_visible": "no", "gesturing": "not_observable", "self_touch": "no"}\n```')
assert _j and _v["smiling"] == "yes" and _v["gaze"] == "eyes_closed" and _v["head"] is None and _v["gesturing"] == NOT_OBS
_outs = [json.dumps(dict(smiling=s, gaze=g, head="frontal", hands_visible="no", gesturing=NOT_OBS, self_touch=NOT_OBS)) for s, g in [("yes", "camera"), ("no", "camera"), ("no", "down"), ("yes", "left")]]
_f, _n, _ = video_features(_outs)
assert _f["smile"] == 0.5 and _f["gaze_camera"] == 0.5 and _f["gaze_side"] == 0.25 and abs(_f["gaze_change"] - 2 / 3) < 1e-9
assert np.isnan(_f["gesture"]) and _f["gesturing_not_observable_rate"] == 1 and _f["head_change"] == 0 and _n == 4
