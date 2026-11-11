"""Behaviour-feature schema (prompt f2), parser and aggregation. Shared by 05_behaviour_features and features_run.py.

f2 asks for frame counts instead of frequency words: f1 (pilot, 2026-10-26) gave the same level for every video on 7 of 15 items.
"""
import json, re
import numpy as np, pandas as pd

PROMPT_ID = "f2"
NOT_OBS = "not_observable"
# kind: "frames" = number of frames with the behaviour (0..n), "pairs" = neighbouring frame pairs with a clear change (0..n-1),
# list = ordinal levels low → high, ("nominal", list) = unordered levels
ITEMS = {
    "face_visible": ("frames", "frames in which the candidate's face is clearly visible (not cut off, turned away or covered)"),
    "smile": ("frames", "frames in which the candidate smiles (corners of the mouth raised)"),
    "camera_gaze": ("frames", "frames in which the candidate looks into the camera"),
    "gaze_change": ("pairs", "pairs in which the direction of gaze changes"),
    "gaze_away_direction": (("nominal", ["down", "sideways", "up", "mixed", "rarely_away"]),
                            "where the candidate mostly looks when not looking into the camera"),
    "expression_change": ("pairs", "pairs in which the facial expression changes (eyebrows, eyes, mouth), apart from speaking movements"),
    "head_change": ("pairs", "pairs in which the position or angle of the head clearly changes (turn, tilt or nod)"),
    "head_movement_size": (["small", "moderate", "large"], "how large the head movements are overall"),
    "hands_visible": ("frames", "frames in which at least one hand is visible"),
    "gesture": ("frames", 'frames in which a hand is raised or moving in a gesture rather than resting; "not_observable" if the '
                          "hands are never visible"),
    "gesture_size": (["small", "moderate", "large"], 'how large the gestures are, from finger movements to whole-arm movements; '
                                                     '"not_observable" if there are no gestures or the hands are never visible'),
    "self_touch": ("frames", 'frames in which the candidate touches their own face, hair or neck; "not_observable" if the hands '
                             "are never visible"),
    "lean_forward": ("frames", "frames in which the upper body leans towards the camera"),
    "lean_back": ("frames", "frames in which the upper body leans back, away from the camera"),
    "body_change": ("pairs", "pairs in which the shoulders or torso clearly shift position (shifting, swaying or rocking)"),
}
NOMINAL = {k: v[0][1] for k, v in ITEMS.items() if isinstance(v[0], tuple)}
LEVELS = {k: v[0] for k, v in ITEMS.items() if isinstance(v[0], list)}
COUNTS = {k: v[0] for k, v in ITEMS.items() if v[0] in ("frames", "pairs")}

PROMPT = """These {n} frames are sampled evenly, in time order, from one candidate's answer in an asynchronous video job interview ({duration:.0f} seconds in total).

Count the candidate's observable nonverbal behaviour. Look at every frame.
Rules:
- Describe only what can be seen. Do not infer personality, emotions, mental states or intentions, and do not judge appearance, age, gender or ethnicity.
- "frames" items: the number of frames, from 0 to {n}, in which the behaviour is visible.
- "pairs" items: compare each frame with the next one and give the number of neighbouring pairs, from 0 to {m}, with a clear change.
- Other items: one of the allowed words.
- If an item cannot be judged from these frames, answer "not_observable".
- Reply with one JSON object only, no other text, with exactly these keys. Write numbers without quotes.

{items}"""

def build_prompt(n, duration):
    lines = []
    for k, (kind, q) in ITEMS.items():
        if kind == "frames":
            allowed = f'0 to {n}, or "{NOT_OBS}"'
        elif kind == "pairs":
            allowed = f'0 to {n - 1}, or "{NOT_OBS}"'
        else:
            allowed = ", ".join(f'"{v}"' for v in (kind[1] if isinstance(kind, tuple) else kind) + [NOT_OBS])
        tag = f" ({kind})" if kind in ("frames", "pairs") else ""
        lines.append(f'"{k}"{tag}: {q}. Allowed: {allowed}')
    return PROMPT.format(n=n, m=n - 1, duration=duration, items="\n".join(lines))

def norm(v):
    return re.sub(r"[\s\-]+", "_", str(v).strip().lower())

def parse_output(text, n):
    """Model text → ({item: share 0–1 (counts) | level | NOT_OBS | None}, json_ok). Counts become shares of frames (or of pairs)."""
    raw, json_ok = {}, False
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                raw, json_ok = obj, True
        except ValueError:
            pass
    if not json_ok:  # salvage "key": value pairs from broken JSON (e.g. cut off at max_new_tokens)
        raw = dict(re.findall(r'"(\w+)"\s*:\s*"?([\w\.\- ]+?)"?\s*(?=[,}\n]|$)', text or ""))
    vals = {}
    for k in ITEMS:
        v = raw.get(k)
        if v is None:
            vals[k] = None
        elif norm(v) == NOT_OBS:
            vals[k] = NOT_OBS
        elif k in COUNTS:
            top = n if COUNTS[k] == "frames" else n - 1
            try:
                x = float(v)
            except (TypeError, ValueError):
                x = None
            vals[k] = x / top if x is not None and x == int(x) and 0 <= x <= top else None
        else:
            v = norm(v)
            vals[k] = v if v in LEVELS.get(k, NOMINAL.get(k, [])) else None
    return vals, json_ok

FEATURE_COLS = [k for k in ITEMS if k not in NOMINAL] + [f"{k}_{lev}" for k, levs in NOMINAL.items() for lev in levs]
RATE_COLS = [f"{k}_not_observable_rate" for k in ITEMS]

def response_table(raw):
    """One row per video: count shares / ordinal codes (NaN = not observable or invalid), nominal one-hot, not-observable flags."""
    rows = []
    for r in raw.itertuples():
        vals, ok = parse_output(r.output, int(r.n_frames))
        row = dict(response_id=r.response_id, participant_id=r.participant_id, json_ok=ok,
                   n_valid=sum(v is not None for v in vals.values()))
        for k in ITEMS:
            v = vals[k]
            seen = v is not None and v != NOT_OBS
            if k in NOMINAL:
                row.update({f"{k}_{lev}": float(v == lev) if seen else np.nan for lev in NOMINAL[k]})
            elif k in LEVELS:
                row[k] = LEVELS[k].index(v) if seen else np.nan
            else:
                row[k] = v if seen else np.nan
            row[f"{k}_not_observable_rate"] = float(v == NOT_OBS) if v is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def participant_table(resp, split):
    """Mean over a participant's videos where the item was observable. Items never observable for a participant are filled
    with the Training-split median (no Validation/Testing information is used; overall median if there is no Training data)."""
    g = resp.groupby("participant_id")
    part = g[FEATURE_COLS + RATE_COLS].mean()
    part.insert(0, "n_videos_json_ok", g.json_ok.sum())
    part.insert(0, "n_videos", g.size())
    train = part.index.isin(split.index[split == "Training"])
    med = part.loc[train, FEATURE_COLS].median() if train.any() else part[FEATURE_COLS].median()
    part["n_items_filled"] = part[FEATURE_COLS].isna().sum(axis=1)
    part[FEATURE_COLS] = part[FEATURE_COLS].fillna(med)
    return part

def describe(resp):
    """Aggregate spread per item across videos (no single-video values)."""
    out = []
    for k in ITEMS:
        cols = [f"{k}_{lev}" for lev in NOMINAL[k]] if k in NOMINAL else [k]
        x = resp[cols]
        out.append(dict(item=k, observable=f"{x.notna().all(axis=1).mean():.0%}",
                        distinct=int(x.dropna().drop_duplicates().shape[0]),
                        mean=round(float(x.mean().iloc[0]), 2) if k not in NOMINAL else "",
                        sd=round(float(x.std().iloc[0]), 2) if k not in NOMINAL else ""))
    return pd.DataFrame(out).set_index("item")

# self-check on made-up outputs (no real data involved)
_v, _j = parse_output('```json\n{"smile": 4, "camera_gaze": "16", "gaze_change": 15, "gesture": "not_observable", '
                      '"head_movement_size": "Large", "gaze_away_direction": "down", "lean_back": 17}\n```', 16)
assert _j and _v["smile"] == 0.25 and _v["camera_gaze"] == 1 and _v["gaze_change"] == 1 and _v["gesture"] == NOT_OBS
assert _v["head_movement_size"] == "large" and _v["gaze_away_direction"] == "down" and _v["lean_back"] is None and _v["face_visible"] is None
_v, _j = parse_output('{"smile": 8, "gesture_size": "huge", "self_touch": "not_observable", "body_ch', 16)
assert not _j and _v["smile"] == 0.5 and _v["gesture_size"] is None and _v["self_touch"] == NOT_OBS and _v["body_change"] is None
