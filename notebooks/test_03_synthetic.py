"""End-to-end test of 03_evaluate.py on synthetic data (no real data, Colab and Hugging Face stubbed out).

Plants a signal (TV16 strong, V16 weak, T none) and checks that the notebook recovers it.
Run locally:  uv run --with numpy --with pandas --with scipy --with scikit-learn --with matplotlib --with huggingface_hub python notebooks/test_03_synthetic.py
"""
import sys, types, re, pathlib, tempfile, numpy as np, pandas as pd
S = pathlib.Path(tempfile.mkdtemp())
ROOT = S / "drive"
colab = types.ModuleType("google.colab")
colab.drive = types.SimpleNamespace(mount=lambda *a, **k: None)
colab.userdata = types.SimpleNamespace(get=lambda k: "x")
sys.modules["google"] = types.ModuleType("google"); sys.modules["google.colab"] = colab
import huggingface_hub
huggingface_hub.hf_hub_download = lambda repo, fn, **k: str(S / "labels" / fn)
rng = np.random.default_rng(1)
(S / "labels").mkdir(exist_ok=True)
ids_all = []
for split, n in [("Training", 452), ("Validation", 64), ("Testing", 130)]:
    ids = [rng.bytes(12).hex() for _ in range(n)]; ids_all += [(i, split) for i in ids]
    df = pd.DataFrame({"id": ids, "gender": rng.integers(1, 4, n), "age": rng.uniform(20, 60, n), "work_experience": rng.uniform(0, 30, n),
                       "education": rng.integers(1, 8, n), "english_proficiency": rng.integers(1, 7, n), "accent_strength": rng.uniform(1, 5, n)})
    for t in "HEXACO":
        df[f"{t}_self"] = rng.uniform(1, 5, n); df[f"g_{t}_observer"] = rng.uniform(1, 5, n)
    for t in "HXAC":
        df[f"p_{t}_observer"] = rng.uniform(1, 5, n)
    for c in ["Integr", "Colleg", "Soc_vers", "dev_orient", "hirea"]:
        df[f"mean_rating_{c}"] = df.p_H_observer * .5 + rng.normal(0, .5, n)
    df.loc[0, "mean_rating_Integr"] = np.nan
    df.to_csv(S / "labels" / f"{split}.csv", index=False)
lab = pd.concat([pd.read_csv(S / "labels" / f"{s}.csv", dtype={"id": str}) for s in ["Training", "Validation", "Testing"]]).set_index("id")
rows = []
for cond, sig in [("T", 0.0), ("V16", 0.3), ("TV16", 0.8)]:
    exp = f"{cond}_p1_Qwen3-VL-4B-Instruct"
    (ROOT / "results" / "emb" / exp).mkdir(parents=True, exist_ok=True)
    for pid, split in ids_all:
        for q, t in {3: "H", 4: "X", 5: "A", 6: "C"}.items():
            y = lab.at[pid, f"p_{t}_observer"]; rid = f"{pid}_q{q}"
            e = rng.normal(size=32); e[0] += sig * y
            np.save(ROOT / "results" / "emb" / exp / f"{rid}.npy", e.astype(np.float16))
            rows.append(dict(experiment_id=exp, participant_id=pid, split=split, question=q, response_id=rid, target=t,
                             predicted_score=np.clip(sig * y + (1 - sig) * 3 + rng.normal(0, .5), 1, 5), status="ok"))
rows.append({**rows[0], "status": "error: x"})
pd.DataFrame(rows).to_csv(ROOT / "results" / "predictions.csv", index=False)
src = (pathlib.Path(__file__).parent / "03_evaluate.py").read_text()
cells = [c for c in re.split(r"^# %%", src, flags=re.M)[1:] if not c.startswith(" [markdown]")]
g = {}
for c in cells:
    c = c.replace('"/content/drive/MyDrive/ICT302"', repr(str(ROOT))).replace('"/content/avi"', repr(str(S / "labels"))).replace("N_PERM = 5000", "N_PERM = 300")
    exec(compile(c, "03_evaluate", "exec"), g)
h1 = pd.read_csv(ROOT / "eval" / "h1_metrics.csv")
z = h1[(h1.analysis == "zero_shot") & (h1.label == "observer_p") & (h1.eval_set == "test")].groupby("condition").r.mean()
rd = h1[(h1.analysis == "ridge") & (h1.label == "observer_p")].groupby("condition").r.mean()
assert z["TV16"] > 0.6 and abs(z["T"]) < 0.2, z
assert rd["TV16"] > 0.6 and abs(rd["T"]) < 0.25, rd
q = h1[(h1.analysis == "zero_shot") & (h1.label == "observer_p") & (h1.eval_set == "test")].groupby("condition").q_fdr.max()
assert q["TV16"] < 0.05 and q["T"] > 0.05, q
assert "q_fdr" in pd.read_csv(ROOT / "eval" / "h2b_metrics.csv")
print("SYNTHETIC END-TO-END OK", z.round(2).to_dict(), rd.round(2).to_dict(), "max q TV16/T:", q.round(3).to_dict())
