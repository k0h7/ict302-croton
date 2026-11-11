"""End-to-end test of 04_client_figures.py on synthetic data (runs the 03 cells first, as in the notebook).

Run locally:  python notebooks/test_04_synthetic.py   (needs numpy, pandas, scipy, scikit-learn, matplotlib, huggingface_hub)
"""
import json, pathlib, re, runpy, sys
import pandas as pd

here = pathlib.Path(__file__).parent
sys.argv = ["test_03_synthetic.py"]
g3 = runpy.run_path(str(here / "test_03_synthetic.py"))  # builds synthetic data and runs every 03 cell
ROOT = g3["ROOT"]
pred = pd.read_csv(ROOT / "results" / "predictions.csv", dtype={"participant_id": str})
resp = pred.drop_duplicates("response_id")[["response_id", "participant_id", "split", "question", "target"]].assign(frames_status="ok")
(ROOT / "data").mkdir(exist_ok=True)
resp.to_csv(ROOT / "data" / "responses.csv", index=False)
with open(ROOT / "data" / "transcripts.jsonl", "w") as f:
    for r in resp.response_id:
        f.write(json.dumps(dict(response_id=r, text="word " * 50, status="ok")) + "\n")
with open(ROOT / "results" / "profiles.jsonl", "w") as f:
    f.write(json.dumps(dict(response_id=resp.response_id.iat[0], json_ok=True)) + "\n")

# re-run the 03 cells to get their globals, then the 04 cells on top
src3 = (here / "03_evaluate.py").read_text(encoding="utf-8")
src4 = (here / "04_client_figures.py").read_text(encoding="utf-8")
g = {}
for src, tag in [(src3, "03"), (src4, "04")]:
    for c in [c for c in re.split(r"^# %%", src, flags=re.M)[1:] if not c.startswith(" [markdown]")]:
        c = (c.replace('"/content/drive/MyDrive/ICT302"', repr(str(ROOT))).replace('"/content/avi"', repr(str(g3["S"] / "labels")))
              .replace("N_PERM = 5000", "N_PERM = 200").replace("SHOW_PLOTS = True", "SHOW_PLOTS = False"))
        exec(compile(c, tag, "exec"), g)
acc = pd.read_csv(ROOT / "eval" / "client" / "accuracy_all.csv")
z = acc[acc.method == "zero_shot"].groupby("condition").accuracy.mean()
assert z["TV16"] > 0.7 and abs(z["T"] - 0.5) < 0.1, z  # planted signal: TV16 strong, T none
for f in ["table1_pipeline.csv", "table2_ground_truth_vs_model.csv", "table3_headline.csv", "table4_competencies.csv",
          "fig_client_accuracy.png", "fig_client_correlation.png", "fig_client_scatter.png", "fig_client_distributions.png",
          "fig_client_competencies.png"]:
    assert (ROOT / "eval" / "client" / f).exists(), f
print("04 SYNTHETIC OK | zero-shot high/low accuracy:", z.round(2).to_dict(), "| out:", ROOT / "eval" / "client")
