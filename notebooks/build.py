"""Build the Colab notebooks (*.ipynb) from the percent-format sources (*.py).

The .py files are the source of truth: edit them, then run `python3 notebooks/build.py`.
Cells start with `# %%`; `# %% [markdown]` cells have their `# ` prefixes stripped.
A line `#@include name.py` becomes `%%writefile /content/name.py` plus that file's content, so helper scripts have one source.
A line `#@cells 0X_name.py` inlines all cells of another source (optionally `| old => new` replaces text in them),
so the full pipeline notebook reuses the step notebooks instead of copying them.
"""
import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent

def parse(src):
    cells = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("#@cells "):
            name, *subs = [s.strip() for s in line.split(maxsplit=1)[1].split("|")]
            inner = parse(HERE / name)
            for sub in subs:
                old, new = [s.strip() for s in sub.split("=>")]
                assert any(old in l for c in inner for l in c["lines"]), f"{name}: '{old}' not found"
                for c in inner:
                    c["lines"] = [l.replace(old, new) for l in c["lines"]]
            cells += inner
            cells.append(None)  # lines after the directive need a new `# %%` marker
        elif line.startswith("# %%"):
            cells.append({"md": "[markdown]" in line, "lines": []})
        elif line.startswith("#@include ") and cells and cells[-1]:
            name = line.split(maxsplit=1)[1].strip()
            cells[-1]["lines"] += [f"%%writefile /content/{name}"] + (HERE / name).read_text(encoding="utf-8").splitlines()
        elif cells and cells[-1]:
            cells[-1]["lines"].append(line)
    return [c for c in cells if c]

for src in sorted(HERE.glob("[0-9][0-9]_*.py")):
    nb_cells = []
    for c in parse(src):
        text = "\n".join(re.sub(r"^# ?", "", l) if c["md"] else l for l in c["lines"]).strip("\n")
        if c["md"]:
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
        else:
            nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text})
    gpu = "evaluate" not in src.stem
    meta = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    if gpu:
        meta.update(accelerator="GPU", colab={"provenance": [], "gpuType": "T4"})
    if not nb_cells:  # e.g. single-cell paste files without `# %%` markers
        continue
    nb = {"cells": nb_cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}
    src.with_suffix(".ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{src.with_suffix('.ipynb').name}: {len(nb_cells)} cells")
