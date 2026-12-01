"""Visualize differences at tested, budget-feasible settings and paired error correlations."""
import argparse
import csv
import json
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def read_csv(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def plot(folder):
    meta = json.loads((folder / "summary.json").read_text())
    deadlines, budgets = meta["deadlines_ms"], meta["mean_budgets_bytes"]
    gains = np.full((len(budgets), len(deadlines)), np.nan)
    for r in read_csv(folder / "fqi_vs_large.csv"):
        if r["both_within_budget"] == "True":
            gains[budgets.index(int(r["budget_bytes"])), deadlines.index(float(r["deadline_ms"]))] = 100*float(r["delta_accuracy"])
    corr = read_csv(folder / "test_error_correlation.csv")
    models = [r["model"] for r in corr]
    matrix = np.asarray([[float(r.get(m) or "nan") for m in models] for r in corr])
    aliases = ["Qwen", "Llama", "Gemma", "Phi", "Mistral"]
    short_names = [next((a for a in aliases if a.lower() in m.lower()),m.split("/")[-1]) for m in models]
    fig, (left,right) = plt.subplots(1,2,figsize=(13.7,5.2),gridspec_kw={"width_ratios":[1.65,1]},layout="constrained")
    cmap = matplotlib.colormaps["RdBu"].copy()
    cmap.set_bad("#e6e8eb")
    scale = max(10, float(np.nanmax(abs(gains))) if np.isfinite(gains).any() else 10)
    left.imshow(gains, aspect="auto", origin="lower", cmap=cmap, norm=TwoSlopeNorm(0,-scale,scale))
    left.set_xticks(range(len(deadlines)), [f"{x:.1f}" for x in deadlines], rotation=32, ha="right")
    left.set_yticks(range(len(budgets)), [f"{b:,}" for b in budgets])
    left.set_xlabel("Deadline (ms, evaluated settings)")
    left.set_ylabel("Mean communication budget (bytes/question)")
    left.set_title("FQI minus 32B on-time accuracy (percentage points)",loc="left",fontsize=11)
    for i in range(len(budgets)):
        for j in range(len(deadlines)):
            val=gains[i,j]
            left.text(j,i,f"{val:+.1f}" if np.isfinite(val) else "–",ha="center",va="center",fontsize=8,
                      color="white" if abs(val)>scale*0.68 else "#182330")
    right.imshow(matrix,cmap="Blues",vmin=0,vmax=1)
    right.set_xticks(range(len(models)),short_names,rotation=32,ha="right")
    right.set_yticks(range(len(models)),short_names)
    right.set_title("Small-model error correlations",loc="left",fontsize=11)
    for i in range(len(models)):
        for j in range(len(models)):
            v=matrix[i,j]
            right.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=9,color="white" if v>.64 else "#182330")
    fig.suptitle(f"MMLU-Pro  |  {len(meta['splits']['test'])} held-out questions",fontsize=15)
    fig.supxlabel("Gray cells: mean budget exceeded on validation or test by at least one method.",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"benchmark_overview.{ext}",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=Path("results/mmlu1000"))
    plot(cli.parse_args().folder)
