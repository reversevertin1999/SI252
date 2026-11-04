"""Regenerate tv_success.png and mobility.png from results.json + mobility run."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("../results.json"))
budgets = d["budgets"]
tv = d["tv"]

# --- TV vs budget (now includes SpokePair) ---
plt.figure(figsize=(7, 4.6))
markers = {"DTMC-MH": "o", "Glauber": "s", "Block": "^", "BD": "D",
           "Swap": "v", "SpokePair": "P"}
for name, m in markers.items():
    if name in tv:
        plt.plot(budgets, tv[name], marker=m, label=name)
plt.xscale("log")
plt.xlabel("budget B (events)")
plt.ylabel(r"$d_{\mathrm{TV}}(\hat\mu_{|S|},\pi_{20})$")
plt.legend(frameon=False, fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("../fig/tv_success.png", dpi=150)
plt.close()

# --- mobility: distinct MIS visited / switches (from results.json if present,
#     else rerun mode_switch_diag) ---
mob = d.get("mobility")
if mob is None:
    from experiments import mode_switch_diag
    mob = mode_switch_diag()
    d["mobility"] = {k: list(v) for k, v in mob.items()}
    json.dump(d, open("../results.json", "w"), indent=1)

names = [n for n in ["DTMC-MH", "Glauber", "Block", "BD", "Swap", "SpokePair"]
         if n in mob]
vis = [mob[n][0] for n in names]
sw = [mob[n][1] for n in names]
x = np.arange(len(names))
plt.figure(figsize=(7, 4.2))
plt.bar(x - 0.2, vis, 0.4, label="distinct MIS visited (of 168)")
plt.bar(x + 0.2, sw, 0.4, label="mode switches")
plt.xticks(x, names, rotation=20)
plt.legend(frameon=False, fontsize=9)
plt.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("../fig/mobility.png", dpi=150)
plt.close()
print("figures written")
