"""P(hit MIS) vs budget for small budgets, all algorithms; regenerate the
two-panel tv_success.png (left: TV vs budget; right: P(hit) vs budget)."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import ALGOS, LAM, mode_switch_diag  # noqa: F401 (env)
from algorithms import (dtmc_mh, ctmc_glauber, ctmc_block, ctmc_bd,
                        ctmc_swap, ctmc_spokepair, simulated_annealing)

FNS = {"dtmc": None, "glauber": ctmc_glauber, "block": ctmc_block,
       "bd": ctmc_bd, "swap": ctmc_swap, "spokepair": ctmc_spokepair}
budgets = [50, 100, 200, 500, 1000, 2000, 5000]
NSEED = 30

hit = {}
for name, kind in ALGOS:
    ps = []
    for B_ in budgets:
        n = 0
        for s in range(NSEED):
            if kind == "dtmc":
                tr, best, _, _ = dtmc_mh(B_, LAM, x0=set(), seed=100 + s)
                n += best >= 9
            else:
                _, _, best, _ = FNS[kind](B_, LAM, x0=set(), seed=100 + s)
                n += best >= 9
        ps.append(n / NSEED)
    hit[name] = ps
    print(name, ps)

# SA geo at same budgets
ps = []
for B_ in budgets:
    n = 0
    for s in range(NSEED):
        _, best, _ = simulated_annealing(B_, 1.0, 500.0, schedule="geo",
                                         x0=set(), seed=100 + s)
        n += best >= 9
    ps.append(n / NSEED)
hit["SA geo"] = ps
print("SA geo", ps)

# --- two-panel figure: TV (left) + P(hit) (right) ---
d = json.load(open("../results.json"))
tvb = d["budgets"]
tv = d["tv"]
d["hit"] = {"budgets": budgets, **{k: v for k, v in hit.items()}}
json.dump(d, open("../results.json", "w"), indent=1)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
markers = {"DTMC-MH": "o", "Glauber": "s", "Block": "^", "BD": "D",
           "Swap": "v", "SpokePair": "P"}
for name, m in markers.items():
    if name in tv:
        a1.plot(tvb, tv[name], marker=m, label=name)
a1.set_xscale("log")
a1.set_xlabel("budget B (events)")
a1.set_ylabel(r"$d_{\mathrm{TV}}(\hat\mu_{|S|},\pi_{20})$")
a1.legend(frameon=False, fontsize=8)
a1.grid(alpha=0.3)

for name, m in markers.items():
    if name in hit:
        a2.plot(budgets, hit[name], marker=m, label=name)
a2.plot(budgets, hit["SA geo"], marker="*", linestyle="--", label="SA geo")
a2.set_xscale("log")
a2.set_xlabel("budget B (events)")
a2.set_ylabel("P(hit MIS by B)")
a2.legend(frameon=False, fontsize=8)
a2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("../fig/tv_success.png", dpi=150)
print("two-panel figure written")
