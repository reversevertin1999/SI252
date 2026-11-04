"""Experiments for HW5 on the TRUE conflict graph.

Fair-budget comparison (B proposals for every algorithm, including SA),
configuration-level mixing diagnostics (not just |S|), and all figures.
"""
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mis_lib import N, NEIGHB, EDGES, TRIS
from exact import independence_polynomial, hard_core_stats
from algorithms import (dtmc_mh, ctmc_glauber, ctmc_block, ctmc_bd,
                        ctmc_swap, ctmc_spokepair, simulated_annealing,
                        random_start, RNG)

LAM = 20.0
B = 50_000
NSEED = 30
OUT = "../fig"
ALGOS = [("DTMC-MH", "dtmc"), ("Glauber", "glauber"), ("Block", "block"),
         ("BD", "bd"), ("Swap", "swap"), ("SpokePair", "spokepair")]


# ----------------------------------------------------------------------------
# configuration-level diagnostics
# ----------------------------------------------------------------------------

def config_key(x):
    return tuple(sorted(x))


def run_all():
    results = {}
    for name, kind in ALGOS:
        hits, steps, times_, tvs = [], [], [], []
        autocorr = []
        mis_visits = []
        for s in range(NSEED):
            x0 = set()  # cold start
            if kind == "dtmc":
                tr, best, bx, acc = dtmc_mh(B, LAM, x0=x0, seed=s)
                hit = int(np.argmax(tr >= 9)) if (tr >= 9).any() else B + 1
                hits.append(hit <= B)
                steps.append(hit)
                times_.append(None)
                # config autocorrelation on second half
                configs = None  # dtmc doesn't return configs; use size-based instead
            else:
                fn = {"glauber": ctmc_glauber, "block": ctmc_block,
                      "bd": ctmc_bd, "swap": ctmc_swap,
                      "spokepair": ctmc_spokepair}[kind]
                ts, st, best, bx = fn(B, LAM, x0=x0, seed=s)
                sz = np.array([len(x) for x in st])
                hit = int(np.argmax(sz >= 9)) if (sz >= 9).any() else B + 1
                hits.append(hit <= B)
                steps.append(hit)
                times_.append(float(ts[hit]) if hit <= B else None)
                # config-level: distinct configurations visited (2nd half)
                keys = {config_key(x) for x in st[B // 2:]}
                mis_visits.append(len(keys))
            tvs.append(None)
        results[name] = dict(hit=float(np.mean(hits)),
                             mean_steps=float(np.mean(steps)),
                             med_time=(None if all(t is None for t in times_)
                                       else float(np.median([t for t in times_ if t is not None]))),
                             n_configs=float(np.mean(mis_visits)) if mis_visits else None)
        print(name, results[name])

    # SA at the SAME budget B (three schedules)
    for sched in ["geo", "linear", "slow"]:
        hits, bests = [], []
        for s in range(NSEED):
            tr, best, bx = simulated_annealing(B, 1.0, 500.0, schedule=sched,
                                                x0=set(), seed=s)
            hits.append(best >= 9)
            bests.append(best)
        results[f"SA {sched}"] = dict(hit=np.mean(hits), Ebest=float(np.mean(bests)))
        print(f"SA {sched}", results[f"SA {sched}"])
    return results


def tv_curves():
    """TV(size dist) vs budget, time-weighted for CTMCs."""
    pmf, *_ = hard_core_stats(LAM)
    budgets = [500, 1000, 2000, 5000, 10000, 20000, 50000]
    out = {}
    for name, kind in ALGOS:
        tvs = []
        for B_ in budgets:
            emp = np.zeros(len(pmf))
            for s in range(10):
                if kind == "dtmc":
                    tr, _, _, _ = dtmc_mh(B_, LAM, x0=set(), seed=s)
                    emp += np.bincount(tr, minlength=len(pmf))[:len(pmf)]
                else:
                    fn = {"glauber": ctmc_glauber, "block": ctmc_block,
                          "bd": ctmc_bd, "swap": ctmc_swap,
                          "spokepair": ctmc_spokepair}[kind]
                    ts, st, _, _ = fn(B_, LAM, x0=set(), seed=s)
                    dw = np.diff(ts)
                    sz = np.array([len(x) for x in st[:-1]])
                    emp += np.bincount(sz, weights=dw, minlength=len(pmf))[:len(pmf)]
            emp /= emp.sum()
            tvs.append(0.5 * np.abs(emp - np.array(pmf)).sum())
        out[name] = tvs
        print(name, [f"{t:.3f}" for t in tvs])
    return budgets, out


def mode_switch_diag():
    """Configuration-level mobility: how many DISTINCT size-9 (MIS) configs are
    visited, and the switch count between them, over the full budget."""
    out = {}
    for name, kind in ALGOS:
        if kind == "dtmc":
            fn = None
        else:
            fn = {"glauber": ctmc_glauber, "block": ctmc_block,
                  "bd": ctmc_bd, "swap": ctmc_swap,
                  "spokepair": ctmc_spokepair}[kind]
        visits, switches = [], []
        for s in range(10):
            if fn is None:
                # run dtmc by hand to capture configs
                rng = RNG(s)
                x = set()
                cur_keys = set(); prev = None; sw = 0
                for t in range(B):
                    i = int(rng.integers(1, N + 1))
                    if i in x:
                        x.discard(i)
                        if rng.random() * LAM < 1.0:
                            pass
                        else:
                            x.add(i)
                    elif not (NEIGHB[i] & x):
                        x.add(i)
                        if rng.random() < LAM:
                            pass
                        else:
                            x.discard(i)
                    if len(x) == 9:
                        k = config_key(x)
                        cur_keys.add(k)
                        if prev is not None and k != prev:
                            sw += 1
                        prev = k
            else:
                ts, st, _, _ = fn(B, LAM, x0=set(), seed=s)
                cur_keys = set(); prev = None; sw = 0
                for x in st:
                    if len(x) == 9:
                        k = config_key(x)
                        cur_keys.add(k)
                        if prev is not None and k != prev:
                            sw += 1
                        prev = k
            visits.append(len(cur_keys))
            switches.append(sw)
        out[name] = (float(np.mean(visits)), float(np.mean(switches)))
        print(f"{name}: distinct MIS visited {out[name][0]:.1f}, switches {out[name][1]:.0f}")
    return out


if __name__ == "__main__":
    print("=== fair budget (all at B=50k) ===")
    res = run_all()
    print("=== TV curves ===")
    bud, tv = tv_curves()
    print("=== config-level mobility ===")
    mode_switch_diag()
    json.dump({"results": res, "budgets": bud,
               "tv": {k: v for k, v in tv.items()}},
              open("../results.json", "w"), indent=1)
