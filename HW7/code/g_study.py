"""Part G simulation study: core comparison, GB ablations, and reward-shift check.

Run:  python g_study.py            (writes results/g_*.json, fig/*.png)
All randomness derives from the master seed through named streams.
"""
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hw7_lib import (UCB1, EpsilonGreedy, GradientBandit, ThompsonSampling,  # noqa: E402
                     action_rng, ci_mean, make_streams, simulate, wilson)

ROOT = Path(__file__).resolve().parents[1]
SEED = 2522026
INSTANCES = {"separated": [0.80, 0.65, 0.45, 0.20], "close": [0.55, 0.52, 0.50, 0.45]}
T_CORE, M_CORE = 5000, 200
CHECKPOINTS = (100, 500, 1000, 5000)
CONFIGS = {
    "eps-fixed": lambda M, K: EpsilonGreedy(M, K, 0.10),
    "eps-decay": lambda M, K: EpsilonGreedy(M, K, lambda t: min(1.0, K / t)),
    "ucb1": lambda M, K: UCB1(M, K),
    "ts": lambda M, K: ThompsonSampling(M, K),
    "gb": lambda M, K: GradientBandit(M, K, 0.10, baseline="mean"),
}
LABELS = {"eps-fixed": r"$\varepsilon$-greedy ($\varepsilon=0.10$)",
          "eps-decay": r"$\varepsilon$-greedy ($\varepsilon_t=\min\{1,K/t\}$)",
          "ucb1": "UCB1", "ts": "Thompson sampling",
          "gb": r"Gradient bandit ($\alpha=0.10$)"}
COLORS = {"eps-fixed": "#8c564b", "eps-decay": "#e6a23c", "ucb1": "#1f77b4",
          "ts": "#2ca02c", "gb": "#d62728"}


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def summary_of_runs(delta, a_star, regret, rewards, N_T, cp):
    """Per-run statistics at a checkpoint; everything is an (M,) array."""
    best = cp["emp_best"]
    out = {
        "C_T": regret.sum(axis=1),
        "avg_reward": rewards.mean(axis=1),
        "N_T": N_T,
        "N_star": N_T[:, a_star],
        "emp_err": (best != a_star).astype(float),
        "emp_sr": delta[best],
        "last_err": (cp["last_action"] != a_star).astype(float),
    }
    if "theta_best" in cp:
        tb = cp["theta_best"]
        out["presc_err"] = (tb != a_star).astype(float)
        out["presc_sr"] = delta[tb]
        out["policy_gap"] = cp["policy_gap"]
        out["pi_star"] = cp["pi"][:, a_star]
        out["entropy"] = -(cp["pi"] * np.log(np.clip(cp["pi"], 1e-300, None))).sum(axis=1)
    elif "post_mean_best" in cp:
        pb = cp["post_mean_best"]
        out["presc_err"] = (pb != a_star).astype(float)
        out["presc_sr"] = delta[pb]
    else:
        out["presc_err"] = out["emp_err"]
        out["presc_sr"] = out["emp_sr"]
    return out


def summarise(runs, t):
    """Aggregate per-run statistics into mean / SE / interval records."""
    rec = {"t": t}
    for key, arr in runs.items():
        if arr.ndim == 2:
            continue
        m, se, lo, hi = ci_mean(arr)
        if key.endswith("_err"):
            k = int(round(arr.sum()))
            _, wl, wh = wilson(k, len(arr))
            rec[key] = {"mean": m, "se": se, "k": k, "n": len(arr),
                        "wilson_lo": wl, "wilson_hi": wh}
        else:
            rec[key] = {"mean": m, "se": se, "lo": lo, "hi": hi,
                        "q": [float(x) for x in np.quantile(arr, [.05, .25, .5, .75, .95])]}
    rec["N_T"] = [float(x) for x in runs["N_T"].mean(axis=0)]
    rec["N_T_se"] = [float(x) for x in runs["N_T"].std(axis=0, ddof=1) / math.sqrt(runs["N_T"].shape[0])]
    return rec


def paired_diff(a, b):
    """Paired within-repetition difference a - b with its standard error."""
    d = np.asarray(a) - np.asarray(b)
    return ci_mean(d)


# ---------------------------------------------------------------------------
# Core experiment (G.1, G(a), G(b))
# ---------------------------------------------------------------------------
def run_core():
    records = {}
    curves = {}
    wall = {}
    for iname, mu in INSTANCES.items():
        mu = np.array(mu)
        K = len(mu)
        for cname, make in CONFIGS.items():
            t0 = time.perf_counter()
            U = make_streams(SEED, M_CORE, K, T_CORE, mu, key=("env", iname))
            learner = make(M_CORE, K)
            rng = action_rng(SEED, key=("act", iname, cname))
            out = simulate(learner, U, mu, T_CORE, rng, checkpoints=CHECKPOINTS)
            wall[f"{iname}/{cname}"] = time.perf_counter() - t0
            delta = mu.max() - mu
            records[(iname, cname)] = {t: summarise(summary_of_runs(
                delta, out["a_star"], out["regret"][:, :t], out["rewards"][:, :t],
                out["N_T"] if t == T_CORE else _counts_upto(out["actions"], K, t), out["checkpoints"][t]), t)
                for t in CHECKPOINTS}
            # per-run arrays kept for paired comparisons
            records[(iname, cname)]["runs_T"] = summary_of_runs(
                delta, out["a_star"], out["regret"], out["rewards"], out["N_T"], out["checkpoints"][T_CORE])
            records[(iname, cname)]["checks"] = out["checks"]
            # curve statistics: mean regret, fraction best arm, mean allocation
            cs = np.cumsum(out["regret"], axis=1)
            cbest = np.cumsum(out["actions"] == out["a_star"], axis=1) / np.arange(1, T_CORE + 1)
            curves[(iname, cname)] = {
                "cum_regret": _curve_stats(cs),
                "frac_best_cum": _curve_stats(cbest),
                "N_a": _curve_stats(np.cumsum(np.stack(
                    [(out["actions"] == a).astype(float) for a in range(K)], axis=2), axis=1)),
                "instant_frac_best": _curve_stats((out["actions"] == out["a_star"]).astype(float), window=101),
            }
            print(f"{iname:9s} {cname:10s} Reg(T)={records[(iname, cname)][T_CORE]['C_T']['mean']:8.3f}"
                  f"  Err(presc)={records[(iname, cname)][T_CORE]['presc_err']['mean']:.3f}"
                  f"  checks={out['checks']['regret_identity_err']:.1e}", flush=True)
    return records, curves, wall


def _counts_upto(actions, K, t):
    return np.stack([(actions[:, :t] == a).sum(axis=1) for a in range(K)], axis=1)


def _curve_stats(x, window=None):
    """Mean curve with pointwise normal 95% CI; optional causal moving average.

    With `window`, the value at round t averages the indicator over rounds
    max(1, t-window+1)..t (partial windows at the start are averaged over fewer
    rounds). The reported SE is the across-repetition SE of that smoothed statistic.
    """
    if window is not None and window > 1:
        cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
        idx = np.arange(1, x.shape[1] + 1)
        lo = np.maximum(idx - window, 0)
        x = (cs[:, idx] - cs[:, lo]) / (idx - lo)
    m = x.mean(axis=0)
    se = x.std(axis=0, ddof=1) / math.sqrt(x.shape[0])
    return {"mean": m, "se": se}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def main():
    t_start = time.perf_counter()
    records, curves, wall = run_core()
    # Paired comparisons at T
    paired = {}
    for iname in INSTANCES:
        for x, y in [("ts", "ucb1"), ("ts", "gb"), ("ucb1", "gb"), ("eps-decay", "ucb1")]:
            r1 = records[(iname, x)]["runs_T"]
            r2 = records[(iname, y)]["runs_T"]
            paired[f"{iname}:{x}-{y}"] = {
                "C_T": paired_diff(r1["C_T"], r2["C_T"]),
                "N_star": paired_diff(r1["N_star"], r2["N_star"]),
                "SR": paired_diff(r1["presc_sr"], r2["presc_sr"]),
            }
    out = {"seed": SEED, "T": T_CORE, "M": M_CORE, "instances": INSTANCES,
           "checkpoints": list(CHECKPOINTS),
           "records": {f"{i}/{c}": v for (i, c), v in records.items()},
           "paired": paired, "wall_seconds": wall,
           "hardware": platform.processor() or platform.machine(),
           "python": platform.python_version(), "numpy": np.__version__}
    (ROOT / "results" / "g_core.json").write_text(json.dumps(_jsonable(out), indent=1))
    np.savez_compressed(ROOT / "results" / "g_curves.npz",
                        **{f"{i}__{c}__{k}_{s}": v[s] for (i, c), d in curves.items()
                           for k, v in d.items() for s in ("mean", "se")})
    np.savez_compressed(ROOT / "results" / "g_runs_T.npz",
                        **{f"{i}__{c}__{k}": v for (i, c), d in records.items()
                           for k, v in d["runs_T"].items() if isinstance(v, np.ndarray) and v.ndim == 1})
    return records, curves, out


if __name__ == "__main__":
    main()
    print("core study done", time.perf_counter() - (t_start := time.perf_counter()))
