"""Part G(c) GB ablations and G(d) exact reward-shift check.

Run:  python g_gb.py   (writes results/g_gb.json and results/g_gb_arrays.npz)
The same reward uniforms U (first M rows of the core 'close' stream) are used
for every configuration so that differences are paired within repetitions.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hw7_lib import (GradientBandit, action_rng, ci_mean, make_streams,  # noqa: E402
                     simulate, wilson)

ROOT = Path(__file__).resolve().parents[1]
SEED = 2522026
T, M, K = 5000, 100, 4
MU = np.array([0.55, 0.52, 0.50, 0.45])
A_STAR = int(np.argmax(MU))
ALPHAS = (0.01, 0.10, 1.00)


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-300, None))).sum(axis=-1)


def run_gb(alpha, baseline, U, rng, shift=0.0, checkpoints=(T,)):
    """One GB configuration; returns per-run statistics and the learner state."""
    L = GradientBandit(M, K, alpha, baseline=baseline)
    out = simulate(L, U, MU, T, rng, checkpoints=checkpoints, shift=shift)
    pi = L.policy()
    best_theta = np.argmax(L.theta, axis=1)
    rec = {
        "C_T": out["regret"].sum(axis=1),
        "err": (best_theta != A_STAR).astype(float),
        "pi_star": pi[:, A_STAR],
        "entropy": entropy(pi),
        "N_T": out["N_T"],
        "actions": out["actions"],
        "regret": out["regret"],
        "theta": L.theta,
        "pi": pi,
        "b": L.b.copy(),
        "checks": out["checks"],
        "checkpoints": out["checkpoints"],
    }
    return rec


def stats(x):
    m, se, lo, hi = ci_mean(x)
    return {"mean": m, "se": se, "lo": lo, "hi": hi,
            "q": [float(v) for v in np.quantile(x, [.05, .25, .5, .75, .95])]}


def err_record(e):
    k, n = int(e.sum()), len(e)
    _, lo, hi = wilson(k, n)
    return {"mean": float(e.mean()), "k": k, "n": n, "wilson_lo": lo, "wilson_hi": hi}


def main():
    t0 = time.perf_counter()
    U = make_streams(SEED, M, K, T, MU, key=("env", "close"))
    ablation, store = {}, {}
    for alpha in ALPHAS:
        for baseline in ("mean", "none"):
            r = run_gb(alpha, baseline, U, action_rng(SEED, ("act-gb-abl", alpha, baseline)))
            store[(alpha, baseline)] = r
            ablation[f"alpha={alpha}:{baseline}"] = {
                "alpha": alpha, "baseline": baseline,
                "C_T": stats(r["C_T"]), "pi_star": stats(r["pi_star"]),
                "entropy": stats(r["entropy"]), "N_T": r["N_T"].mean(axis=0).tolist(),
                "err": err_record(r["err"]), "checks": r["checks"],
            }
            print(f"alpha={alpha:4.2f} {baseline:4s} regret={r['C_T'].mean():8.2f}"
                  f"  err={r['err'].mean():.2f}  pi*={r['pi_star'].mean():.3f}", flush=True)
    paired = {}
    for alpha in ALPHAS:
        m, se, lo, hi = ci_mean(store[(alpha, "mean")]["C_T"] - store[(alpha, "none")]["C_T"])
        paired[f"alpha={alpha}"] = {"mean": m, "se": se, "lo": lo, "hi": hi}
    # G(d): exact reward shift Y' = Y + 5, b'_{K+1} = b_{K+1} + 5, identical uniforms
    shift = {}
    for baseline in ("mean", "none"):
        rng_key = ("act-gb-shift", baseline)
        r0 = run_gb(0.10, baseline, U, action_rng(SEED, rng_key))
        r5 = run_gb(0.10, baseline, U, action_rng(SEED, rng_key), shift=5.0)
        diff = r0["actions"] != r5["actions"]
        first = [int(np.argmax(row)) + 1 if row.any() else None for row in diff]
        shift[baseline] = {
            "alpha": 0.10,
            "same_actions": bool(not diff.any()),
            "runs_with_divergence": int(diff.any(axis=1).sum()),
            "first_divergent_round": first,
            "max_abs_theta_diff": float(np.abs(r0["theta"] - r5["theta"]).max()),
            "max_abs_b_shift_diff": float(np.abs(r0["b"] - (r5["b"] - 5.0)).max()),
            "max_abs_pi_diff": float(np.abs(r0["pi"] - r5["pi"]).max()),
            "same_regret": bool(np.array_equal(r0["regret"], r5["regret"])),
            "mean_C_T": float(r0["C_T"].mean()),
            "mean_C_T_shifted": float(r5["C_T"].mean()),
            "mean_b": float(r0["b"].mean()),
            "mean_b_shifted": float(r5["b"].mean()),
            "pi_star": stats(r0["pi_star"]),
            "pi_star_shifted": stats(r5["pi_star"]),
        }
        print(f"shift {baseline:4s}: same actions={shift[baseline]['same_actions']}, "
              f"runs diverging={shift[baseline]['runs_with_divergence']}, "
              f"|dtheta|={shift[baseline]['max_abs_theta_diff']:.1e}, "
              f"|db-5|={shift[baseline]['max_abs_b_shift_diff']:.1e}", flush=True)
    # Policy trajectories for the figure: pi_{theta_t}(a*) every 10 rounds, first 6 runs
    traj = {}
    for alpha in ALPHAS:
        for baseline in ("mean", "none"):
            L = GradientBandit(6, K, alpha, baseline=baseline)
            out = simulate(L, U[:6], MU, T, action_rng(SEED, ("act-gb-abl", alpha, baseline)),
                           checkpoints=tuple(range(K + 1, T + 1, 10)))
            traj[(alpha, baseline)] = np.array([out["checkpoints"][t]["pi"][:, A_STAR] for t in
                                                sorted(out["checkpoints"])])      # (n_t, 6)
    out = {"seed": SEED, "T": T, "M": M, "mu": MU.tolist(), "a_star": A_STAR,
           "ablation": ablation, "paired_mean_minus_none": paired, "shift": shift,
           "wall_seconds": time.perf_counter() - t0}
    (ROOT / "results" / "g_gb.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        ROOT / "results" / "g_gb_arrays.npz",
        **{f"pi__{a}__{b}": store[(a, b)]["pi"] for a in ALPHAS for b in ("mean", "none")},
        **{f"C__{a}__{b}": store[(a, b)]["C_T"] for a in ALPHAS for b in ("mean", "none")},
        **{f"theta__{a}__{b}": store[(a, b)]["theta"] for a in ALPHAS for b in ("mean", "none")},
        **{f"regret__{a}__{b}": store[(a, b)]["regret"] for a in ALPHAS for b in ("mean", "none")},
        **{f"traj__{a}__{b}": traj[(a, b)] for a in ALPHAS for b in ("mean", "none")})
    print("ablation + shift done in %.2f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
