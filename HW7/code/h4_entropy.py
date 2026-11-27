"""Part H (Option H4): entropy-regularised gradient bandit.

Run:  python h4_entropy.py   (writes results/h4.json, results/h4_arrays.npz)

Hypothesis (to be tested).  On the close-means instance, a small positive
entropy bonus (lambda in (0, 0.05]) either (H1) reduces cumulative regret
relative to plain GB because the extra exploration counteracts premature
concentration of the softmax policy, or (H2) increases it because the
regularised objective has a non-zero unregularised policy gap that grows with
lambda.  The experiment distinguishes H1 from H2 and measures the gap.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hw7_lib import (GradientBandit, action_rng, ci_mean, make_streams,  # noqa: E402
                     simulate, softmax_policy, wilson)

ROOT = Path(__file__).resolve().parents[1]
SEED = 2522026
T, M, K = 5000, 100, 4
MU = np.array([0.55, 0.52, 0.50, 0.45])
A_STAR = int(np.argmax(MU))
ALPHA = 0.10
LAMS = (0.0, 0.01, 0.05)
CHECKPOINTS = (100, 500, 1000, 5000)


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-300, None))).sum(axis=-1)


def optimal_policy(mu, lam):
    """Argmax over the simplex of pi'mu + lam H(pi): pi*(a) proportional to exp(mu_a / lam)."""
    if lam == 0.0:
        p = np.zeros_like(mu, dtype=float)
        p[int(np.argmax(mu))] = 1.0
        return p
    return softmax_policy(mu / lam)


def stats(x):
    m, se, lo, hi = ci_mean(x)
    return {"mean": m, "se": se, "lo": lo, "hi": hi,
            "q": [float(v) for v in np.quantile(x, [.05, .25, .5, .75, .95])]}


def err_record(e):
    k, n = int(e.sum()), len(e)
    _, lo, hi = wilson(k, n)
    return {"mean": float(e.mean()), "k": k, "n": n, "wilson_lo": lo, "wilson_hi": hi}


def run(lam, U):
    L = GradientBandit(M, K, ALPHA, baseline="mean", lam=lam)
    out = simulate(L, U, MU, T, action_rng(SEED, ("act-h4", lam)), checkpoints=CHECKPOINTS)
    delta = MU.max() - MU
    pi = L.policy()
    best_theta = np.argmax(L.theta, axis=1)
    rec = {"C_T": out["regret"].sum(axis=1),
           "err": (best_theta != A_STAR).astype(float),
           "pi_star": pi[:, A_STAR],
           "entropy": entropy(pi),
           "policy_gap": pi @ delta,
           "N_T": out["N_T"], "regret": out["regret"], "pi": pi, "theta": L.theta,
           "checks": out["checks"], "checkpoints": out["checkpoints"]}
    return rec


def main():
    t0 = time.perf_counter()
    U = make_streams(SEED, M, K, T, MU, key=("env", "close"))      # same stream for all lambda
    results, store = {}, {}
    for lam in LAMS:
        r = run(lam, U)
        store[lam] = r
        results[f"lam={lam}"] = {
            "lam": lam, "C_T": stats(r["C_T"]), "err": err_record(r["err"]),
            "pi_star": stats(r["pi_star"]), "entropy": stats(r["entropy"]),
            "policy_gap": stats(r["policy_gap"]), "N_T": r["N_T"].mean(axis=0).tolist(),
            "checks": r["checks"],
            "checkpoints": {t: {"C_t": stats(r["regret"][:, :t].sum(axis=1)),
                                "entropy": stats(entropy(r["checkpoints"][t]["pi"])),
                                "policy_gap": stats(r["checkpoints"][t]["policy_gap"]),
                                "err": err_record((r["checkpoints"][t]["theta_best"] != A_STAR).astype(float)),
                                "pi_star": stats(r["checkpoints"][t]["pi"][:, A_STAR])}
                            for t in CHECKPOINTS},
        }
        print(f"lam={lam:4.2f} regret={r['C_T'].mean():8.2f}±{r['C_T'].std(ddof=1)/np.sqrt(M):.2f} "
              f"err={r['err'].mean():.2f} pi*={r['pi_star'].mean():.3f} "
              f"H={r['entropy'].mean():.3f} gap={r['policy_gap'].mean():.4f}", flush=True)
    # paired differences against lam = 0
    paired = {}
    for lam in LAMS[1:]:
        m, se, lo, hi = ci_mean(store[lam]["C_T"] - store[0.0]["C_T"])
        g0, g1 = store[0.0]["policy_gap"], store[lam]["policy_gap"]
        gm, gse, glo, ghi = ci_mean(g1 - g0)
        paired[f"lam={lam}-0"] = {"C_T": [m, se, lo, hi], "policy_gap": [gm, gse, glo, ghi]}
        print(f"paired lam={lam} - 0: dC_T={m:+.2f} (se {se:.2f})  dgap={gm:+.4f} (se {gse:.4f})")
    # theory: optimal regularised policy and its unregularised gap
    theory = {}
    for lam in (0.01, 0.02, 0.05, 0.1, 0.5):
        p = optimal_policy(MU, lam)
        theory[f"{lam}"] = {"pi": p.tolist(), "gap": float(p @ (MU.max() - MU)),
                            "entropy": float(entropy(p))}
    out = {"seed": SEED, "T": T, "M": M, "alpha": ALPHA, "mu": MU.tolist(), "a_star": A_STAR,
           "results": results, "paired_vs_lam0": paired, "theory_optimal_policy": theory,
           "wall_seconds": time.perf_counter() - t0}
    (ROOT / "results" / "h4.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / "results" / "h4_arrays.npz",
                        **{f"C__{l}": store[l]["C_T"] for l in LAMS},
                        **{f"pi__{l}": store[l]["pi"] for l in LAMS},
                        **{f"regret__{l}": store[l]["regret"] for l in LAMS},
                        **{f"gap__{l}": store[l]["policy_gap"] for l in LAMS})
    # policy trajectories for a handful of runs (every 10 rounds)
    traj = {}
    for lam in LAMS:
        L = GradientBandit(6, K, ALPHA, baseline="mean", lam=lam)
        o = simulate(L, U[:6], MU, T, action_rng(SEED, ("act-h4", lam)),
                     checkpoints=tuple(range(K + 1, T + 1, 10)))
        ts = sorted(o["checkpoints"])
        traj[lam] = np.array([o["checkpoints"][t]["pi"][:, A_STAR] for t in ts])  # (n_t, 6)
    np.savez_compressed(ROOT / "results" / "h4_traj.npz",
                        rounds=np.array(range(K + 1, T + 1, 10)),
                        **{f"traj__{l}": traj[l] for l in LAMS})
    print("H4 done in %.2f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
