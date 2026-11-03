"""Part G: oracle validation (G.1), learned fields (G.2), metric tables (G.3), ablations (G.4).

Run:  python -m hw4.partG
All tables are written to results/*.csv, checkpoints to results/models/.
Figures are produced afterwards by  python -m hw4.figures_g.

Random numbers.  Data: seed 2026.  Training: seeds 0, 1, 2.  Every sampling run uses
np.random.default_rng(SeedSequence([family, sampler_id, N, model_seed, rep])), with
family 1 = G.1 oracle, 2 = G.2 learned/oracle pairs (common random numbers),
3 = iid baseline, 4 = G.4 ablations.  The NCSN gamma pilot uses seed 31415.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from . import RESULTS
from .data import P_DATA, make_datasets
from .fields import (DELTA, P_DELTA, P_ONE, Q_SIGMA1, Q_SIGMAL, SIGMA_L, SIGMAS, a_vp, b2_vp, b_vp,
                     eps_star, law_ve, law_vp, score_ve, score_vp, u_star)
from .metrics import evaluate, ks_distance, w1_distance
from .samplers import annealed_langevin, ddpm_exact, ddpm_gaussian, fm_ode, vp_pf_ode, vp_reverse_sde
from .train import KINDS, MLP, STEPS, TRAIN_SEEDS, LearnedField, perturb, train_model

BUDGETS = (100, 250, 500, 1000)
N_GEN = 20_000
GAMMAS = (0.01, 0.03, 0.10)
PILOT_SEED = 31415
ORACLE_REPS, IID_REPS, LEARNED_REPS = 10, 20, 3
FIELD_SEED = 2028
SAMPLING_THREADS = 16
LONG_STEPS = 4 * STEPS            # training-budget check (Part G.2 supplement)

SAMPLERS = {                      # name: (field kind, ideal raw endpoint law)
    "DDPM": ("ddpm", P_DATA),
    "NCSN": ("ncsn", Q_SIGMAL),
    "VP-SDE": ("vp", P_DELTA),
    "PF-ODE Euler": ("vp", P_DELTA),
    "PF-ODE Heun": ("vp", P_DELTA),
    "FM Euler": ("fm", P_DATA),
    "FM Heun": ("fm", P_DATA),
}
SAMPLER_ID = {name: i for i, name in enumerate(["DDPM exact"] + list(SAMPLERS))}
ORACLE = {"ddpm": eps_star, "ncsn": score_ve, "vp": score_vp, "fm": u_star}


def rng_for(*keys):
    return np.random.default_rng(np.random.SeedSequence(list(keys)))


def initial(name, init, n, rng):
    """'exact' = the true initial law of each sampler, 'practical' = its Gaussian substitute."""
    if name == "NCSN":
        return Q_SIGMA1.sample(n, rng) if init == "exact" else SIGMAS[0] * rng.standard_normal(n)
    if name.startswith("FM"):
        return rng.standard_normal(n)               # N(0,1) is exact for linear FM
    return P_ONE.sample(n, rng) if init == "exact" else rng.standard_normal(n)


def run_sampler(name, field, N, rng, init, gamma, n=N_GEN, **kw):
    x0 = initial(name, init, n, rng)
    if name == "DDPM":
        return ddpm_gaussian(field, x0, rng, K=N, **kw)
    if name == "NCSN":
        return annealed_langevin(field, x0, rng, M=N // len(SIGMAS), gamma=gamma, **kw)
    if name == "VP-SDE":
        return vp_reverse_sde(field, x0, rng, N, **kw)
    if name.startswith("PF-ODE"):
        return vp_pf_ode(field, x0, N, method=name.split()[-1].lower(), **kw)
    if name.startswith("FM"):
        return fm_ode(field, x0, N, method=name.split()[-1].lower(), **kw)
    raise ValueError(name)


def cleanup(name, field, x):
    """Posterior-mean cleanup (one extra field evaluation); None if not applicable."""
    if name == "NCSN":
        return x + SIGMA_L**2 * field(x, SIGMA_L)
    if name in ("VP-SDE", "PF-ODE Euler", "PF-ODE Heun"):
        return (x + b2_vp(DELTA) * field(x, DELTA)) / a_vp(DELTA)
    return None


def _row(name, field_type, init, N, nfe, wall, x, ref, **extra):
    return {"sampler": name, "field": field_type, "init": init, "N": N, "nfe": nfe,
            "wall_s": wall, **extra, **evaluate(x, ref)}


def _record(rows, name, field, field_type, init, N, run, ref, **extra):
    rows.append(_row(name, field_type, init, N, run.nfe, run.wall, run.x, ref, **extra))
    t0 = time.perf_counter()
    xc = cleanup(name, field, run.x)
    if xc is not None:
        rows.append(_row(name + " +clean", field_type, init, N, run.nfe + 1,
                         run.wall + time.perf_counter() - t0, xc, P_DATA, **extra))


# ---------------------------------------------------------------------------
# C.2 / G.1
# ---------------------------------------------------------------------------
def ncsn_gamma_pilot():
    rows = []
    for init in ("exact", "practical"):
        for g in GAMMAS:
            run = run_sampler("NCSN", score_ve, 1000, np.random.default_rng(PILOT_SEED), init, g)
            m = evaluate(run.x, Q_SIGMAL)
            rows.append({"init": init, "gamma": g, "M": 40, "pilot_seed": PILOT_SEED,
                         "w1_vs_q_sigmaL": m["w1_ref"], "ks_vs_q_sigmaL": m["ks_ref"],
                         "var_err_vs_q_sigmaL": m["var_err_ref"], "w1_vs_p_data": m["w1"]})
    df = pd.DataFrame(rows)
    sel = df[df["init"] == "exact"]
    return df, float(sel.loc[sel["w1_vs_q_sigmaL"].idxmin(), "gamma"])


def g1_oracle(gamma):
    rows, inter = [], []
    for N in BUDGETS:
        for rep in range(ORACLE_REPS):
            rng = rng_for(1, 0, N, 0, rep)
            run = ddpm_exact(P_ONE.sample(N_GEN, rng), rng, K=N, snap_js=(3 * N // 4, N // 2, N // 4))
            rows.append(_row("DDPM exact", "oracle", "exact", N, 0, run.wall, run.x, P_DATA, rep=rep, transitions=N))
            for prog, xs in sorted(run.snaps.items()):
                t = 1.0 - prog
                law = law_vp(t)
                inter.append({"N": N, "rep": rep, "j": int(round(t * N)), "t": t,
                              "ks": ks_distance(xs, law), "w1": w1_distance(xs, law),
                              "mean_err": abs(xs.mean() - law.mean), "var_err": abs(xs.var(ddof=1) - law.var)})
            for name, (kind, ref) in SAMPLERS.items():
                rng = rng_for(1, SAMPLER_ID[name], N, 0, rep)
                run = run_sampler(name, ORACLE[kind], N, rng, "exact", gamma)
                _record(rows, name, ORACLE[kind], "oracle", "exact", N, run, ref, rep=rep)
    # practical initial laws at N = 1000 (exact control and every sampler with a non-Gaussian source)
    for rep in range(ORACLE_REPS):
        rng = rng_for(1, 0, 1000, 1, rep)
        run = ddpm_exact(rng.standard_normal(N_GEN), rng, K=1000)
        rows.append(_row("DDPM exact", "oracle", "practical", 1000, 0, run.wall, run.x, P_DATA, rep=rep, transitions=1000))
        for name in ("DDPM", "NCSN", "VP-SDE", "PF-ODE Euler", "PF-ODE Heun"):
            kind, ref = SAMPLERS[name]
            rng = rng_for(1, SAMPLER_ID[name], 1000, 1, rep)
            run = run_sampler(name, ORACLE[kind], 1000, rng, "practical", gamma)
            _record(rows, name, ORACLE[kind], "oracle", "practical", 1000, run, ref, rep=rep)
    return pd.DataFrame(rows), pd.DataFrame(inter)


def iid_baseline():
    rows = []
    for i, law in enumerate((P_DATA, P_DELTA, Q_SIGMAL)):
        for rep in range(IID_REPS):
            x = law.sample(N_GEN, rng_for(3, i, 0, 0, rep))
            rows.append({"law": law.name, "rep": rep, **evaluate(x, law)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _train_job(job):
    kind, seed, steps, prefix = job
    train, val, _ = make_datasets()
    net, info = train_model(kind, train, val, seed, steps=steps, threads=4)
    torch.save(net.state_dict(), RESULTS / "models" / f"{prefix}{kind}_seed{seed}.pt")
    return info


def train_all(steps=STEPS, prefix="", workers=12):
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    jobs = [(k, s, steps, prefix) for k in KINDS for s in TRAIN_SEEDS]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        infos = list(ex.map(_train_job, jobs))
    with open(RESULTS / f"{prefix}train_info.json", "w") as fh:
        json.dump(infos, fh, indent=1)
    return infos


def load_models(prefix="", kinds=KINDS):
    models = {}
    for kind in kinds:
        for s in TRAIN_SEEDS:
            net = MLP()
            net.load_state_dict(torch.load(RESULTS / "models" / f"{prefix}{kind}_seed{s}.pt"))
            net.eval()
            models[kind, s] = LearnedField(net, kind.split("_")[0])
    return models


# ---------------------------------------------------------------------------
# G.2
# ---------------------------------------------------------------------------
def g2_learned(gamma, models):
    rows, keep = [], {}
    for name, (kind, ref) in SAMPLERS.items():
        for s in TRAIN_SEEDS:
            for N in BUDGETS:
                for rep in range(LEARNED_REPS):
                    for field_type, field in (("learned", models[kind, s]), ("oracle", ORACLE[kind])):
                        rng = rng_for(2, SAMPLER_ID[name], N, s, rep)      # common random numbers
                        run = run_sampler(name, field, N, rng, "practical", gamma)
                        _record(rows, name, field, field_type, "practical", N, run, ref, model_seed=s, rep=rep)
                        if N == 1000 and s == 0 and rep == 0:
                            keep[f"{name}|{field_type}"] = run.x
        print(f"  G.2 {name} done", flush=True)
    np.savez_compressed(RESULTS / "samples_N1000.npz", **keep)
    return pd.DataFrame(rows)


def _bins(kind, cond):
    if kind == "ncsn":
        level = np.argmin(np.abs(np.log(cond)[:, None] - np.log(SIGMAS)[None, :]), axis=1) + 1
        edges = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25)]
        return [(f"levels {a}-{b} (sigma {SIGMAS[b - 1]:.3g}-{SIGMAS[a - 1]:.3g})", (level >= a) & (level <= b))
                for a, b in edges]
    edges = {"ddpm": [0.0, 0.01, 0.1, 0.25, 0.5, 1.0], "vp": [DELTA, 0.01, 0.1, 0.25, 0.5, 1.0],
             "fm": [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]}[kind]
    var = "r" if kind == "fm" else "t"
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if i == 0:                         # include the left endpoint only in the first bin
            out.append((f"{var} in [{lo:g}, {hi:g}]", (cond >= lo) & (cond <= hi)))
        else:                              # (lo, hi]: no boundary sample is counted twice
            out.append((f"{var} in ({lo:g}, {hi:g}]", (cond > lo) & (cond <= hi)))
    return out


def field_errors(models, kinds=KINDS):
    """Weighted field errors on held-out perturbed samples, binned by time / noise level."""
    _, val, _ = make_datasets()
    rows, endpoint = [], []
    for kind in kinds:
        base = kind.split("_")[0]
        gen = torch.Generator().manual_seed(FIELD_SEED)
        d = torch.as_tensor(np.tile(val, 4), dtype=torch.float64)
        _, _, target, x, cond = perturb(base, d, gen)
        x, cond, target = x.numpy(), cond.numpy(), target.numpy()
        if base in ("ddpm", "vp"):
            opt = eps_star(x, cond)                      # E[Z | X_t]
        elif base == "ncsn":
            opt = -cond * score_ve(x, cond)              # E[Z | Y_sigma]
        else:
            opt = u_star(x, cond)                        # E[D - Z | V_r]
        for s in TRAIN_SEEDS:
            pred = models[kind, s].raw(x, cond)
            for label, mask in [("all", np.ones_like(x, bool))] + _bins(base, cond):
                rows.append({"model": kind, "seed": s, "bin": label, "n": int(mask.sum()),
                             "weighted_field_err": float(np.mean((pred[mask] - opt[mask]) ** 2)),
                             "loss_learned": float(np.mean((pred[mask] - target[mask]) ** 2)),
                             "loss_oracle_irreducible": float(np.mean((target[mask] - opt[mask]) ** 2))})
            if base in ("ddpm", "vp", "ncsn"):
                scale = cond if base == "ncsn" else b_vp(cond)
                s_hat, s_true = -pred / scale, -opt / scale
                if base == "ncsn":
                    masks = [("sigma = 0.05 (level 25)", np.isclose(cond, SIGMAS[-1])),
                             (f"sigma = {SIGMAS[-2]:.4f} (level 24)", np.isclose(cond, SIGMAS[-2])),
                             ("sigma >= 1", cond >= 1.0)]
                else:
                    masks = [("t <= 0.01", cond <= 0.01), ("0.01 < t <= 0.05", (cond > 0.01) & (cond <= 0.05)),
                             ("t > 0.5", cond > 0.5)]
                for label, mask in masks:
                    endpoint.append({"model": kind, "seed": s, "region": label, "n": int(mask.sum()),
                                     "unweighted_score_mse": float(np.mean((s_hat[mask] - s_true[mask]) ** 2)),
                                     "mean_true_score_sq": float(np.mean(s_true[mask] ** 2))})
    return pd.DataFrame(rows), pd.DataFrame(endpoint)


def _switched(name, learned, oracle, p_star):
    """Oracle field during the first p_star of generation progress, learned field afterwards."""
    if name == "NCSN":
        return lambda x, sig: (learned(x, sig) if np.argmin(np.abs(np.log(SIGMAS) - np.log(sig))) / len(SIGMAS)
                               >= p_star else oracle(x, sig))
    if name.startswith("FM"):
        return lambda x, r: learned(x, r) if r >= p_star else oracle(x, r)
    return lambda x, t: learned(x, t) if 1.0 - t >= p_star else oracle(x, t)   # DDPM / VP: progress = 1 - t


def g2_field_swap(gamma, models, p_stars=(0.0, 0.25, 0.5, 0.75, 0.9, 1.0)):
    """Localize learning error in generation time: learned field only after progress p*."""
    rows = []
    for name in ("DDPM", "NCSN", "VP-SDE", "PF-ODE Euler", "FM Euler"):
        kind, ref = SAMPLERS[name]
        for s in TRAIN_SEEDS:
            for p in p_stars:
                rng = rng_for(2, SAMPLER_ID[name], 1000, s, 0)          # same CRN seed as G.2, rep 0
                run = run_sampler(name, _switched(name, models[kind, s], ORACLE[kind], p), 1000, rng,
                                  "practical", gamma)
                rows.append(_row(name, "switched", "practical", 1000, run.nfe, run.wall, run.x, ref,
                                 model_seed=s, p_star=p))
    return pd.DataFrame(rows)


def g2_budget_check(gamma, steps=LONG_STEPS):
    """Same protocol with 4x the training updates, evaluated at N = 1000 with the G.2 seeds."""
    infos = train_all(steps=steps, prefix="long_")
    torch.set_num_threads(SAMPLING_THREADS)
    models = load_models("long_")
    rows = []
    for name, (kind, ref) in SAMPLERS.items():
        for s in TRAIN_SEEDS:
            for rep in range(2):
                rng = rng_for(2, SAMPLER_ID[name], 1000, s, rep)
                run = run_sampler(name, models[kind, s], 1000, rng, "practical", gamma)
                rows.append(_row(name, f"learned ({steps} updates)", "practical", 1000, run.nfe, run.wall,
                                 run.x, ref, model_seed=s, rep=rep))
    fe, _ = field_errors(models)
    return pd.DataFrame(rows), fe, infos


# ---------------------------------------------------------------------------
# G.4 ablations
# ---------------------------------------------------------------------------
def g4_ddpm_variance(models):
    rows = []
    for variance in ("tilde", "beta", "moment"):
        for N in BUDGETS:
            for rep in range(ORACLE_REPS):
                rng = rng_for(4, 1, N, 0, rep)            # identical init and noise across arms
                run = ddpm_gaussian(eps_star, P_ONE.sample(N_GEN, rng), rng, K=N, variance=variance)
                rows.append(_row("DDPM", "oracle", "exact", N, run.nfe, run.wall, run.x, P_DATA,
                                 variance=variance, rep=rep))
            for s in TRAIN_SEEDS:
                rng = rng_for(4, 2, N, s, 0)
                run = ddpm_gaussian(models["ddpm", s], rng.standard_normal(N_GEN), rng, K=N, variance=variance)
                rows.append(_row("DDPM", "learned", "practical", N, run.nfe, run.wall, run.x, P_DATA,
                                 variance=variance, model_seed=s))
    return pd.DataFrame(rows)


def g4_ncsn_mixing(gamma):
    rows, levels = [], []
    arms = [("fixed h", gamma, M) for M in (4, 10, 20, 40, 100, 200, 400)]
    arms += [("fixed Mh", gamma * f, int(round(40 / f))) for f in (2.0, 1.0, 0.5, 0.25, 0.125)]
    for arm, g, M in arms:
        for rep in range(5):
            rng = rng_for(4, 3, M, int(round(g * 1e4)), rep)
            run = annealed_langevin(score_ve, Q_SIGMA1.sample(N_GEN, rng), rng, M=M, gamma=g,
                                    snap_levels=range(len(SIGMAS)))
            rows.append({"arm": arm, "gamma": g, "M": M, "M_gamma": M * g, "rep": rep, "nfe": run.nfe,
                         "wall_s": run.wall, **evaluate(run.x, Q_SIGMAL)})
            if rep == 0:
                for l, (prog, ys) in enumerate(sorted(run.snaps.items())):
                    law = law_ve(SIGMAS[l])
                    levels.append({"arm": arm, "gamma": g, "M": M, "level": l + 1, "sigma": SIGMAS[l],
                                   "chain_var": ys.var(ddof=1), "exact_var": law.var,
                                   "chain_mean": ys.mean(), "exact_mean": law.mean,
                                   "w1_vs_level_law": w1_distance(ys, law)})
    return pd.DataFrame(rows), pd.DataFrame(levels)


# ---------------------------------------------------------------------------
def environment():
    import matplotlib
    import scipy
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform(), "cpu": cpu, "device": "cpu",
            "sampling_torch_threads": SAMPLING_THREADS, "training_torch_threads_per_job": 4,
            "training_jobs_in_parallel": 12}


def main():
    RESULTS.mkdir(exist_ok=True)
    timings = {}
    t0 = time.perf_counter()
    pilot, gamma = ncsn_gamma_pilot()
    pilot.to_csv(RESULTS / "C2_gamma_pilot.csv", index=False)
    timings["gamma_pilot_s"] = time.perf_counter() - t0
    print(pilot.to_string(index=False), "\nselected gamma =", gamma, flush=True)

    t0 = time.perf_counter()
    g1, inter = g1_oracle(gamma)
    g1.to_csv(RESULTS / "G1_oracle.csv", index=False)
    inter.to_csv(RESULTS / "G1_exact_ddpm_intermediate.csv", index=False)
    iid_baseline().to_csv(RESULTS / "G3_iid_baseline.csv", index=False)
    timings["G1_s"] = time.perf_counter() - t0
    print("G.1 done", flush=True)

    t0 = time.perf_counter()
    infos = train_all()
    timings["training_total_wall_s"] = time.perf_counter() - t0
    print("training done", flush=True)

    torch.set_num_threads(SAMPLING_THREADS)
    models = load_models()
    t0 = time.perf_counter()
    g2_learned(gamma, models).to_csv(RESULTS / "G2_samplers.csv", index=False)
    fe, ep = field_errors(models)
    fe.to_csv(RESULTS / "G2_field_errors.csv", index=False)
    ep.to_csv(RESULTS / "G2_endpoint_score_errors.csv", index=False)
    swap = g2_field_swap(gamma, models)
    swap.to_csv(RESULTS / "G2_field_swap.csv", index=False)
    timings["G2_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    long_rows, long_fe, long_infos = g2_budget_check(gamma)
    long_rows.to_csv(RESULTS / "G2_budget_check.csv", index=False)
    long_fe.to_csv(RESULTS / "G2_budget_check_field_errors.csv", index=False)
    timings["G2_budget_check_s"] = time.perf_counter() - t0
    torch.set_num_threads(SAMPLING_THREADS)

    t0 = time.perf_counter()
    g4_ddpm_variance(models).to_csv(RESULTS / "G4_ddpm_variance.csv", index=False)
    mix, lev = g4_ncsn_mixing(gamma)
    mix.to_csv(RESULTS / "G4_ncsn_mixing.csv", index=False)
    lev.to_csv(RESULTS / "G4_ncsn_levels.csv", index=False)
    timings["G4_s"] = time.perf_counter() - t0

    repro = {"environment": environment(), "selected_gamma": gamma, "timings": timings,
             "seeds": {"data": 2026, "training": list(TRAIN_SEEDS), "validation_noise": 2027,
                       "field_error_noise": FIELD_SEED, "gamma_pilot": PILOT_SEED,
                       "sampling": "SeedSequence([family, sampler_id, N, model_seed, rep])"},
             "protocol": {"n_generated": N_GEN, "budgets": list(BUDGETS), "oracle_reps": ORACLE_REPS,
                          "learned_sampling_reps_per_model": LEARNED_REPS, "iid_reps": IID_REPS,
                          "delta": DELTA, "sigmas": SIGMAS.tolist(), "vp_grid": "uniform in t from 1 to delta",
                          "fm_grid": "uniform in r from 0 to 1", "ddpm_grid": "t_j = j/K, schedule (3)",
                          "heun": "N/2 steps, 2 evaluations per step"},
             "training": [{k: v for k, v in i.items() if k != "history"} for i in infos],
             "training_budget_check": [{k: v for k, v in i.items() if k != "history"} for i in long_infos]}
    with open(RESULTS / "repro.json", "w") as fh:
        json.dump(repro, fh, indent=1)
    print(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
