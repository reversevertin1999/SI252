"""Part I.1: coupling, quantile transport, and straightness.

Compares the independent FM pairing with the oracle quantile (comonotone) coupling
Z = Phi^{-1}(U0), D = F_data^{-1}(U0), and with a data-driven minibatch rank ("sorted")
coupling that pairs sorted noise with sorted data inside each batch of 256.
Run:  python -m hw4.partI   (after python -m hw4.partG, whose independent-coupling FM
checkpoints are reused here).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy import integrate
from scipy.special import log_ndtr, logsumexp, ndtri

from . import RESULTS
from .data import MU_MINUS, MU_PLUS, P_DATA, W_MINUS, W_PLUS, make_datasets
from .fields import corruption_fields, log_density, u_star
from .metrics import ks_distance, w1_distance
from .samplers import fm_ode
from .train import TRAIN_SEEDS, train_model

NFES = (1, 2, 4, 8, 16, 32, 100)
N_GEN = 20_000
REPS = 3
COUPLINGS = {"independent": "fm", "quantile": "fmq", "sorted": "fms"}   # coupling -> checkpoint prefix
FIELD_SEED = 2029


# ---------------------------------------------------------------------------
# Oracle quantile transport T(z) = F_data^{-1}(Phi(z)) by bisection in log space
# ---------------------------------------------------------------------------
def _log_cdf(x):
    return logsumexp(np.stack([np.log(W_PLUS) + log_ndtr(x - MU_PLUS),
                               np.log(W_MINUS) + log_ndtr(x - MU_MINUS)]), axis=0)


def _log_sf(x):
    return logsumexp(np.stack([np.log(W_PLUS) + log_ndtr(MU_PLUS - x),
                               np.log(W_MINUS) + log_ndtr(MU_MINUS - x)]), axis=0)


def transport_map(z, iters=200):
    """Solve log F(x) = log Phi(z) for z <= 0 and log S(x) = log Phi(-z) for z > 0 (both tails accurate)."""
    z = np.asarray(z, dtype=float)
    lo, hi = np.full(z.shape, -80.0), np.full(z.shape, 80.0)
    neg = z <= 0
    target = np.where(neg, log_ndtr(z), log_ndtr(-z))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        gap = np.where(neg, _log_cdf(mid) - target, target - _log_sf(mid))   # increasing in mid
        lo, hi = np.where(gap < 0, mid, lo), np.where(gap < 0, hi, mid)
        if np.max(hi - lo) < 1e-14:
            break
    return 0.5 * (lo + hi)


class QuantileField:
    """Velocity of the quantile-coupling path: u_q(x, r) = T(z) - z where (1-r) z + r T(z) = x.

    T is tabulated once on a fine grid; for each r the monotone map z -> (1-r) z + r T(z)
    is inverted by interpolation (the paths are straight, so u_q is constant along them).
    """

    def __init__(self, zmax=9.0, n=360_001):
        self.zg = np.linspace(-zmax, zmax, n)
        self.Tg = transport_map(self.zg)

    def T(self, z):
        return np.interp(z, self.zg, self.Tg)

    def __call__(self, x, r):
        x = np.asarray(x, dtype=float)
        r = float(r)
        z = np.interp(x, (1.0 - r) * self.zg + r * self.Tg, self.zg)
        return self.T(z) - z

    def pointwise(self, x, r):
        """Same field for per-sample times r (vectorized bisection in z)."""
        lo, hi = np.full(x.shape, self.zg[0]), np.full(x.shape, self.zg[-1])
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            gap = (1 - r) * mid + r * self.T(mid) - x
            lo, hi = np.where(gap < 0, mid, lo), np.where(gap < 0, hi, mid)
        z = 0.5 * (lo + hi)
        return self.T(z) - z


# ---------------------------------------------------------------------------
# Theory checks
# ---------------------------------------------------------------------------
def terminal_map_check():
    """Independent-coupling oracle ODE solved to tolerance 1e-11: x_1(z) should equal T(z)."""
    rows = []
    for z0 in np.linspace(-3.0, 3.0, 25):
        sol = integrate.solve_ivp(lambda r, x: u_star(x, r), (0.0, 1.0), [z0], rtol=1e-11, atol=1e-12)
        rows.append({"z": z0, "x1_independent_ODE": sol.y[0, -1], "T(z)": float(transport_map(np.array([z0]))[0])})
    df = pd.DataFrame(rows)
    df["abs_diff"] = (df["x1_independent_ODE"] - df["T(z)"]).abs()
    return df


def conditional_variance_curve(rs=np.linspace(0.0, 1.0, 101)):
    """E[Var(D - Z | V_r)] for independent pairing; given C it equals 1/v_r, plus the
    between-component term ((1-r)/v_r)^2 Var(mu_C | V_r).  It is 0 for the quantile coupling."""
    out = []
    for r in rs:
        v = r * r + (1 - r) ** 2

        def integrand(x):
            resp = corruption_fields(x, r, 1 - r)["resp"]
            cond_var = 1.0 / v + ((1 - r) / v) ** 2 * (MU_PLUS - MU_MINUS) ** 2 * resp * (1 - resp)
            return cond_var * np.exp(log_density(x, r, 1 - r))

        out.append({"r": r, "E_cond_var_independent": integrate.quad(integrand, -40, 40, limit=400)[0]})
    return pd.DataFrame(out)


def path_statistics(field, x0, n_steps=2000):
    """Heun on a fine grid; kinetic energy E int u^2 dr and curvature E int (du/dr along path)^2 dr."""
    rs = np.linspace(0.0, 1.0, n_steps + 1)
    h = rs[1] - rs[0]
    x = x0.copy()
    u_prev = field(x, 0.0)
    kin = curv = 0.0
    for n in range(n_steps):
        d2 = field(x + h * u_prev, rs[n + 1])
        x = x + 0.5 * h * (u_prev + d2)
        u_new = field(x, rs[n + 1])
        kin += h * np.mean(0.5 * (u_prev**2 + u_new**2))
        curv += h * np.mean(((u_new - u_prev) / h) ** 2)
        u_prev = u_new
    return {"kinetic_energy": kin, "curvature": curv, "x1": x}


# ---------------------------------------------------------------------------
# Training and sampling
# ---------------------------------------------------------------------------
def _train_job(job):
    coupling, seed = job
    train, val, _ = make_datasets()
    net, info = train_model("fm", train, val, seed, coupling=coupling, threads=4)
    torch.save(net.state_dict(), RESULTS / "models" / f"{COUPLINGS[coupling]}_seed{seed}.pt")
    return info


def train_couplings():
    jobs = [(c, s) for c in ("quantile", "sorted") for s in TRAIN_SEEDS]
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as ex:
        infos = list(ex.map(_train_job, jobs))
    with open(RESULTS / "I1_train_info.json", "w") as fh:
        json.dump(infos, fh, indent=1)
    return infos


def sample_rows(field, label, coupling, model_seed, nfes=NFES, reps=REPS, method="euler"):
    rows = []
    for nfe in nfes:
        for rep in range(reps):
            rng = np.random.default_rng(np.random.SeedSequence([5, nfe, rep]))   # same noise for every field
            run = fm_ode(field, rng.standard_normal(N_GEN), nfe, method=method)
            rows.append({"field": label, "coupling": coupling, "model_seed": model_seed, "method": method,
                         "nfe": run.nfe, "rep": rep, "wall_s": run.wall,
                         "w1": w1_distance(run.x, P_DATA), "ks": ks_distance(run.x, P_DATA),
                         "mean_err": abs(run.x.mean() - P_DATA.mean),
                         "var_err": abs(run.x.var(ddof=1) - P_DATA.var)})
    return rows


def convergence_reference(models, qf, reps=REPS):
    """Paired integrator/convergence control: identical initial samples within each rep.

    Unlike the NFE curves (independent evaluation noise at each budget), this control
    compares Euler and Heun at 100 NFE and Heun at 1000/2000 NFE for every field with
    the same 20,000 initial particles.  It therefore isolates integration error from
    learned-field/terminal-map error.  No models are trained here.
    """
    fields = [("oracle", "independent", -1, u_star), ("oracle", "quantile", -1, qf)]
    for coupling, prefix in COUPLINGS.items():
        for s in TRAIN_SEEDS:
            fields.append(("learned", coupling, s, models[coupling][prefix, s]))
    rows = []
    for rep in range(reps):
        x0 = np.random.default_rng(np.random.SeedSequence([8, rep])).standard_normal(N_GEN)
        for label, coupling, seed, field in fields:
            for method, nfe in (("euler", 100), ("heun", 100), ("heun", 1000), ("heun", 2000)):
                run = fm_ode(field, x0.copy(), nfe, method=method)
                rows.append({"field": label, "coupling": coupling, "model_seed": seed, "method": method,
                             "nfe": run.nfe, "rep": rep, "wall_s": run.wall,
                             "w1": w1_distance(run.x, P_DATA), "ks": ks_distance(run.x, P_DATA),
                             "mean_err": abs(run.x.mean() - P_DATA.mean),
                             "var_err": abs(run.x.var(ddof=1) - P_DATA.var)})
        print(f"  paired convergence rep {rep} done", flush=True)
    return pd.DataFrame(rows)


def main():
    from .partG import load_models
    t_start = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    qf = QuantileField()

    tm = terminal_map_check()
    tm.to_csv(RESULTS / "I1_terminal_map.csv", index=False)
    cv = conditional_variance_curve()
    cv.to_csv(RESULTS / "I1_conditional_variance.csv", index=False)
    floor = float(integrate.trapezoid(cv["E_cond_var_independent"], cv["r"]))
    print("max |x1_ODE - T(z)| =", tm["abs_diff"].max(), "| CFM loss floor (independent) =", floor, flush=True)

    x0 = np.random.default_rng(np.random.SeedSequence([5, 0, 99])).standard_normal(N_GEN)
    w2sq = float(np.mean((transport_map(x0) - x0) ** 2))
    stats = []
    for label, field in (("independent oracle", u_star), ("quantile oracle", qf)):
        st = path_statistics(field, x0)
        stats.append({"field": label, "kinetic_energy": st["kinetic_energy"], "curvature": st["curvature"],
                      "w1_terminal": w1_distance(st["x1"], P_DATA)})
    rows = sample_rows(u_star, "oracle", "independent", -1) + sample_rows(qf, "oracle", "quantile", -1)
    print("oracle part done; W2^2 =", w2sq, flush=True)

    (RESULTS / "models").mkdir(exist_ok=True)
    infos = train_couplings()
    torch.set_num_threads(16)
    models = {c: load_models("", kinds=(p,)) for c, p in COUPLINGS.items()}
    reference = convergence_reference(models, qf)
    reference.to_csv(RESULTS / "I1_convergence_reference.csv", index=False)
    for coupling, prefix in COUPLINGS.items():
        for s in TRAIN_SEEDS:
            field = models[coupling][prefix, s]
            rows += sample_rows(field, "learned", coupling, s)
            rows += sample_rows(field, "learned", coupling, s, nfes=(1000,), reps=1, method="heun")
            st = path_statistics(field, x0, n_steps=1000)
            stats.append({"field": f"{coupling} learned", "seed": s, "kinetic_energy": st["kinetic_energy"],
                          "curvature": st["curvature"], "w1_terminal": w1_distance(st["x1"], P_DATA)})
        print(f"  {coupling}: learned curves done", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "I1_nfe_curves.csv", index=False)
    stats_df = pd.DataFrame(stats)
    stats_df["W2_squared"] = w2sq
    stats_df.to_csv(RESULTS / "I1_path_statistics.csv", index=False)

    # Field errors on held-out interpolants.  The sorted coupling has no closed-form field for
    # batch size 256, so it is compared with its large-batch limit, the quantile field.
    _, val, _ = make_datasets()
    rng = np.random.default_rng(FIELD_SEED)
    d = np.tile(val, 4)
    r = rng.random(d.size)
    z_ind = rng.standard_normal(d.size)
    z_q = ndtri(np.clip(P_DATA.cdf(d), 1e-15, 1 - 1e-15))
    x_ind, x_q = (1 - r) * z_ind + r * d, (1 - r) * z_q + r * d
    exact_ind, exact_q = u_star(x_ind, r), qf.pointwise(x_q, r)
    fe_rows = []
    for coupling, prefix in COUPLINGS.items():
        x, z, exact = (x_ind, z_ind, exact_ind) if coupling == "independent" else (x_q, z_q, exact_q)
        for s in TRAIN_SEEDS:
            pred = models[coupling][prefix, s].raw(x, r)
            fe_rows.append({"coupling": coupling, "seed": s,
                            "reference_field": "u* (13)" if coupling == "independent" else "quantile u_q",
                            "field_mse": float(np.mean((pred - exact) ** 2)),
                            "loss_vs_conditional_target": float(np.mean((pred - (d - z)) ** 2)),
                            "irreducible_cond_var": float(np.mean(((d - z) - exact) ** 2))})
    pd.DataFrame(fe_rows).to_csv(RESULTS / "I1_field_errors.csv", index=False)
    with open(RESULTS / "I1_summary.json", "w") as fh:
        json.dump({"cfm_loss_floor_independent": floor, "W2_squared": w2sq,
                   "max_terminal_map_diff": float(tm["abs_diff"].max()),
                   "convergence_reference": {"seed_family": 8, "reps": REPS,
                                             "methods_nfe": [["euler", 100], ["heun", 100], ["heun", 1000], ["heun", 2000]]},
                   "runtime_s": time.perf_counter() - t_start,
                   "training": [{k: v for k, v in i.items() if k != "history"} for i in infos]}, fh, indent=1)
    print("Part I done in", time.perf_counter() - t_start, "s")


if __name__ == "__main__":
    main()
