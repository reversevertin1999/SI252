"""The six samplers of Part G.1.  Every field is a callable f(x, c) -> array.

Conventions (the field units are those of the training targets):
  * DDPM:  eps(x, t_j)        noise predictor at physical time t_j = j/K
  * NCSN:  score(y, sigma)    VE score s_sigma(y)
  * VP:    score(x, t)        VP score s_t(x)
  * FM:    vel(x, r)          linear flow-matching velocity
Each sampler returns a ``Run``; ``progress`` runs from 0 (noise) to 1 (data).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .data import MU_MINUS, MU_PLUS
from .fields import DELTA, SIGMAS, beta_vp, corruption_fields, ddpm_schedule


@dataclass
class Run:
    x: np.ndarray
    nfe: int
    wall: float = 0.0
    progress: list = field(default_factory=list)   # recorded generation progress
    traj: list = field(default_factory=list)       # first `keep` particles at each record
    snaps: dict = field(default_factory=dict)      # progress -> full copy (selected steps)

    def finish(self):
        self.traj = np.array(self.traj) if self.traj else None
        self.progress = np.array(self.progress) if self.progress else None
        return self


class _Recorder:
    def __init__(self, keep: int, snap_steps):
        self.keep, self.snap_steps = keep, set(snap_steps)

    def __call__(self, run: Run, step: int, prog: float, x: np.ndarray):
        if self.keep:
            run.progress.append(prog)
            run.traj.append(x[: self.keep].copy())
        if step in self.snap_steps:
            run.snaps[round(float(prog), 6)] = x.copy()


# ---------------------------------------------------------------------------
# DDPM
# ---------------------------------------------------------------------------
def ddpm_exact(x, rng, K, keep=0, snap_js=()):
    """Exact reverse-mixture sampler; transitions are a control cost, not NFE."""
    sch = ddpm_schedule(K)
    rec = _Recorder(keep, [K - j for j in snap_js])
    run = Run(x=None, nfe=0)
    t0 = time.perf_counter()
    rec(run, 0, 0.0, x)
    for j in range(K, 0, -1):
        f = corruption_fields(x, np.sqrt(sch["abar"][j]), np.sqrt(sch["one_minus_abar"][j]))
        plus = rng.random(x.shape) < f["resp"]
        mu = np.where(plus, MU_PLUS, MU_MINUS)
        x = (np.sqrt(sch["alpha"][j]) * x + sch["beta"][j] * np.sqrt(sch["abar"][j - 1]) * mu
             + np.sqrt(sch["beta"][j]) * rng.standard_normal(x.shape))
        rec(run, K - j + 1, 1.0 - sch["t"][j - 1], x)
    run.x, run.wall = x, time.perf_counter() - t0
    return run.finish()


def ddpm_gaussian(eps_fn, x, rng, K, variance="tilde", keep=0, snap_js=()):
    """Gaussian DDPM ancestral sampler (Ho et al. 2020, Algorithm 2).

    variance: 'tilde' (beta_tilde_j), 'beta' (beta_j) or 'moment' (moment-matched oracle
    variance beta_j + 16 beta_j^2 abar_{j-1} R_+ R_-).  The final step is deterministic.
    """
    sch = ddpm_schedule(K)
    a, b1, abar, oma, t = sch["alpha"], sch["beta"], sch["abar"], sch["one_minus_abar"], sch["t"]
    rec = _Recorder(keep, [K - j for j in snap_js])
    run = Run(x=None, nfe=0)
    t0 = time.perf_counter()
    rec(run, 0, 0.0, x)
    for j in range(K, 0, -1):
        eps = eps_fn(x, t[j])
        run.nfe += 1
        mean = (x - b1[j] / np.sqrt(oma[j]) * eps) / np.sqrt(a[j])
        if j == 1:
            x = mean
        else:
            if variance == "tilde":
                v = b1[j] * oma[j - 1] / oma[j]
            elif variance == "beta":
                v = b1[j]
            elif variance == "moment":
                r = corruption_fields(x, np.sqrt(abar[j]), np.sqrt(oma[j]))["resp"]
                v = b1[j] + (MU_PLUS - MU_MINUS) ** 2 * b1[j] ** 2 * abar[j - 1] * r * (1.0 - r)
            else:
                raise ValueError(variance)
            x = mean + np.sqrt(v) * rng.standard_normal(x.shape)
        rec(run, K - j + 1, 1.0 - t[j - 1], x)
    run.x, run.wall = x, time.perf_counter() - t0
    return run.finish()


# ---------------------------------------------------------------------------
# NCSN annealed Langevin dynamics
# ---------------------------------------------------------------------------
def annealed_langevin(score_fn, y, rng, M, gamma, sigmas=SIGMAS, keep=0, snap_levels=()):
    """y <- y + h s(y, sigma_l) + sqrt(2h) xi with h = gamma sigma_l^2, M updates per level."""
    L = len(sigmas)
    rec = _Recorder(keep, [(l + 1) * M for l in snap_levels])
    run = Run(x=None, nfe=0)
    t0 = time.perf_counter()
    rec(run, 0, 0.0, y)
    step = 0
    for l, sig in enumerate(sigmas):
        h = gamma * sig * sig
        for m in range(M):
            y = y + h * score_fn(y, sig) + np.sqrt(2.0 * h) * rng.standard_normal(y.shape)
            run.nfe += 1
            step += 1
            rec(run, step, (l + (m + 1) / M) / L, y)
    run.x, run.wall = y, time.perf_counter() - t0
    return run.finish()


# ---------------------------------------------------------------------------
# VP reverse SDE and probability-flow ODE (physical time t from 1 down to delta)
# ---------------------------------------------------------------------------
def vp_grid(n_steps, delta=DELTA):
    return np.linspace(1.0, delta, n_steps + 1)


def vp_reverse_sde(score_fn, x, rng, N, delta=DELTA, keep=0, snap_steps=()):
    ts = vp_grid(N, delta)
    rec = _Recorder(keep, snap_steps)
    run = Run(x=None, nfe=0)
    t0 = time.perf_counter()
    rec(run, 0, 0.0, x)
    for n in range(N):
        t, h = ts[n], ts[n] - ts[n + 1]
        bt = beta_vp(t)
        x = x + h * (0.5 * bt * x + bt * score_fn(x, t)) + np.sqrt(bt * h) * rng.standard_normal(x.shape)
        run.nfe += 1
        rec(run, n + 1, (1.0 - ts[n + 1]) / (1.0 - delta), x)
    run.x, run.wall = x, time.perf_counter() - t0
    return run.finish()


def vp_pf_ode(score_fn, x, N, delta=DELTA, method="euler", keep=0, snap_steps=()):
    """Euler uses N steps; Heun uses N/2 steps so both spend N field evaluations."""
    n_steps = N if method == "euler" else N // 2
    ts = vp_grid(n_steps, delta)
    vel = lambda z, t: 0.5 * beta_vp(t) * (z + score_fn(z, t))   # dx/dtau, tau = 1 - t
    rec = _Recorder(keep, snap_steps)
    run = Run(x=None, nfe=0)
    t0 = time.perf_counter()
    rec(run, 0, 0.0, x)
    for n in range(n_steps):
        t, h = ts[n], ts[n] - ts[n + 1]
        d1 = vel(x, t)
        run.nfe += 1
        if method == "euler":
            x = x + h * d1
        elif method == "heun":
            d2 = vel(x + h * d1, ts[n + 1])
            run.nfe += 1
            x = x + 0.5 * h * (d1 + d2)
        else:
            raise ValueError(method)
        rec(run, n + 1, (1.0 - ts[n + 1]) / (1.0 - delta), x)
    run.x, run.wall = x, time.perf_counter() - t0
    return run.finish()


# ---------------------------------------------------------------------------
# Flow-matching ODE (r from 0 = noise to 1 = data)
# ---------------------------------------------------------------------------
def fm_ode(vel_fn, x, N, method="euler", keep=0, snap_steps=()):
    n_steps = N if method == "euler" else N // 2
    rs = np.linspace(0.0, 1.0, n_steps + 1)
    rec = _Recorder(keep, snap_steps)
    run = Run(x=None, nfe=0)
    t0 = time.perf_counter()
    rec(run, 0, 0.0, x)
    for n in range(n_steps):
        r, h = rs[n], rs[n + 1] - rs[n]
        d1 = vel_fn(x, r)
        run.nfe += 1
        if method == "euler":
            x = x + h * d1
        elif method == "heun":
            d2 = vel_fn(x + h * d1, rs[n + 1])
            run.nfe += 1
            x = x + 0.5 * h * (d1 + d2)
        else:
            raise ValueError(method)
        rec(run, n + 1, rs[n + 1], x)
    run.x, run.wall = x, time.perf_counter() - t0
    return run.finish()
