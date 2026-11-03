"""Noise schedules and exact (oracle) fields.

All oracle fields reuse ONE routine, ``corruption_fields``: for Y = aD + bZ it
returns the responsibility (stable logistic), the posterior mean of mu_C, the
score, E[D|Y] and E[Z|Y].  a and b may be arrays that broadcast against y.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp

from .data import LOG_ODDS_PRIOR, LOG_SQRT_2PI, MU_MINUS, MU_PLUS, W_MINUS, W_PLUS, corrupted_law

# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------
BETA_MIN, BETA_MAX = 0.1, 20.0
DELTA = 1e-3                      # VP endpoint cutoff
SIGMA_1, SIGMA_L, L_LEVELS = 10.0, 0.05, 25
K_TRAIN = 1000


def beta_vp(t):
    return BETA_MIN + (BETA_MAX - BETA_MIN) * np.asarray(t, dtype=float)


def B_vp(t):
    t = np.asarray(t, dtype=float)
    return BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t * t


def a_vp(t):
    return np.exp(-0.5 * B_vp(t))


def b2_vp(t):
    return -np.expm1(-B_vp(t))


def b_vp(t):
    return np.sqrt(b2_vp(t))


def ddpm_schedule(K: int):
    """Arrays indexed by j = 0..K (index 0 of alpha/beta unused)."""
    t = np.arange(K + 1) / K
    Bt = B_vp(t)
    alpha = np.ones(K + 1)
    beta = np.zeros(K + 1)
    dB = np.diff(Bt)
    alpha[1:] = np.exp(-dB)
    beta[1:] = -np.expm1(-dB)
    abar = np.exp(-Bt)
    one_minus_abar = -np.expm1(-Bt)
    return {"K": K, "t": t, "alpha": alpha, "beta": beta, "abar": abar, "one_minus_abar": one_minus_abar}


def ncsn_sigmas(L: int = L_LEVELS, s1: float = SIGMA_1, sL: float = SIGMA_L):
    ell = np.arange(L)
    return s1 * (sL / s1) ** (ell / (L - 1))


SIGMAS = ncsn_sigmas()


# ---------------------------------------------------------------------------
# The reusable Gaussian-corruption calculation (Part A.2)
# ---------------------------------------------------------------------------
def log_density(y, a, b):
    """log p_{a,b}(y) by log-sum-exp."""
    y = np.asarray(y, dtype=float)
    v = np.asarray(a, dtype=float) ** 2 + np.asarray(b, dtype=float) ** 2
    comps = np.stack(np.broadcast_arrays(np.log(W_PLUS) - (y - a * MU_PLUS) ** 2 / (2 * v),
                                         np.log(W_MINUS) - (y - a * MU_MINUS) ** 2 / (2 * v)))
    return logsumexp(comps, axis=0) - LOG_SQRT_2PI - 0.5 * np.log(v)


def corruption_fields(y, a, b):
    y = np.asarray(y, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    v = a * a + b * b
    logit = LOG_ODDS_PRIOR + (MU_PLUS - MU_MINUS) * a * (y - 0.5 * a * (MU_PLUS + MU_MINUS)) / v
    r = expit(logit)
    m = r * MU_PLUS + (1.0 - r) * MU_MINUS
    score = (a * m - y) / v
    return {"v": v, "logit": logit, "resp": r, "m": m, "score": score,
            "post_D": (b * b * m + a * y) / v, "post_Z": b * (y - a * m) / v}


def score_ab(y, a, b):
    return corruption_fields(y, a, b)["score"]


# ---------------------------------------------------------------------------
# Oracle fields in the units used by each sampler
# ---------------------------------------------------------------------------
def score_vp(x, t):
    return score_ab(x, a_vp(t), b_vp(t))


def eps_star(x, t):
    """E[Z | X_t = x] = -b(t) s_t(x); also the DDPM optimum at t = t_j."""
    return corruption_fields(x, a_vp(t), b_vp(t))["post_Z"]


def score_ve(y, sigma):
    return score_ab(y, 1.0, sigma)


def u_star(x, r):
    """Linear flow-matching velocity ((2r-1)x + (1-r) m_r(x)) / v_r, stable on [0, 1]."""
    r = np.asarray(r, dtype=float)
    f = corruption_fields(x, r, 1.0 - r)
    return ((2.0 * r - 1.0) * np.asarray(x, dtype=float) + (1.0 - r) * f["m"]) / f["v"]


def du_star_dx(x, r):
    r = np.asarray(r, dtype=float)
    f = corruption_fields(x, r, 1.0 - r)
    rr = f["resp"]
    dm = (MU_PLUS - MU_MINUS) ** 2 * r * rr * (1.0 - rr) / f["v"]
    return ((2.0 * r - 1.0) + (1.0 - r) * dm) / f["v"]


# ---------------------------------------------------------------------------
# Exact laws used as references
# ---------------------------------------------------------------------------
def law_vp(t, name=""):
    return corrupted_law(float(a_vp(t)), float(b_vp(t)), name)


def law_ve(sigma, name=""):
    return corrupted_law(1.0, float(sigma), name)


def law_fm(r, name=""):
    return corrupted_law(float(r), float(1.0 - r), name)


P_DELTA = law_vp(DELTA, "p_delta")
P_ONE = law_vp(1.0, "p_1")
Q_SIGMA1 = law_ve(SIGMA_1, "q_sigma1")
Q_SIGMAL = law_ve(SIGMA_L, "q_sigmaL")
