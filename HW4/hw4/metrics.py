"""Sample-quality metrics against an exact mixture law.

W1 is computed exactly as int |F_n - F| dx, tails included: on each gap between
order statistics F_n is constant, so the integral reduces to the antiderivatives
G(x) = int_{-inf}^x F and H(x) = int_x^inf (1 - F), split at the crossing point
F(x*) = i/n (bisection to 1e-13).  No plotting window or truncation is used.
"""
from __future__ import annotations

import numpy as np

from .data import P_DATA, W_PLUS, GaussMix


def ks_distance(x, law: GaussMix) -> float:
    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    F = law.cdf(xs)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - F), np.max(F - (i - 1) / n)))


def _crossing(law: GaussMix, lo, hi, c, tol=1e-13):
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = law.cdf(mid) < c
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        if hi.size == 0 or np.max(hi - lo) < tol:
            break
    return 0.5 * (lo + hi)


def w1_distance(x, law: GaussMix) -> float:
    xs = np.sort(np.asarray(x, dtype=float))
    n = xs.size
    total = float(law.int_cdf(xs[0]) + law.int_sf(xs[-1]))   # exact tails
    a, b = xs[:-1], xs[1:]
    c = np.arange(1, n) / n
    Fa, Fb = law.cdf(a), law.cdf(b)
    Ga, Gb = law.int_cdf(a), law.int_cdf(b)
    width = b - a
    above = Fb <= c                     # F below the step on the whole gap
    below = Fa >= c                     # F above the step on the whole gap
    out = np.where(above, c * width - (Gb - Ga), 0.0)
    out = np.where(below, (Gb - Ga) - c * width, out)
    cross = ~(above | below)
    if np.any(cross):
        ac, bc, cc = a[cross], b[cross], c[cross]
        xstar = _crossing(law, ac.copy(), bc.copy(), cc)
        Gs = law.int_cdf(xstar)
        out[cross] = (cc * (xstar - ac) - (Gs - Ga[cross])) + ((Gb[cross] - Gs) - cc * (bc - xstar))
    return total + float(np.sum(out))


def evaluate(x, ref: GaussMix | None = None) -> dict:
    """Full G.3 diagnostic list against p_data, plus endpoint-specific checks vs ``ref``."""
    x = np.asarray(x, dtype=float)
    out = {
        "mean_err": abs(x.mean() - P_DATA.mean),
        "var_err": abs(x.var(ddof=1) - P_DATA.var),
        "ks": ks_distance(x, P_DATA),
        "w1": w1_distance(x, P_DATA),
        "pos_mass_err": abs(np.mean(x > 0) - P_DATA.sf(0.0)),
        "resp_err": abs(np.mean(P_DATA.resp_plus(x)) - W_PLUS),
        "nonfinite": int(np.sum(~np.isfinite(x))),
        "var_bias": x.var(ddof=1) - P_DATA.var,          # signed: < 0 means under-dispersed
    }
    if ref is not None:
        out.update({
            "ref": ref.name,
            "mean_err_ref": abs(x.mean() - ref.mean),
            "var_err_ref": abs(x.var(ddof=1) - ref.var),
            "ks_ref": ks_distance(x, ref),
            "w1_ref": w1_distance(x, ref),
            "var_bias_ref": x.var(ddof=1) - ref.var,
        })
    return out
