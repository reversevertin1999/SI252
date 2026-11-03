"""Parts A-F: analytic checks, the A.1 figure, the E.3 continuity residual, and Part F.

Run:  python -m hw4.partAF
Writes results/partA_checks.csv, results/partE_checks.csv, results/partF.csv and
figures/A1_target.pdf.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.special import expit

from . import FIGURES, RESULTS
from .data import LOG_ODDS_PRIOR, MU_MINUS, MU_PLUS, P_DATA, W_PLUS
from .fields import (a_vp, b2_vp, beta_vp, corruption_fields, du_star_dx, log_density, score_ab,
                     score_ve, u_star)
from .figures import plot_target


def part_a_checks() -> pd.DataFrame:
    rows = []
    # A.1 exact quantities
    rows += [("A.1", "E[D]", P_DATA.mean, -0.4),
             ("A.1", "Var(D)", P_DATA.var, 4.84),
             ("A.1", "P(D>0)", P_DATA.sf(0.0), 0.4 + 0.2 * (1 - 0.9772498680518208)),
             ("A.1", "s_data(0)", P_DATA.score(0.0), -0.4)]
    eR, _ = integrate.quad(lambda x: P_DATA.resp_plus(x) * P_DATA.pdf(x), -np.inf, np.inf)
    rows.append(("A.1", "E[R_+(D)] (quadrature)", eR, W_PLUS))
    # score vs central finite difference of the log-sum-exp log density
    h = 1e-5
    for x0 in (-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0):
        fd = (log_density(x0 + h, 1.0, 0.0) - log_density(x0 - h, 1.0, 0.0)) / (2 * h)
        rows.append(("A-impl", f"score FD check x={x0:+.1f}", float(score_ab(x0, 1.0, 0.0)), float(fd)))
    # A.2 identities checked by direct numerical integration over d (a > 0 and b > 0)
    for a, b, y in ((0.6, 0.8, 0.7), (1.0, 1.0, -1.3), (0.2, 1.5, 2.0)):
        f = corruption_fields(y, a, b)
        kern = lambda d: P_DATA.pdf(d) * np.exp(-0.5 * ((y - a * d) / b) ** 2)
        Z0 = integrate.quad(kern, -np.inf, np.inf)[0]
        ED = integrate.quad(lambda d: d * kern(d), -np.inf, np.inf)[0] / Z0
        EZ = (y - a * ED) / b
        rows.append(("A.2", f"E[D|Y={y}] a={a},b={b}: (y+b^2 s)/a vs quad", float((y + b * b * f['score']) / a), ED))
        rows.append(("A.2", f"E[Z|Y={y}] a={a},b={b}: -b s vs quad", float(-b * f["score"]), EZ))
    # a = 0 is handled by independence: E[D|Y] = E[D]
    f0 = corruption_fields(0.9, 0.0, 1.0)
    rows.append(("A.2", "a=0: E[D|Y] from (b^2 m + a y)/v", float(f0["post_D"]), P_DATA.mean))
    # responsibility logistic form R_+(x) = expit(4x + log(2/3))
    xs = np.linspace(-5, 5, 11)
    direct = W_PLUS * np.exp(-0.5 * (xs - MU_PLUS) ** 2) / (
        W_PLUS * np.exp(-0.5 * (xs - MU_PLUS) ** 2) + (1 - W_PLUS) * np.exp(-0.5 * (xs - MU_MINUS) ** 2))
    rows.append(("A.1", "max |R_+ logistic - direct ratio| on [-5,5]",
                 float(np.max(np.abs(expit(4 * xs + LOG_ODDS_PRIOR) - direct))), 0.0))
    df = pd.DataFrame(rows, columns=["part", "quantity", "computed", "reference"])
    df["abs_diff"] = (df["computed"] - df["reference"]).abs()
    return df


def part_e_checks() -> pd.DataFrame:
    rows = []
    # E.2 endpoint values and derivative check
    for x0 in (-1.0, 0.0, 1.0, 2.5):
        rows.append(("E.2", f"u*(x={x0},r=0) vs -x-0.4", float(u_star(x0, 0.0)), -x0 - 0.4))
        rows.append(("E.2", f"u*(x={x0},r=1) vs x", float(u_star(x0, 1.0)), x0))
    h = 1e-6
    for x0, r in ((-2.0, 0.0), (0.3, 0.37), (1.0, 0.5), (-0.5, 0.9), (2.0, 1.0)):
        fd = (u_star(x0 + h, r) - u_star(x0 - h, r)) / (2 * h)
        rows.append(("E.2", f"du*/dx at (x={x0}, r={r}) vs FD", float(du_star_dx(x0, r)), float(fd)))
    # E.3 continuity residual  d_r rho + d_x(rho u*) at interior points
    hr = 1e-5
    for x0, r in ((-3.0, 0.2), (-1.0, 0.35), (0.0, 0.5), (1.0, 0.5), (2.0, 0.75), (0.5, 0.9)):
        rho = lambda rr: np.exp(log_density(x0, rr, 1.0 - rr))
        d_r = (rho(r + hr) - rho(r - hr)) / (2 * hr)
        p = rho(r)
        flux_x = p * score_ab(x0, r, 1.0 - r) * u_star(x0, r) + p * du_star_dx(x0, r)
        rows.append(("E.3", f"d_r rho = {d_r:.8f}, d_x(rho u) = {flux_x:.8f} at (x={x0}, r={r})",
                     float(d_r + flux_x), 0.0))
    df = pd.DataFrame(rows, columns=["part", "quantity", "computed", "reference"])
    df["abs_diff"] = (df["computed"] - df["reference"]).abs()
    return df


def part_f() -> pd.DataFrame:
    rows = []
    add = lambda sub, name, val: rows.append((sub, name, float(val)))
    # F.1 two-step schedule beta_1 = 0.1, beta_2 = 0.2
    b1, b2 = 0.1, 0.2
    a1, a2 = 1 - b1, 1 - b2
    ab1, ab2 = a1, a1 * a2
    x2, xi = 0.5, 0.4
    f = corruption_fields(x2, np.sqrt(ab2), np.sqrt(1 - ab2))
    eps = f["post_Z"]
    mu = (x2 - b2 / np.sqrt(1 - ab2) * eps) / np.sqrt(a2)
    bt2 = b2 * (1 - ab1) / (1 - ab2)
    add("F.1", "abar_2", ab2)
    add("F.1", "R_+(x_2) in p_2", f["resp"])
    add("F.1", "s_2(x_2)", f["score"])
    add("F.1", "eps*(x_2,2)", eps)
    add("F.1", "mu*(x_2,2)", mu)
    add("F.1", "beta_tilde_2", bt2)
    add("F.1", "x_1^DDPM", mu + np.sqrt(bt2) * xi)
    r = f["resp"]
    shift = (MU_PLUS) * b2 * np.sqrt(ab1)
    add("F.1", "exact component mean (+)", np.sqrt(a2) * x2 + shift)
    add("F.1", "exact component mean (-)", np.sqrt(a2) * x2 - shift)
    add("F.1", "exact component variance (beta_2)", b2)
    add("F.1", "exact total mean", np.sqrt(a2) * x2 + b2 * np.sqrt(ab1) * f["m"])
    add("F.1", "exact total variance", b2 + 16 * b2**2 * ab1 * r * (1 - r))
    # F.2 one annealed Langevin step at sigma = 1
    sig, y, h, xi = 1.0, 0.5, 0.02, -0.3
    f = corruption_fields(y, 1.0, sig)
    add("F.2", "R_+(y) in q_1", f["resp"])
    add("F.2", "s_1^VE(y)", f["score"])
    add("F.2", "y^+ = y + h s + sqrt(2h) xi", y + h * f["score"] + np.sqrt(2 * h) * xi)
    add("F.2", "posterior mean y + sigma^2 s", y + sig**2 * f["score"])
    # F.3 one reverse-SDE step versus one PF-ODE step
    t, x, h, xi = 0.5, 1.0, 0.01, 0.25
    a, bb2, bt = a_vp(t), b2_vp(t), beta_vp(t)
    f = corruption_fields(x, a, np.sqrt(bb2))
    s = f["score"]
    add("F.3", "beta(t)", bt)
    add("F.3", "a(t)", a)
    add("F.3", "b(t)^2", bb2)
    add("F.3", "R_+(x) in p_t", f["resp"])
    add("F.3", "s_t^VP(x)", s)
    add("F.3", "x_SDE^+", x + h * (0.5 * bt * x + bt * s) + np.sqrt(bt * h) * xi)
    add("F.3", "x_PF^+", x + 0.5 * h * bt * (x + s))
    # F.4 one flow-matching step
    r_, x = 0.5, 1.0
    f = corruption_fields(x, r_, 1 - r_)
    u = u_star(x, r_)
    add("F.4", "R_+(x) in rho_r", f["resp"])
    add("F.4", "score d_x log rho_r(x)", f["score"])
    add("F.4", "u*(x,r)", u)
    add("F.4", "Euler x^+ = x + 0.01 u*", x + 0.01 * u)
    add("F.4", "(14): [x + (1-r) s]/r", (x + (1 - r_) * f["score"]) / r_)
    add("F.4", "u*(1, 0)", u_star(1.0, 0.0))
    add("F.4", "u*(1, 1)", u_star(1.0, 1.0))
    return pd.DataFrame(rows, columns=["sub", "quantity", "value"])


def part_c_checks() -> pd.DataFrame:
    """C.1: distinguish the target second moment 1/sigma^2 from the actual Bayes floor."""
    rows = []
    for sigma in (10.0, 0.05):
        score_second = integrate.quad(
            lambda y: score_ve(y, sigma) ** 2 * np.exp(log_density(y, 1.0, sigma)),
            -np.inf, np.inf, limit=500)[0]
        # E[Var(Z|Y)] = 1 - Var(E[Z|Y]) = 1 - sigma^2 E[s_sigma(Y)^2].
        floor = (1.0 - sigma**2 * score_second) / sigma**2
        rows.append({"sigma": sigma, "target_second_moment": 1.0 / sigma**2,
                     "score_second_moment": score_second, "bayes_floor": floor})
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    a = part_a_checks()
    e = part_e_checks()
    f = part_f()
    c = part_c_checks()
    a.to_csv(RESULTS / "partA_checks.csv", index=False)
    e.to_csv(RESULTS / "partE_checks.csv", index=False)
    f.to_csv(RESULTS / "partF.csv", index=False)
    c.to_csv(RESULTS / "partC_checks.csv", index=False)
    plot_target(FIGURES / "A1_target.pdf")
    with pd.option_context("display.max_colwidth", 90, "display.width", 200, "display.float_format", "{:.10g}".format):
        print(a.to_string(index=False))
        print(e.to_string(index=False))
        print(f.to_string(index=False))
        print(c.to_string(index=False))
    # D.1 terminal mismatch
    a1 = float(a_vp(1.0))
    print(f"D.1: a(1)={a1:.10g}, b(1)^2={float(b2_vp(1.0)):.10g}, mean={-0.4 * a1:.10g}, var={1 + 3.84 * a1**2:.10g}")


if __name__ == "__main__":
    main()
