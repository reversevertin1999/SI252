"""Data generator and exact laws for p_data = 0.4 N(2, 1) + 0.6 N(-2, 1).

Every Gaussian corruption Y = aD + bZ of the benchmark is again a two-component
mixture with means a*mu_k and common variance a^2 + b^2.  ``GaussMix`` stores
such a law and provides the exact density (log-sum-exp), CDF, quantiles,
sampling, and the partial integrals used for the exact Wasserstein distance.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp, ndtr

W_PLUS, W_MINUS = 0.4, 0.6
MU_PLUS, MU_MINUS = 2.0, -2.0
LOG_ODDS_PRIOR = float(np.log(W_PLUS / W_MINUS))
LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)

DATA_SEED = 2026
N_TRAIN, N_VAL, N_REF = 50_000, 10_000, 200_000


def _phi(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


class GaussMix:
    """w_+ N(mu_+, sd^2) + w_- N(mu_-, sd^2) with w_+ = 0.4, w_- = 0.6."""

    def __init__(self, mu_plus: float, mu_minus: float, sd: float, name: str = ""):
        self.w = np.array([W_PLUS, W_MINUS])
        self.mu = np.array([mu_plus, mu_minus], dtype=float)
        self.sd = float(sd)
        self.name = name

    # moments -----------------------------------------------------------
    @property
    def mean(self) -> float:
        return float(self.w @ self.mu)

    @property
    def var(self) -> float:
        return float(self.sd**2 + self.w @ self.mu**2 - self.mean**2)

    # density, responsibility, score --------------------------------------
    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        z = (x[..., None] - self.mu) / self.sd
        return logsumexp(np.log(self.w) - 0.5 * z * z, axis=-1) - LOG_SQRT_2PI - np.log(self.sd)

    def pdf(self, x):
        return np.exp(self.logpdf(x))

    def logit_plus(self, x):
        """log P(C=+|x) - log P(C=-|x); linear in x because the variances agree."""
        x = np.asarray(x, dtype=float)
        mid = 0.5 * (self.mu[0] + self.mu[1])
        return LOG_ODDS_PRIOR + (self.mu[0] - self.mu[1]) * (x - mid) / self.sd**2

    def resp_plus(self, x):
        return expit(self.logit_plus(x))

    def score(self, x):
        r = self.resp_plus(x)
        m = r * self.mu[0] + (1.0 - r) * self.mu[1]
        return (m - np.asarray(x, dtype=float)) / self.sd**2

    # distribution function and partial integrals ---------------------------
    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        return sum(w * ndtr((x - m) / self.sd) for w, m in zip(self.w, self.mu))

    def sf(self, x):
        x = np.asarray(x, dtype=float)
        return sum(w * ndtr(-(x - m) / self.sd) for w, m in zip(self.w, self.mu))

    def int_cdf(self, x):
        """G(x) = int_{-inf}^x F(u) du, using int Phi = z Phi(z) + phi(z)."""
        x = np.asarray(x, dtype=float)
        out = 0.0
        for w, m in zip(self.w, self.mu):
            z = (x - m) / self.sd
            out = out + w * self.sd * (z * ndtr(z) + _phi(z))
        return out

    def int_sf(self, x):
        """H(x) = int_x^inf (1 - F(u)) du."""
        x = np.asarray(x, dtype=float)
        out = 0.0
        for w, m in zip(self.w, self.mu):
            z = (x - m) / self.sd
            out = out + w * self.sd * (_phi(z) - z * ndtr(-z))
        return out

    def ppf(self, u, tol: float = 1e-13):
        """Quantile function by vectorized bisection (F is strictly increasing)."""
        u = np.asarray(u, dtype=float)
        lo = np.full(u.shape, self.mu.min() - 40.0 * self.sd)
        hi = np.full(u.shape, self.mu.max() + 40.0 * self.sd)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < u
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
            if np.max(hi - lo) < tol:
                break
        return 0.5 * (lo + hi)

    # exact sampling ---------------------------------------------------------
    def sample(self, n: int, rng: np.random.Generator, return_labels: bool = False):
        """Draw C with one uniform, then mu_C + sd * Z (exact algorithm of A.1)."""
        plus = rng.random(n) < W_PLUS
        x = np.where(plus, self.mu[0], self.mu[1]) + self.sd * rng.standard_normal(n)
        return (x, plus) if return_labels else x


def corrupted_law(a: float, b: float, name: str = "") -> GaussMix:
    """Law of Y = aD + bZ: components N(a mu_k, a^2 + b^2)."""
    return GaussMix(a * MU_PLUS, a * MU_MINUS, np.sqrt(a * a + b * b), name=name)


P_DATA = corrupted_law(1.0, 0.0, "p_data")


def make_datasets(seed: int = DATA_SEED):
    """Fixed train / validation / reference sets; component labels are discarded."""
    train_ss, val_ss, ref_ss = np.random.SeedSequence(seed).spawn(3)
    train = P_DATA.sample(N_TRAIN, np.random.default_rng(train_ss))
    val = P_DATA.sample(N_VAL, np.random.default_rng(val_ss))
    ref = P_DATA.sample(N_REF, np.random.default_rng(ref_ss))
    return train, val, ref
