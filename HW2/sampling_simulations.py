"""
SI252 Homework 2 - Monte Carlo sampling simulations.

All sampling algorithms are implemented from scratch using only
i.i.d. Unif(0, 1) random numbers (rng.random()).

Figures are saved as PDF files under figures/.
Numerical summaries are printed to stdout.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(2026)
N = 100_000
FIG = "figures"

import os

os.makedirs(FIG, exist_ok=True)


def report(name, samples, mean0, var0):
    print(
        f"{name:28s}  mean {np.mean(samples):9.4f} (true {mean0:9.4f})   "
        f"var {np.var(samples):9.4f} (true {var0:9.4f})"
    )


def hist_continuous(samples, xs, pdf, fname, title, xlabel, envelope=None, xlim=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(samples, bins=120, density=True, color="steelblue", alpha=0.65,
            label="histogram of samples")
    ax.plot(xs, pdf(xs), "r-", lw=1.8, label="theoretical PDF $f(x)$")
    if envelope is not None:
        ax.plot(xs, envelope(xs), "g--", lw=1.8, label="envelope $M g(x)$")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/{fname}")
    plt.close(fig)


def hist_discrete(samples, support, pmf, fname, title, xlabel):
    values, counts = np.unique(samples, return_counts=True)
    freq = counts / counts.sum()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(values, freq, width=0.8, color="steelblue", alpha=0.65,
           label="histogram of samples")
    ax.stem(support, pmf(support), linefmt="r-", markerfmt="ro", basefmt=" ",
            label="theoretical PMF $p(k)$")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("probability")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/{fname}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Problem 1: inverse transform sampling, continuous distributions
# ---------------------------------------------------------------------------

U = rng.random(N)

# (a) Logistic: F(x) = e^x / (1 + e^x)  =>  F^{-1}(u) = log(u / (1 - u))
logistic = np.log(U / (1 - U))
xs = np.linspace(-8, 8, 800)
hist_continuous(
    logistic, xs,
    lambda x: np.exp(-x) / (1 + np.exp(-x)) ** 2,
    "p1_logistic.pdf", "Logistic distribution (inverse CDF, $N=10^5$)", "$x$",
    xlim=(-8, 8),
)
report("Logistic", logistic, 0.0, math.pi**2 / 3)

# (b) Rayleigh: F(x) = 1 - e^{-x^2/2}  =>  F^{-1}(u) = sqrt(-2 ln(1 - u))
rayleigh = np.sqrt(-2 * np.log(1 - U))
xs = np.linspace(0, 6, 800)
hist_continuous(
    rayleigh, xs, lambda x: x * np.exp(-x**2 / 2),
    "p1_rayleigh.pdf", "Rayleigh distribution (inverse CDF, $N=10^5$)", "$x$",
    xlim=(0, 6),
)
report("Rayleigh", rayleigh, math.sqrt(math.pi / 2), (4 - math.pi) / 2)

# (c) Exponential(1): F(x) = 1 - e^{-x}  =>  F^{-1}(u) = -ln(1 - u)
expo = -np.log(1 - U)
xs = np.linspace(0, 8, 800)
hist_continuous(
    expo, xs, lambda x: np.exp(-x),
    "p1_exponential.pdf", "Exponential distribution (inverse CDF, $N=10^5$)", "$x$",
    xlim=(0, 8),
)
report("Exponential(1)", expo, 1.0, 1.0)

# ---------------------------------------------------------------------------
# Problem 2: inverse transform sampling, discrete distributions
# ---------------------------------------------------------------------------


def discrete_inverse_cdf(pmf_vals):
    """General discrete inverse-CDF sampler: return k with F(k-1) < U <= F(k)."""
    cdf = np.cumsum(pmf_vals)
    return np.searchsorted(cdf, rng.random(N))


# (a) Bernoulli(0.5): X = 0 if U <= 1/2, else X = 1
bern = (rng.random(N) > 0.5).astype(int)
supp = np.array([0, 1])
hist_discrete(
    bern, supp, lambda k: np.where((k == 0) | (k == 1), 0.5, 0.0),
    "p2_bernoulli.pdf", "Bernoulli(0.5) (inverse CDF, $N=10^5$)", "$k$",
)
report("Bernoulli(0.5)", bern, 0.5, 0.25)

# (b) Binomial(20, 0.5)
n, p = 20, 0.5
pmf_bin = np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])
bino = discrete_inverse_cdf(pmf_bin)
supp = np.arange(n + 1)
hist_discrete(
    bino, supp, lambda k: np.array([math.comb(n, int(i)) * 0.5**n for i in k]),
    "p2_binomial.pdf", "Binomial(20, 0.5) (inverse CDF, $N=10^5$)", "$k$",
)
report("Binomial(20,0.5)", bino, n * p, n * p * (1 - p))

# (c) Geometric(0.5), number of trials up to and including the first success
# F(k) = 1 - (1-p)^k  =>  K = ceil( ln(1-U) / ln(1-p) )
geom = np.ceil(np.log(1 - rng.random(N)) / math.log(0.5)).astype(int)
geom = np.maximum(geom, 1)  # guard the measure-zero case U = 0
supp = np.arange(1, 13)
hist_discrete(
    geom, supp, lambda k: 0.5**k,
    "p2_geometric.pdf", "Geometric(0.5) (inverse CDF, $N=10^5$)", "$k$",
)
report("Geometric(0.5)", geom, 2.0, 2.0)

# (d) Negative binomial NBin(10, 0.5): failures before the 10th success
r, p = 10, 0.5
pmf_nb = [p**r]
for k in range(1, 200):
    pmf_nb.append(pmf_nb[-1] * (r + k - 1) / k * (1 - p))
pmf_nb = np.array(pmf_nb)
nbinom = discrete_inverse_cdf(pmf_nb)
supp = np.arange(0, 45)


def nb_pmf(k):
    k = np.asarray(k)
    out = np.zeros_like(k, dtype=float)
    ok = k < len(pmf_nb)
    out[ok] = pmf_nb[k[ok]]
    return out


hist_discrete(
    nbinom, supp, nb_pmf,
    "p2_negbin.pdf", "Negative binomial NBin(10, 0.5) (inverse CDF, $N=10^5$)", "$k$",
)
report("NBin(10,0.5)", nbinom, r * (1 - p) / p, r * (1 - p) / p**2)

# ---------------------------------------------------------------------------
# Problem 3: acceptance-rejection method and Box-Muller
# ---------------------------------------------------------------------------

# (a) Beta(2, 4): f(x) = 20 x (1-x)^3, proposal g = Unif(0, 1), M = 160/81
M_beta = 135 / 64


def beta_pdf(x):
    return 20 * x * (1 - x) ** 3


beta_samples = []
n_prop = 0
while len(beta_samples) < N:
    y = rng.random()
    n_prop += 1
    if rng.random() <= beta_pdf(y) / M_beta:
        beta_samples.append(y)
beta_samples = np.array(beta_samples)
print(f"Beta(2,4) AR acceptance: {N / n_prop:.4f} (true {1 / M_beta:.4f})")
xs = np.linspace(0, 1, 800)
hist_continuous(
    beta_samples, xs, beta_pdf,
    "p3_beta.pdf", "Beta(2, 4) (acceptance-rejection, $N=10^5$)", "$x$",
    envelope=lambda x: np.full_like(x, M_beta), xlim=(0, 1),
)
report("Beta(2,4)", beta_samples, 1 / 3, 2 / 63)

# (b-i) Box-Muller for N(0, 1)
U1 = rng.random(N)
U2 = rng.random(N)
R = np.sqrt(-2 * np.log(U1))
Theta = 2 * math.pi * U2
bm = np.concatenate([R * np.cos(Theta), R * np.sin(Theta)])
xs = np.linspace(-4.5, 4.5, 900)
phi = lambda x: np.exp(-x**2 / 2) / math.sqrt(2 * math.pi)
hist_continuous(
    bm, xs, phi,
    "p3_normal_bm.pdf", "Standard normal (Box-Muller, $N=2\\times10^5$)", "$x$",
    xlim=(-4.5, 4.5),
)
report("N(0,1) Box-Muller", bm, 0.0, 1.0)

# (b-ii) Acceptance-rejection for N(0, 1) with Laplace proposal
# g(x) = e^{-|x|} / 2,  M = sqrt(2e/pi),  accept iff U <= exp(-(|Y|-1)^2/2)
M_norm = math.sqrt(2 * math.e / math.pi)

normal_ar = []
n_prop = 0
while len(normal_ar) < N:
    w = rng.random() - 0.5
    y = -math.copysign(math.log(1 - 2 * abs(w)), w)  # Laplace via inverse CDF
    n_prop += 1
    if rng.random() <= math.exp(-0.5 * (abs(y) - 1) ** 2):
        normal_ar.append(y)
normal_ar = np.array(normal_ar)
print(f"N(0,1) AR acceptance:   {N / n_prop:.4f} (true {1 / M_norm:.4f})")
hist_continuous(
    normal_ar, xs, phi,
    "p3_normal_ar.pdf", "Standard normal (acceptance-rejection, $N=10^5$)", "$x$",
    envelope=lambda x: M_norm * np.exp(-np.abs(x)) / 2, xlim=(-4.5, 4.5),
)
report("N(0,1) AR", normal_ar, 0.0, 1.0)

print("figures written to", FIG)
