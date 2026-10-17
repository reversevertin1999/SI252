"""Generate HW2_solution.ipynb (theory in Markdown, sampling code in cells)."""

import json

cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source})


def code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    })


# ---------------------------------------------------------------- title ----
md(r"""# SI252 Reinforcement Learning — Homework 2

**Name:** jiang ye  **Student ID:** 2026133019
**Due:** October 18, 2026, 22:59

This notebook contains the full solution: theory, algorithms, simulation results, and analysis.
All sampling algorithms are implemented from scratch using **only** i.i.d. $\mathrm{Unif}(0,1)$ random numbers (`rng.random()`).
""")

md(r"""## General setup

The inverse transform method is based on the following fact: if $F$ is a continuous, strictly increasing CDF and $U\sim\mathrm{Unif}(0,1)$, then $X=F^{-1}(U)$ has CDF $F$, because

$$\mathbb{P}(X\le x)=\mathbb{P}(F^{-1}(U)\le x)=\mathbb{P}(U\le F(x))=F(x).$$

So for each distribution we only need to solve $u=F(x)$ for $x$. We generate $N=10^5$ output samples for each sampling algorithm, except Box–Muller, for which $N$ pairs of independent uniform random variables yield $2N=2\times10^5$ normal samples. The histograms are compared with the theoretical PDFs or PMFs. Inverse transform sampling has no rejection step, so there is no proposal envelope: the red curve in the figures is the theoretical density itself.""")

code(r"""import math
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)   # fixed seed for reproducibility
N = 100_000


def report(name, samples, mean0, var0):
    print(f"{name:22s} sample mean {np.mean(samples):9.4f} (true {mean0:.4f}), "
          f"sample var {np.var(samples):9.4f} (true {var0:.4f})")


def compare_continuous(samples, xs, pdf, title, envelope=None, xlim=None):
    plt.figure(figsize=(7, 4))
    plt.hist(samples, bins=120, density=True, color="steelblue", alpha=0.65,
             label="histogram of samples")
    plt.plot(xs, pdf(xs), "r-", lw=1.8, label="theoretical PDF $f(x)$")
    if envelope is not None:
        plt.plot(xs, envelope(xs), "g--", lw=1.8, label="envelope $Mg(x)$")
    if xlim is not None:
        plt.xlim(*xlim)
    plt.xlabel("$x$"); plt.ylabel("density"); plt.title(title); plt.legend()
    plt.show()


def compare_discrete(samples, support, pmf, title):
    values, counts = np.unique(samples, return_counts=True)
    plt.figure(figsize=(7, 4))
    plt.bar(values, counts / counts.sum(), width=0.8, color="steelblue", alpha=0.65,
            label="histogram of samples")
    plt.stem(support, pmf(support), linefmt="r-", markerfmt="ro", basefmt=" ",
             label="theoretical PMF $p(k)$")
    plt.xlabel("$k$"); plt.ylabel("probability"); plt.title(title); plt.legend()
    plt.show()
""")

# ------------------------------------------------------------- Problem 1 ----
md(r"""## Problem 1: Inverse transform sampling (continuous distributions)

### (a) Logistic distribution

The CDF is $F(x)=\dfrac{e^x}{1+e^x}$, $x\in\mathbb{R}$. Setting $u=F(x)$ and solving for $x$:

$$u(1+e^x)=e^x \;\Longrightarrow\; u=e^x(1-u) \;\Longrightarrow\; e^x=\frac{u}{1-u}
\;\Longrightarrow\; F^{-1}(u)=\log\frac{u}{1-u},\quad 0<u<1.$$

**Algorithm:** draw $U\sim\mathrm{Unif}(0,1)$ and return $X=\log\dfrac{U}{1-U}$.

Differentiating $F$ gives the density $f(x)=F'(x)=\dfrac{e^{-x}}{(1+e^{-x})^2}$, symmetric about $0$, so $\mathbb{E}[X]=0$; the variance of the standard logistic distribution is $\mathrm{Var}(X)=\pi^2/3\approx 3.2899$.""")

code(r"""# Logistic: X = log(U / (1 - U))
U = rng.random(N)
logistic = np.log(U / (1 - U))

xs = np.linspace(-8, 8, 800)
compare_continuous(logistic, xs, lambda x: np.exp(-x) / (1 + np.exp(-x)) ** 2,
                   "Logistic distribution (inverse CDF)", xlim=(-8, 8))
report("Logistic", logistic, 0.0, math.pi**2 / 3)
""")

md(r"""### (b) Rayleigh distribution

The CDF is $F(x)=1-e^{-x^2/2}$, $x>0$. Setting $u=F(x)$:

$$e^{-x^2/2}=1-u \;\Longrightarrow\; x^2=-2\log(1-u)
\;\Longrightarrow\; F^{-1}(u)=\sqrt{-2\log(1-u)}.$$

Since $1-U$ is also $\mathrm{Unif}(0,1)$ when $U$ is, an equivalent sampler is $X=\sqrt{-2\log U}$.
The density is $f(x)=xe^{-x^2/2}$, $x>0$, with moments

$$\mathbb{E}[X]=\sqrt{\frac{\pi}{2}}\approx1.2533,\qquad
\mathrm{Var}(X)=\frac{4-\pi}{2}\approx0.4292.$$""")

code(r"""# Rayleigh: X = sqrt(-2 log(1 - U))
rayleigh = np.sqrt(-2 * np.log(1 - rng.random(N)))

xs = np.linspace(0, 6, 800)
compare_continuous(rayleigh, xs, lambda x: x * np.exp(-x**2 / 2),
                   "Rayleigh distribution (inverse CDF)", xlim=(0, 6))
report("Rayleigh", rayleigh, math.sqrt(math.pi / 2), (4 - math.pi) / 2)
""")

md(r"""### (c) Exponential distribution

The CDF is $F(x)=1-e^{-x}$, $x>0$ (rate $\lambda=1$). Setting $u=F(x)$:

$$e^{-x}=1-u \;\Longrightarrow\; F^{-1}(u)=-\log(1-u),$$

and again $1-U$ may be replaced by $U$, giving the familiar sampler $X=-\log U$.
The density is $f(x)=e^{-x}$, $x>0$, with $\mathbb{E}[X]=\mathrm{Var}(X)=1$.""")

code(r"""# Exponential(1): X = -log(1 - U)
expo = -np.log(1 - rng.random(N))

xs = np.linspace(0, 8, 800)
compare_continuous(expo, xs, lambda x: np.exp(-x),
                   "Exponential distribution (inverse CDF)", xlim=(0, 8))
report("Exponential(1)", expo, 1.0, 1.0)
""")

md(r"""**Analysis.** In all three cases the histograms lie almost exactly on top of the theoretical densities, and the empirical means/variances agree with the theoretical values to within about $0.01$. This confirms that the three inverse CDF formulas are correct.""")

# ------------------------------------------------------------- Problem 2 ----
md(r"""## Problem 2: Inverse transform sampling (discrete distributions)

### General algorithm

Let $X$ take values $x_1<x_2<\cdots$ (a finite or countably infinite list) with probabilities $p_k=\mathbb{P}(X=x_k)$, and let $F_k=\sum_{i=1}^{k}p_i$ be the cumulative sums. For a continuous distribution the rule $X=F^{-1}(U)$ picks the unique $x$ with $F(x)=U$. For a discrete distribution the same idea picks **the first value whose cumulative probability reaches $U$**:

$$K=\min\{k\ge1:\ F_k\ge U\},\qquad X=x_K.$$

**Correctness:** since $U$ is uniform on $(0,1)$ and the interval $(F_{k-1},F_k]$ has length $p_k$,

$$\mathbb{P}(X=x_k)=\mathbb{P}(F_{k-1}<U\le F_k)=F_k-F_{k-1}=p_k.$$

Pseudocode:

```
draw U ~ Unif(0, 1)
F <- 0,  k <- 0
while U > F:
    k <- k + 1
    F <- F + p_k
return x_k
```

For a finite distribution the table $F_1,\dots,F_m$ is precomputed once and $U$ is located by binary search; for an infinite distribution the cumulative sum is extended on the fly.""")

code(r"""def discrete_inverse_cdf(pmf_vals, n):
    # general discrete inverse-CDF sampler: return k with F(k-1) < U <= F(k)
    cdf = np.cumsum(pmf_vals)
    return np.searchsorted(cdf, rng.random(n))
""")

md(r"""### (a) Bernoulli distribution $\mathrm{Bern}(0.5)$

The PMF is $p_0=p_1=1/2$ on $\{0,1\}$, so $F_0=1/2$, $F_1=1$, and the general rule becomes

$$X=\begin{cases}0,&U\le 1/2,\\1,&U>1/2.\end{cases}$$

The theoretical mean and variance are $\mathbb{E}[X]=1/2$ and $\mathrm{Var}(X)=1/4$.""")

code(r"""bern = (rng.random(N) > 0.5).astype(int)
compare_discrete(bern, np.array([0, 1]),
                 lambda k: np.where((k == 0) | (k == 1), 0.5, 0.0),
                 "Bernoulli(0.5) (inverse CDF)")
report("Bernoulli(0.5)", bern, 0.5, 0.25)
""")

md(r"""### (b) Binomial distribution $\mathrm{Bin}(20,0.5)$

The PMF is

$$p_k=\binom{20}{k}\left(\frac12\right)^{20},\qquad k=0,1,\ldots,20.$$

There is no simpler closed-form inverse, so the cumulative table is computed and the general algorithm is applied with binary search. The theoretical mean and variance are $np=10$ and $np(1-p)=5$.""")

code(r"""n, p = 20, 0.5
pmf_bin = np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])
bino = discrete_inverse_cdf(pmf_bin, N)

compare_discrete(bino, np.arange(n + 1),
                 lambda k: np.array([math.comb(n, int(i)) * 0.5**n for i in k]),
                 "Binomial(20, 0.5) (inverse CDF)")
report("Binomial(20,0.5)", bino, n * p, n * p * (1 - p))
""")

md(r"""### (c) Geometric distribution $\mathrm{Geom}(0.5)$

Convention: $X$ is the number of trials up to and including the first success, so

$$p_k=(1-p)^{k-1}p=\left(\frac12\right)^k,\qquad k=1,2,3,\dots$$

The CDF has a closed form: $F(k)=1-(1-p)^k=1-2^{-k}$. Solving $1-(1-p)^K=U$ and rounding up gives

$$K=\left\lceil\frac{\log(1-U)}{\log(1-p)}\right\rceil=\left\lceil\frac{\log(1-U)}{\log(1/2)}\right\rceil,$$

so for $p=1/2$ the geometric sampler needs no search at all. The theoretical mean and variance are $1/p=2$ and $(1-p)/p^2=2$.""")

code(r"""geom = np.ceil(np.log(1 - rng.random(N)) / math.log(0.5)).astype(int)
geom = np.maximum(geom, 1)   # guard the measure-zero case U = 0

compare_discrete(geom, np.arange(1, 13), lambda k: 0.5**k,
                 "Geometric(0.5) (inverse CDF)")
report("Geometric(0.5)", geom, 2.0, 2.0)
""")

md(r"""### (d) Negative binomial distribution $\mathrm{NBin}(10,0.5)$

Convention: $X$ is the number of failures before the $r=10$-th success, so

$$p_k=\binom{k+9}{k}\left(\frac12\right)^{10}\left(\frac12\right)^{k}
=\binom{k+9}{k}2^{-(k+10)},\qquad k=0,1,2,\dots$$

The inverse CDF has no closed form here. Instead of evaluating binomial coefficients directly, the PMF is built by the recurrence

$$p_0=2^{-10},\qquad p_{k+1}=p_k\cdot\frac{k+10}{2(k+1)},$$

accumulated into cumulative sums, and the general algorithm is applied. The theoretical mean and variance are

$$\mathbb{E}[X]=\frac{r(1-p)}{p}=10,\qquad \mathrm{Var}(X)=\frac{r(1-p)}{p^2}=20.$$""")

code(r"""r, p = 10, 0.5
pmf_nb = [p**r]
for k in range(1, 200):
    pmf_nb.append(pmf_nb[-1] * (r + k - 1) / k * (1 - p))
pmf_nb = np.array(pmf_nb)

nbinom = discrete_inverse_cdf(pmf_nb, N)
compare_discrete(nbinom, np.arange(45),
                 lambda k: pmf_nb[np.minimum(np.asarray(k), len(pmf_nb) - 1)]
                 * (np.asarray(k) < len(pmf_nb)),
                 "Negative binomial NBin(10, 0.5) (inverse CDF)")
report("NBin(10,0.5)", nbinom, r * (1 - p) / p, r * (1 - p) / p**2)
""")

md(r"""**Analysis.** In all four cases the empirical frequencies match the theoretical PMFs closely, including the tails of the two unbounded distributions. The largest relative deviations appear in the far tails, where the expected counts are small.""")

# ------------------------------------------------------------- Problem 3 ----
md(r"""## Problem 3: Acceptance-Rejection Method

### (a) Sampling $\mathrm{Beta}(2,4)$

The density of $\mathrm{Beta}(2,4)$ is

$$f(x)=\frac{x^{2-1}(1-x)^{4-1}}{B(2,4)}=20\,x(1-x)^3,\qquad 0\le x\le1,$$

because $B(2,4)=\dfrac{\Gamma(2)\Gamma(4)}{\Gamma(6)}=\dfrac{1!\,3!}{5!}=\dfrac1{20}$.

Since $f$ is supported on $[0,1]$, a natural proposal is $g(x)=1$, the uniform distribution on $[0,1]$. The envelope constant must satisfy $f(x)\le M$ for all $x$, so compute the maximum of $f$:

$$f'(x)=20(1-x)^3-60x(1-x)^2=20(1-x)^2(1-4x).$$

On $[0,1]$, $f'(x)=0$ gives $x=1/4$ (the other root $x=1$ is a boundary point with $f=0$). Since $f$ is increasing on $[0,1/4]$ and decreasing on $[1/4,1]$, the maximum is

$$M=f\!\left(\frac14\right)=20\cdot\frac14\left(\frac34\right)^3=\frac{135}{64}\approx2.1094.$$

**Algorithm:** draw $Y\sim\mathrm{Unif}(0,1)$ and $U\sim\mathrm{Unif}(0,1)$ independently, accept $Y$ if $U\le f(Y)/M$, otherwise repeat. Since the proposal density is $g(x)=1$ and the acceptance probability at $x$ is $f(x)/(Mg(x))$, the law of total probability gives

$$\mathbb{P}(\text{accept})=\int_0^1 g(x)\cdot\frac{f(x)}{Mg(x)}\,\mathrm{d}x=\frac1M\int_0^1 f(x)\,\mathrm{d}x=\frac1M=\frac{64}{135}\approx0.4741,$$

using $\int_0^1 f(x)\,\mathrm{d}x=1$. Hence the expected number of proposals per accepted sample is $M\approx2.11$.""")

code(r"""# Beta(2,4): f(x) = 20 x (1-x)^3, proposal Unif(0,1), M = 135/64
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

print(f"acceptance rate {N / n_prop:.4f} (theoretical {1 / M_beta:.4f})")
xs = np.linspace(0, 1, 800)
compare_continuous(beta_samples, xs, beta_pdf,
                   "Beta(2, 4) (acceptance-rejection)",
                   envelope=lambda x: np.full_like(x, M_beta), xlim=(0, 1))
report("Beta(2,4)", beta_samples, 1 / 3, 2 / 63)
""")

md(r"""The histogram of the accepted samples matches $f(x)$ well (the theoretical mean and variance are $\mathbb{E}[X]=\frac{a}{a+b}=\frac{2}{2+4}=\frac13$ and $\mathrm{Var}(X)=\frac{ab}{(a+b)^2(a+b+1)}=\frac{2}{63}\approx0.0317$), and the envelope $Mg(x)=M$ sits above the density everywhere, as required.

### (b) Standard normal: Box–Muller vs. acceptance-rejection

**Box–Muller method.** Draw $U_1,U_2\sim\mathrm{Unif}(0,1)$ independently and set

$$R=\sqrt{-2\log U_1},\qquad \Theta=2\pi U_2,\qquad Z_1=R\cos\Theta,\qquad Z_2=R\sin\Theta.$$

Then $Z_1$ and $Z_2$ are two independent $N(0,1)$ samples (proved in part (c)).

**Acceptance-rejection method.** The standard normal density $\phi(x)=\frac1{\sqrt{2\pi}}e^{-x^2/2}$ has unbounded support, so I use the Laplace (double exponential) distribution as the proposal:

$$g(x)=\frac12e^{-|x|},\qquad x\in\mathbb{R},$$

which is itself easy to sample by inverse CDF. It is chosen because its tail $e^{-|x|}$ decays slower than $\phi$'s $e^{-x^2/2}$ (so $\phi/g$ is bounded) and its inverse CDF is closed-form. Indeed, integrating the two halves gives $F(x)=e^x/2$ for $x\le0$ and $F(x)=1-e^{-x}/2$ for $x\ge0$; solving $u=F(x)$ yields $x=\log(2u)$ and $x=-\log(2(1-u))$ respectively. With $V=u-1/2\sim\mathrm{Unif}(-1/2,1/2)$ the two branches merge into $Y=-\operatorname{sgn}(V)\log(1-2|V|)\sim g$. The likelihood ratio is

$$\frac{\phi(x)}{g(x)}=\sqrt{\frac{2}{\pi}}\,e^{|x|-x^2/2}.$$

The exponent $|x|-x^2/2=\frac12-\frac12(|x|-1)^2$ is maximized at $|x|=1$, giving the smallest valid envelope

$$M=\sqrt{\frac{2}{\pi}}\,e^{1/2}=\sqrt{\frac{2e}{\pi}}\approx1.3155.$$

The acceptance test simplifies to

$$U\le\frac{\phi(Y)}{Mg(Y)}=e^{-\frac12(|Y|-1)^2},$$

and the theoretical acceptance probability follows from the law of total probability (the proposal density $g$ cancels between the proposal probability and the acceptance probability):

$$\mathbb{P}(\text{accept})=\int_{-\infty}^{\infty}g(x)\cdot\frac{\phi(x)}{Mg(x)}\,\mathrm{d}x=\frac1M\int\phi(x)\,\mathrm{d}x=\frac1M=\sqrt{\frac{\pi}{2e}}\approx0.7602.$$""")

code(r"""# Box-Muller: two uniforms -> two independent N(0,1)
U1, U2 = rng.random(N), rng.random(N)
R = np.sqrt(-2 * np.log(U1))
Theta = 2 * math.pi * U2
bm = np.concatenate([R * np.cos(Theta), R * np.sin(Theta)])

xs = np.linspace(-4.5, 4.5, 900)
phi = lambda x: np.exp(-x**2 / 2) / math.sqrt(2 * math.pi)
compare_continuous(bm, xs, phi, "Standard normal (Box-Muller)", xlim=(-4.5, 4.5))
report("Box-Muller", bm, 0.0, 1.0)
""")

code(r"""# Acceptance-rejection for N(0,1) with Laplace proposal g(x) = e^{-|x|}/2
M_norm = math.sqrt(2 * math.e / math.pi)

normal_ar = []
n_prop = 0
while len(normal_ar) < N:
    w = rng.random() - 0.5
    y = -math.copysign(math.log(1 - 2 * abs(w)), w)   # Laplace via inverse CDF
    n_prop += 1
    if rng.random() <= math.exp(-0.5 * (abs(y) - 1) ** 2):
        normal_ar.append(y)
normal_ar = np.array(normal_ar)

print(f"acceptance rate {N / n_prop:.4f} (theoretical {1 / M_norm:.4f})")
compare_continuous(normal_ar, xs, phi, "Standard normal (acceptance-rejection)",
                   envelope=lambda x: M_norm * np.exp(-np.abs(x)) / 2,
                   xlim=(-4.5, 4.5))
report("Normal AR", normal_ar, 0.0, 1.0)
""")

md(r"""**Comparison.** Both methods produce exactly the $N(0,1)$ distribution, and both empirical acceptance/histogram checks above agree with theory. They differ in cost:

- **Box–Muller** is exact and direct: every pair of uniforms yields exactly two normals, with no wasted proposals. Its cost per sample is fixed and predictable, which also makes it easy to vectorize. The downside is that it evaluates transcendental functions ($\log$, $\sqrt{\cdot}$, $\cos$, $\sin$), which are relatively expensive, and it produces samples in pairs, which is awkward if an odd number of samples is needed.
- **Acceptance-rejection** needs only simple arithmetic and one exponential in the acceptance test, and the same framework works for essentially any target density known up to a normalizing constant. The price is randomness in the workload: the number of proposals per accepted sample is geometric with mean $M\approx1.32$, so on average about $24\%$ of the proposals are discarded, and each proposal costs two uniforms (one for $Y$, one for the test). The wasted effort grows quickly with $M$, so a poor proposal makes the method slow, while Box–Muller has no such sensitivity.

In short, Box–Muller is preferable when we specifically need normal samples in large batches, while acceptance-rejection is more flexible and is often the only choice when no clever transformation exists.

### (c) Correctness of the Box–Muller method

Let $U_1,U_2\overset{\mathrm{iid}}{\sim}\mathrm{Unif}(0,1)$ and define $R=\sqrt{-2\log U_1}$, $\Theta=2\pi U_2$, $Z_1=R\cos\Theta$, $Z_2=R\sin\Theta$. We show that $Z_1,Z_2$ are independent $N(0,1)$.

**Step 1: the distributions of $R$ and $\Theta$.** Clearly $\Theta\sim\mathrm{Unif}(0,2\pi)$, and $R$ and $\Theta$ are independent because they are functions of independent uniforms. For $r>0$,

$$\mathbb{P}(R\le r)=\mathbb{P}(-2\log U_1\le r^2)=\mathbb{P}\bigl(U_1\ge e^{-r^2/2}\bigr)=1-e^{-r^2/2},$$

so $R$ has the Rayleigh density $f_R(r)=re^{-r^2/2}$, $r>0$. Hence

$$f_{R,\Theta}(r,\theta)=re^{-r^2/2}\cdot\frac1{2\pi},\qquad r>0,\ 0<\theta<2\pi.$$

**Step 2: change of variables.** The map $(r,\theta)\mapsto(z_1,z_2)=(r\cos\theta,r\sin\theta)$ is the standard polar transform, whose Jacobian gives $\mathrm{d}z_1\,\mathrm{d}z_2=r\,\mathrm{d}r\,\mathrm{d}\theta$. Since $z_1^2+z_2^2=r^2$,

$$f_{Z_1,Z_2}(z_1,z_2)=\frac{f_{R,\Theta}(r,\theta)}{r}
=\frac1{2\pi}e^{-(z_1^2+z_2^2)/2}
=\frac1{\sqrt{2\pi}}e^{-z_1^2/2}\cdot\frac1{\sqrt{2\pi}}e^{-z_2^2/2}
=\phi(z_1)\phi(z_2).$$

The joint density factorizes into two standard normal densities, so $Z_1$ and $Z_2$ are independent $N(0,1)$ random variables. $\blacksquare$""")

# ------------------------------------------------------------- Problem 4 ----
md(r"""## Problem 4: From Acceptance–Rejection Sampling to Lossless Speculative Decoding

**Setup.** The vocabulary is $V=\{A,B,C,D\}$ with

| Token $x$ | $A$ | $B$ | $C$ | $D$ |
|---|---|---|---|---|
| Target $p(x)$ | $\frac25$ | $\frac3{10}$ | $\frac15$ | $\frac1{10}$ |
| Draft $q(x)$ | $\frac15$ | $\frac25$ | $\frac1{10}$ | $\frac3{10}$ |

### (a) Geometric foundation: uniformity under restriction

**1.** Let $C\subseteq S$ be measurable. Since $Z\sim\mathrm{Unif}(R)$, the probability of landing in any measurable subset is its area divided by $|R|$. Because $C\subseteq S$, the event $\{Z\in C\}$ already implies $\{Z\in S\}$, so

$$\mathbb{P}(Z\in C\mid Z\in S)=\frac{\mathbb{P}(Z\in C,\,Z\in S)}{\mathbb{P}(Z\in S)}
=\frac{\mathbb{P}(Z\in C)}{\mathbb{P}(Z\in S)}=\frac{|C|/|R|}{|S|/|R|}=\frac{|C|}{|S|}.$$

This holds for every measurable $C\subseteq S$, and $C\mapsto|C|/|S|$ is exactly the uniform probability measure on $S$. Therefore $Z\mid(Z\in S)\sim\mathrm{Unif}(S)$. $\blacksquare$

**2.** Geometrically, a uniform point cloud has the same density everywhere inside $R$. Deleting the points outside $S$ changes neither the positions nor the relative density of the points that remain, so the surviving points are still "evenly spread", just over the smaller region $S$. This principle lets us sample from a nonuniform distribution by reduction to uniform sampling: to sample from a density $f$, draw a point uniformly under the graph of an easy function $Mg$ that dominates $f$, and keep it only if it also lies under $f$. By uniformity under restriction, the kept points are uniform under the graph of $f$, so their $x$-coordinates have density exactly $f$. This is precisely the acceptance-rejection method of part (b).""")

md(r"""### (b) Classical acceptance-rejection sampling

**1.** The ratios $p(x)/q(x)$ are

| $x$ | $A$ | $B$ | $C$ | $D$ |
|---|---|---|---|---|
| $p(x)/q(x)$ | $\frac{2/5}{1/5}=2$ | $\frac{3/10}{2/5}=\frac34$ | $\frac{1/5}{1/10}=2$ | $\frac{1/10}{3/10}=\frac13$ |

so the smallest valid envelope constant is $M^*=\max\limits_{x\in V}\frac{p(x)}{q(x)}=2$.

**2.** With $a_{\mathrm{classical}}(x)=p(x)/(M^*q(x))$:

$$a_{\mathrm{classical}}(A)=\frac{2/5}{2\cdot1/5}=1,\qquad
a_{\mathrm{classical}}(B)=\frac{3/10}{2\cdot2/5}=\frac38,$$
$$a_{\mathrm{classical}}(C)=\frac{1/5}{2\cdot1/10}=1,\qquad
a_{\mathrm{classical}}(D)=\frac{1/10}{2\cdot3/10}=\frac16.$$

**3.** A proposal $Y=x$ is drawn with probability $q(x)$ and accepted with probability $p(x)/(M^*q(x))$. By the law of total probability,

$$\mathbb{P}(\text{accept})=\sum_{x\in V}q(x)\cdot\frac{p(x)}{M^*q(x)}
=\frac1{M^*}\sum_{x\in V}p(x)=\frac1{M^*},$$

because $p$ sums to $1$. Numerically, $\mathbb{P}(\text{accept})=\frac12$.

**4.** Each iteration is an independent trial with success probability $1/M^*$, so the number $T$ of proposals until the first acceptance has the first-success (geometric) distribution

$$\mathbb{P}(T=k)=\left(1-\frac1{M^*}\right)^{k-1}\frac1{M^*},\qquad k=1,2,\dots,$$

whose mean is the reciprocal of the success probability: $\mathbb{E}[T]=M^*=2$. So on average $2$ proposals are needed per accepted token.""")

md(r"""### (c) Speculative decoding: accepted probability mass

**1.** With $a(x)=\min\{1,\,p(x)/q(x)\}$:

$$a(A)=\min\left\{1,\tfrac{2/5}{1/5}\right\}=1,\qquad
a(B)=\min\left\{1,\tfrac{3/10}{2/5}\right\}=\frac34,$$
$$a(C)=\min\left\{1,\tfrac{1/5}{1/10}\right\}=1,\qquad
a(D)=\min\left\{1,\tfrac{1/10}{3/10}\right\}=\frac13.$$

Whenever $p(x)\ge q(x)$ the ratio satisfies $p(x)/q(x)\ge1$, and the minimum with $1$ is exactly $1$: the draft underestimates the token's probability, so there is no excess to trim and the proposal is always accepted.

**2.** By the definition of the algorithm,

$$\mathbb{P}(Y=x,\text{accept})=\mathbb{P}(Y=x)\,\mathbb{P}(\text{accept}\mid Y=x)
=q(x)\min\left\{1,\frac{p(x)}{q(x)}\right\}=\min\{p(x),q(x)\}.$$

| $x$ | $A$ | $B$ | $C$ | $D$ |
|---|---|---|---|---|
| $\min\{p(x),q(x)\}$ | $\frac15$ | $\frac3{10}$ | $\frac1{10}$ | $\frac1{10}$ |

The total acceptance probability is

$$\alpha=\mathbb{P}(\text{accept})=\sum_{x\in V}\min\{p(x),q(x)\}
=\frac15+\frac3{10}+\frac1{10}+\frac1{10}=\frac7{10}.$$

**3.** By the definition of conditional probability,

$$\mathbb{P}(Y=A\mid\text{accept})=\frac{\mathbb{P}(Y=A,\text{accept})}{\mathbb{P}(\text{accept})}
=\frac{1/5}{7/10}=\frac27\approx0.2857\ \ne\ p(A)=\frac25=0.4.$$

In general the accepted tokens follow the normalized overlap $\min\{p(x),q(x)\}/\alpha$, not $p$: the accepted mass of a token is capped at $q(x)$, so a token with $p(x)>q(x)$ loses the excess mass $p(x)-q(x)$ before normalization. In this particular example A and C end up underrepresented after normalization ($\mathbb{P}(Y=A\mid\text{accept})=2/7<2/5$), while B and D, with $q(x)\ge p(x)$, keep all of $p(x)$ and become overrepresented (e.g. $\mathbb{P}(Y=B\mid\text{accept})=3/7>3/10$). The accepted stream alone is therefore biased (for the given $p,q$).

**4.** Represent each token by a unit-width vertical strip, so the strips under the graph of $q$ form a region $R_q$ of total area $\sum_x q(x)=1$, and similarly $R_p$ for $p$. One round of the algorithm is exactly one uniform random point in $R_q$: sampling $Y\sim q$ picks the strip with probability $q(x)$, which is the strip's area, and an independent uniform height $U\cdot q(Y)$ picks the position inside the strip uniformly. The acceptance test keeps the point exactly when its height is at most $p(x)$, i.e. when the point lies in the overlap $R_p\cap R_q$. On strip $x$ this overlap is a rectangle of width $1$ and height $\min\{p(x),q(x)\}$, so the point is accepted on strip $x$ with probability $\min\{p(x),q(x)\}$ — the formula of part (c).2. By part (a), the kept points are uniform on the overlap, so the strip of a kept point is chosen in proportion to its area, $\min\{p(x),q(x)\}/\alpha$ — the biased distribution of part (c).3. Finally, the part of $R_p$ that sticks out above the graph of $q$ has area $\sum_x(p(x)-q(x))_+$ and can never be reached by a proposal; this missing mass is exactly what the residual correction in part (d) puts back.""")

md(r"""### (d) Residual correction: recovering the exact target distribution

**1.** The unnormalized residual masses $d(x)=(p(x)-q(x))_+$ are

| $x$ | $A$ | $B$ | $C$ | $D$ |
|---|---|---|---|---|
| $p(x)-q(x)$ | $\frac15$ | $-\frac1{10}$ | $\frac1{10}$ | $-\frac15$ |
| $d(x)=(p(x)-q(x))_+$ | $\frac15$ | $0$ | $\frac1{10}$ | $0$ |

The total is $\sum_x d(x)=\frac15+\frac1{10}=\frac3{10}$, so the normalized residual distribution is

$$r(A)=\frac{1/5}{3/10}=\frac23,\qquad r(C)=\frac{1/10}{3/10}=\frac13,\qquad r(B)=r(D)=0.$$

**2.** For any two real numbers $a,b$,

$$\min\{a,b\}+(a-b)_+=a,$$

because if $a\ge b$ then $\min=b$ and $(a-b)_+=a-b$, and if $a<b$ then $\min=a$ and $(a-b)_+=0$. Applying this pointwise and summing,

$$\sum_{x\in V}\min\{p(x),q(x)\}+\sum_{x\in V}(p(x)-q(x))_+=\sum_{x\in V}p(x)=1.$$

Since the first sum is $\alpha=\mathbb{P}(\text{accept})$ from part (c),

$$\mathbb{P}(\text{reject})=1-\alpha=\sum_{x\in V}(p(x)-q(x))_+=\frac3{10}.\ \blacksquare$$

**3.** Let $X$ be the final output. Condition on whether the proposal is accepted:

$$\mathbb{P}(X=x)=\mathbb{P}(Y=x,\text{accept})+\mathbb{P}(\text{reject})\,r(x).$$

The first term equals $\min\{p(x),q(x)\}$ by part (c). If $\beta=\sum_y(p(y)-q(y))_+>0$, then $\mathbb{P}(\text{reject})=\beta$ and $r(x)=(p(x)-q(x))_+/\beta$, so

$$\mathbb{P}(X=x)=\min\{p(x),q(x)\}+\beta\cdot\frac{(p(x)-q(x))_+}{\beta}
=\min\{p(x),q(x)\}+(p(x)-q(x))_+=p(x),$$

using the identity above. If $\beta=0$, rejection never occurs and $\min\{p,q\}=p$ everywhere, so the conclusion still holds. Note also that a token with $q(x)=0$ can never be proposed ($Y\ne x$) and its accepted mass $\min\{p(x),q(x)\}=0$ is zero, so it is produced entirely through the residual channel with mass $(p(x)-q(x))^+=p(x)$; the proof needs no separate treatment of such tokens. Hence $X$ has exactly the target distribution, for any $p$ and $q$ on a finite vocabulary. $\blacksquare$

**4.** The residual contribution of token $x$ is $\mathbb{P}(\text{reject})\,r(x)=\frac3{10}r(x)$:

| Token | Accepted mass | Residual contribution | Final output probability |
|---|---|---|---|
| $A$ | $\frac15$ | $\frac3{10}\cdot\frac23=\frac15$ | $\frac15+\frac15=\frac25$ |
| $B$ | $\frac3{10}$ | $0$ | $\frac3{10}$ |
| $C$ | $\frac1{10}$ | $\frac3{10}\cdot\frac13=\frac1{10}$ | $\frac1{10}+\frac1{10}=\frac15$ |
| $D$ | $\frac1{10}$ | $0$ | $\frac1{10}$ |

The final column coincides with $p(x)$ for every token. The algorithm is **lossless** because correctness does not come from the draft being accurate: the accepted proposals contribute exactly the overlap mass $\min\{p,q\}$, and the residual resampling after rejection deterministically adds back the missing mass $(p-q)_+$, regardless of how inaccurate $q$ is. A bad draft only lowers the acceptance rate (more rejections, more residual draws), never the exactness of the output distribution.""")

md(r"""### (e) Total variation distance and maximal coupling

**1.** Using the identity $\min\{a,b\}=\frac{a+b-|a-b|}{2}$,

$$\mathbb{P}(\text{accept})=\sum_{x\in V}\min\{p(x),q(x)\}
=\sum_x\frac{p(x)+q(x)-|p(x)-q(x)|}{2}
=\frac{1+1-2D_{\mathrm{TV}}(p,q)}{2}=1-D_{\mathrm{TV}}(p,q).\ \blacksquare$$

For the given distributions,

$$D_{\mathrm{TV}}(p,q)=\frac12\left(\left|\tfrac25-\tfrac15\right|+\left|\tfrac3{10}-\tfrac25\right|
+\left|\tfrac15-\tfrac1{10}\right|+\left|\tfrac1{10}-\tfrac3{10}\right|\right)
=\frac12\left(\frac15+\frac1{10}+\frac1{10}+\frac15\right)=\frac3{10},$$

and indeed $1-D_{\mathrm{TV}}(p,q)=1-\frac3{10}=\frac7{10}=\alpha$, matching part (c).

**2.** Let $(X,Y)$ be any coupling of $p$ and $q$. For each token $x$, the event $\{X=Y=x\}$ is contained in both $\{X=x\}$ and $\{Y=x\}$, so

$$\mathbb{P}(X=x,Y=x)\le\min\{\mathbb{P}(X=x),\mathbb{P}(Y=x)\}=\min\{p(x),q(x)\}.$$

The events $\{X=Y=x\}$ for different $x$ are disjoint, so summing over $x$ gives

$$\mathbb{P}(X=Y)=\sum_{x\in V}\mathbb{P}(X=x,Y=x)\le\sum_{x\in V}\min\{p(x),q(x)\}.\ \blacksquare$$

**3.** In the speculative construction the final output $X$ and the draft proposal $Y$ form a coupling of $p$ and $q$: part (d) shows marginally $X\sim p$, and $Y\sim q$ by construction. They agree exactly when the proposal is accepted: on acceptance $X=Y$ by definition, while on rejection the proposal $Y$ must lie in the set $\{x:q(x)>p(x)\}$ (a token with $q(x)\le p(x)$ is always accepted) whereas the residual output $X$ lies in $\{x:p(x)>q(x)\}$ — two disjoint sets, so $X\ne Y$ whenever the proposal is rejected:

$$\mathbb{P}(X=Y)=\mathbb{P}(\text{accept})=\sum_x\min\{p(x),q(x)\}=1-D_{\mathrm{TV}}(p,q),$$

which equals the upper bound from part (e).2. Hence no coupling of $p$ and $q$ can make the two samples agree more often: speculative sampling is a **maximal coupling**. Interpretation: the acceptance probability is exactly the total overlap of the two distributions. The better the draft model approximates the target (smaller $D_{\mathrm{TV}}$), the larger the acceptance probability; a perfect draft ($q=p$) gives $D_{\mathrm{TV}}=0$ and acceptance $1$, while a poor draft wastes compute on rejections and residual resampling but remains lossless.""")

md(r"""### (f) From one token to an entire generated sequence

The conditional distributions at the second position (given $X_1=A$) are

| Next token $x$ | $A$ | $B$ | $C$ | $D$ |
|---|---|---|---|---|
| $p(x\mid A)$ | $\frac12$ | $\frac14$ | $\frac14$ | $0$ |
| $q(x\mid A)$ | $\frac14$ | $\frac12$ | $0$ | $\frac14$ |

**1.** The draft can only propose tokens with $q(x\mid A)>0$, namely $A$, $B$, $D$:

$$a(A)=\min\left\{1,\tfrac{1/2}{1/4}\right\}=1,\qquad
a(B)=\min\left\{1,\tfrac{1/4}{1/2}\right\}=\frac12,\qquad
a(D)=\min\left\{1,\tfrac{0}{1/4}\right\}=0.$$

The total acceptance probability is the overlap mass:

$$\alpha=\sum_x\min\{p(x\mid A),q(x\mid A)\}=\frac14+\frac14+0+0=\frac12,$$

so the acceptance and rejection probabilities are both $\frac12$.

**2.** The residual masses are $d(A)=(\frac12-\frac14)_+=\frac14$, $d(B)=0$, $d(C)=(\frac14-0)_+=\frac14$, $d(D)=0$, with total $\frac12$. The normalized residual is

$$r(A)=\frac{1/4}{1/2}=\frac12,\qquad r(C)=\frac{1/4}{1/2}=\frac12,\qquad r(B)=r(D)=0.$$

Although $q(C\mid A)=0$ means the draft never proposes $C$, the token $C$ can still be produced through the residual correction:

$$\mathbb{P}(X_2=C\mid X_1=A)=\min\{p(C\mid A),q(C\mid A)\}+\mathbb{P}(\text{reject})\,r(C)
=0+\frac12\cdot\frac12=\frac14=p(C\mid A).$$

So the speculative procedure generates $C$ with exactly its target probability.

**3.** By part (f).2 the conditional mass of $C$ at position 2 comes entirely through the residual channel:

$$\mathbb{P}(X_2=C\mid X_1=A)=\min\{p(C\mid A),q(C\mid A)\}+\mathbb{P}(\text{reject})\,r(C)=0+\frac12\cdot\frac12=\frac14.$$

The first token is generated by the same one-token procedure with an empty prefix, so by part (d) $\mathbb{P}(X_1=A)=p(A)=\frac25$. Hence

$$\mathbb{P}(X_1=A,X_2=C)=\frac25\cdot\frac14=\frac1{10}
=p(A)\,p(C\mid A),$$

which agrees exactly with direct autoregressive sampling from the target model.

**4.** We argue by induction on $T$. For $T=1$, the same one-token procedure of part (d) applied to $p(\cdot)$ itself gives $\mathbb{P}(X_1=x)=p(x)$. Suppose the emitted prefix $X_{1:t-1}$ has the target joint law. Condition on any fixed prefix value: the speculative step at position $t$ is exactly the single-token procedure of part (d) applied to the conditional distributions $p(\cdot\mid X_{1:t-1})$ and $q(\cdot\mid X_{1:t-1})$, so for every token $x$,

$$\mathbb{P}(X_t=x\mid X_{1:t-1})=\min\{p,q\}+(p-q)_+=p(x\mid X_{1:t-1}).$$

Since this holds for every prefix value, it holds jointly, and the chain rule gives

$$\mathbb{P}(X_{1:T})=\prod_{t=1}^{T}\mathbb{P}(X_t\mid X_{1:t-1})
=\prod_{t=1}^{T}p(X_t\mid X_{1:t-1}).\ \blacksquare$$

The discarding rule is essential for this argument: when the proposal at position $t$ is rejected, the emitted $X_t$ comes from the residual distribution, not from the draft. Any draft tokens at positions $t+1,t+2,\dots$ were generated by the draft conditioned on a prefix containing the rejected token, i.e. under a different history than the one actually emitted. Their conditional distributions are therefore the wrong ones for the corrected prefix, so keeping them would break the inductive hypothesis. The algorithm must discard the whole drafted suffix after the first rejection and resume drafting from the corrected prefix.""")

md(r"""### (g) Why can speculative decoding be faster?

**1.** The first $L$ proposals are accepted and the $(L+1)$-th is rejected; with $K=3$ and $\alpha=7/10$:

$$\mathbb{P}(L=0)=1-\alpha=\frac3{10},\qquad
\mathbb{P}(L=1)=\alpha(1-\alpha)=\frac{21}{100},$$
$$\mathbb{P}(L=2)=\alpha^2(1-\alpha)=\frac{147}{1000},\qquad
\mathbb{P}(L=3)=\alpha^3=\frac{343}{1000}.$$

(Check: $300+210+147+343=1000$.)

**2.** The number of emitted tokens is $L+1$. For $1\le j\le K$, the event $L\ge j$ means the first $j$ proposals were all accepted, so $\mathbb{P}(L\ge j)=\alpha^j$. By the tail-sum formula for expectation,

$$\mathbb{E}[L]=\sum_{j=1}^{K}\mathbb{P}(L\ge j)=\sum_{j=1}^{K}\alpha^j
\quad\Longrightarrow\quad
\mathbb{E}[L+1]=1+\sum_{j=1}^{K}\alpha^j=\sum_{j=0}^{K}\alpha^j.\ \blacksquare$$

For $K=3$ and $\alpha=7/10$:

$$\mathbb{E}[L+1]=1+\frac7{10}+\frac{49}{100}+\frac{343}{1000}=\frac{2533}{1000}=2.533.$$

A direct check: $1\cdot\frac{300}{1000}+2\cdot\frac{210}{1000}+3\cdot\frac{147}{1000}+4\cdot\frac{343}{1000}=\frac{2533}{1000}$.

**3.** The expected $2.533$ tokens per round is a token count, not a wall-clock time. Two important factors determine the actual speedup:

- **Drafting cost.** The $K$ draft tokens are themselves generated by autoregressive calls to the draft model, which take real time. If the draft is not much cheaper than the target, this sequential overhead eats into or even exceeds the savings.
- **Verification cost and hardware utilization.** Evaluating $K$ tokens in one parallel target-model pass is nearly as fast as decoding one token only when the hardware has spare parallelism (small batch, memory-bound regime). On saturated hardware the wider pass costs more, and the computation on rejected suffix tokens is discarded work. Additional overheads — residual sampling, bookkeeping, and the fact that the real acceptance rate varies with context rather than being a fixed $\alpha$ — also reduce the practical gain.""")

md(r"""### Final synthesis

$$\text{Uniform Sampling} \Rightarrow \text{Classical Acceptance–Rejection}
\Rightarrow \text{Overlap Acceptance + Residual Correction}
\Rightarrow \text{Maximal Coupling} \Rightarrow \text{Lossless Speculative Decoding}$$

A cheap draft model only chooses *where proposals fall*; exactness comes from two corrections. Accepted tokens already carry the shared probability mass, since $\mathbb{P}(Y=x,\text{accept})=\min\{p(x),q(x)\}$. Whatever the draft misses is exactly the residual mass, because $p(x)=\min\{p(x),q(x)\}+(p(x)-q(x))_+$, and resampling from the normalized residual after rejection restores it, so the emitted tokens follow $p$ exactly. Efficiency comes from $\mathbb{P}(\text{accept})=1-D_{\mathrm{TV}}(p,q)$: a draft close to the target accepts most proposals, and one parallel target-model pass verifies several drafted tokens, emitting $\mathbb{E}[L+1]>1$ tokens per round. The draft's errors cost time, never correctness.""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("HW2_solution.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("written HW2_solution.ipynb with", len(cells), "cells")
