import json, textwrap
from pathlib import Path
cells=[]
def md(s):
    cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip()+'\n'})
def code(s):
    cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':textwrap.dedent(s).strip()+'\n'})

md(r'''
## 8. Standard normal sampling: MH, HMC, and Box–Muller

The target is $\pi(x)=(2\pi)^{-1/2}e^{-x^2/2}$; its mean and variance are $0$ and $1$.

**(a) Random-walk Metropolis–Hastings.** Propose $y=x+sZ$, $Z\sim N(0,1)$. Symmetry cancels the proposal ratio, so
$$\alpha(x,y)=\min\{1,\exp[-(y^2-x^2)/2]\}.$$
A rejection records another copy of the current state. These repeated values are part of the Markov chain and must be retained.

**(b) Hamiltonian Monte Carlo.** Introduce independent momentum $v\sim N(0,1)$ and
$$H(x,v)=\tfrac12x^2+\tfrac12v^2.$$
For a general log density $\ell$, one leapfrog trajectory uses
$$v\leftarrow v+\tfrac\epsilon2\ell'(x),\qquad
[x\leftarrow x+\epsilon v;\ v\leftarrow v+\epsilon\ell'(x)]\quad\text{with a final half momentum step}.$$
We negate the final momentum and accept with $\min(1,e^{H_{\rm old}-H_{\rm new}})$. Leapfrog is volume preserving, and the momentum flip makes the proposal reversible; the MH test corrects numerical integration error. Momentum is refreshed every iteration. An independently randomized number of leapfrog steps reduces trajectory resonance without changing the invariant distribution. Here $\ell'(x)=-x$.

**(c) Box–Muller.** For independent $U_1,U_2\sim U(0,1)$,
$$Z_1=\sqrt{-2\log U_1}\cos(2\pi U_2),\qquad
Z_2=\sqrt{-2\log U_1}\sin(2\pi U_2).$$
The polar Jacobian $r$ transforms their joint density into $(2\pi)^{-1}\exp[-(z_1^2+z_2^2)/2]$, so the two outputs are independent standard normals. The implementation uses $1-U$ in the logarithm to exclude zero.

The following reusable samplers also serve Problems 9, 11, and 13–15. Warm-up is discarded, sampling parameters are fixed in advance, and acceptance rates count post-warm-up proposals. ESS and Monte Carlo standard errors account for serial dependence using the notebook's stated autocorrelation estimator; they are estimates, not convergence certificates.
''')
code(r'''
# Shared scalar samplers for Problems 8--15. All rejected states are recorded.
def p8_mcmc(logp, *, rng, method="MH", grad=None, step=1.0,
            n=20000, burn=2000, x0=0.0, leapfrog_steps=8):
    x = float(x0)
    lx = float(logp(x))
    out = np.empty(n)
    accepted = 0
    start = time.perf_counter()
    for it in range(n + burn):
        if method == "MH":
            y = x + step * rng.normal()
            ly = float(logp(y))
            loga = ly - lx
        elif method == "MALA":
            gx = float(grad(x))
            forward_mean = x + 0.5 * step**2 * gx
            y = forward_mean + step * rng.normal()
            ly = float(logp(y))
            reverse_mean = y + 0.5 * step**2 * float(grad(y))
            # The state-dependent Gaussian proposal is NOT symmetric.
            loga = (ly - lx - (x - reverse_mean)**2 / (2 * step**2)
                    + (y - forward_mean)**2 / (2 * step**2))
        elif method == "HMC":
            momentum0 = rng.normal()
            y = x
            momentum = momentum0 + 0.5 * step * float(grad(y))
            L = int(rng.integers(max(1, leapfrog_steps - 2), leapfrog_steps + 3))
            for j in range(L):
                y += step * momentum
                if j != L - 1:
                    momentum += step * float(grad(y))
            momentum += 0.5 * step * float(grad(y))
            momentum = -momentum
            ly = float(logp(y))
            loga = ly - lx + 0.5 * (momentum0**2 - momentum**2)
        else:
            raise ValueError("Unknown sampler")
        take = not np.isnan(loga) and np.log(max(rng.random(), np.finfo(float).tiny)) < min(0.0, loga)
        if take:
            x, lx = float(y), ly
        if it >= burn:
            out[it - burn] = x
            accepted += int(take)
    return {"samples": out, "acceptance": accepted / n,
            "elapsed": time.perf_counter() - start}


def p8_rejection(propose, log_accept, *, rng, n=20000):
    # Vectorized batches; proposals and accepts include the whole final batch.
    pieces, kept, attempts, successes = [], 0, 0, 0
    start = time.perf_counter()
    while kept < n:
        batch = max(1024, min(100000, 2 * (n - kept)))
        y = propose(rng, batch)
        loga = np.asarray(log_accept(y))
        assert np.max(loga) < 1e-10, "Envelope bound is violated"
        mask = np.log(np.maximum(rng.random(batch), np.finfo(float).tiny)) < loga
        selected = y[mask]
        pieces.append(selected)
        kept += len(selected)
        successes += int(mask.sum())
        attempts += batch
    return {"samples": np.concatenate(pieces)[:n],
            "acceptance": successes / attempts, "proposals": attempts,
            "elapsed": time.perf_counter() - start}


def p8_acf(x, maxlag=100):
    a = np.asarray(x, dtype=float) - np.mean(x)
    f = np.fft.rfft(a, n=1 << (2 * len(a) - 1).bit_length())
    acov = np.fft.irfft(f * np.conjugate(f))[:maxlag + 1]
    return acov / acov[0] if acov[0] > 0 else np.ones(maxlag + 1)


def p8_summary(results, exact_mean, exact_variance):
    rows = []
    for name, result in results.items():
        x = result["samples"]
        row = {"method": name, **summarize_samples(x, result["elapsed"])}
        row.update(acceptance=result.get("acceptance", np.nan),
                   mean_error=np.mean(x) - exact_mean,
                   variance_error=np.var(x, ddof=1) - exact_variance,
                   mcse_variance=summarize_samples((x - exact_mean)**2)["mcse_mean"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def p8_compare_plot(results, pdf, limits, exact_mean, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    grid = np.linspace(*limits, 500)
    for name, result in results.items():
        x = result["samples"]
        # Divide by ALL observations, including those outside the plotted range.
        counts, edges = np.histogram(x, bins=70, range=limits)
        axes[0, 0].stairs(counts / (len(x) * np.diff(edges)), edges, label=name, alpha=.8)
        axes[0, 1].plot(x[:250], label=name, alpha=.65, lw=.8)
        axes[1, 0].plot(p8_acf(x), label=name)
        ix = np.unique(np.linspace(100, len(x), 180).astype(int))
        axes[1, 1].plot(ix, np.cumsum(x)[ix - 1] / ix, label=name)
    axes[0, 0].plot(grid, pdf(grid), "k--", lw=2, label="exact density")
    axes[1, 1].axhline(exact_mean, color="k", ls="--")
    axes[0, 0].set(title="Sample density", xlabel="x", ylabel="density")
    axes[0, 1].set(title="First 250 retained states", xlabel="iteration", ylabel="x")
    axes[1, 0].set(title="Autocorrelation", xlabel="lag", ylabel="ACF")
    axes[1, 1].set(title="Running mean", xlabel="retained sample size", ylabel="mean")
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


p8_logp = lambda x: -0.5 * x*x
p8_grad = lambda x: -x
p8_results = {
    "MH": p8_mcmc(p8_logp, rng=np.random.default_rng(803), step=2.4),
    "HMC": p8_mcmc(p8_logp, grad=p8_grad, method="HMC", step=.2,
                   leapfrog_steps=7, rng=np.random.default_rng(804))}
p8_rng = np.random.default_rng(805)
p8_start = time.perf_counter()
p8_u = p8_rng.random((10000, 2))
p8_r = np.sqrt(-2 * np.log(1 - p8_u[:, 0]))
p8_angle = 2 * np.pi * p8_u[:, 1]
p8_bm = np.column_stack((p8_r * np.cos(p8_angle), p8_r * np.sin(p8_angle))).ravel()
p8_results["Box-Muller"] = {"samples": p8_bm, "acceptance": np.nan,
                            "elapsed": time.perf_counter() - p8_start}
display(p8_summary(p8_results, 0., 1.))
p8_compare_plot(p8_results, stats.norm.pdf, (-4, 4), 0, "Problem 8: standard normal")
''')
md(r'''
**(d) Comparison.** Box–Muller produces independent samples without warm-up, tuning, gradients, or rejection; it is the natural choice for this target. It needs logarithms, square roots, and trigonometric operations, and its special transformation does not directly solve general target distributions. MH only needs density ratios and is easy to implement, but short proposals create correlated samples and long proposals are often rejected. HMC uses gradients and several evaluations per proposal, can move farther with high acceptance, and is valuable in higher dimensions; in this one-dimensional example its setup and leapfrog cost are unnecessary for direct normal generation. A high acceptance rate alone does not imply efficient sampling. The table compares ESS per second including warm-up time for MCMC and generation time for Box–Muller, excluding plotting and diagnostics; timings are machine dependent.
''')

md(r'''
## 9. Sampling $\operatorname{Beta}(5,5)$

The density is $f(x)=630x^4(1-x)^4\mathbf 1_{(0,1)}(x)$, with $E[X]=1/2$ and $\operatorname{Var}(X)=1/44$.

**(a) MH.** Use a symmetric Gaussian random walk with standard deviation $0.2$. Proposals outside $(0,1)$ are rejected, and valid proposals have acceptance probability
$$\min\left\{1,\left[\frac{y(1-y)}{x(1-x)}\right]^4\right\}.$$
Do not resample proposals until they lie inside the interval: that would change the proposal kernel and require a different Hastings ratio.

**(b) HMC with an unconstrained coordinate.** Let $z=\log[x/(1-x)]$ and $x=\sigma(z)$. Because $dx/dz=x(1-x)$,
$$\widetilde f(z)\propto x^5(1-x)^5,\qquad
\log\widetilde f(z)=5\log x+5\log(1-x)+C,\qquad
\frac{d}{dz}\log\widetilde f(z)=5-10\sigma(z).$$
HMC runs on $z\in\mathbb R$ with this transformed density, including its Jacobian; outputs are mapped back to $x$. This avoids leapfrog steps crossing a hard boundary.

**(c) Acceptance–rejection (AR).** Propose $Y\sim U(0,1)$, whose density is $q(y)=1$. Since $x(1-x)\le 1/4$,
$$f(x)\le M=630/256=2.4609375.$$
Accept if $U\le f(Y)/M=[4Y(1-Y)]^4$. The exact acceptance probability is $1/M=256/630\approx0.40635$, and accepted samples are independent.
''')
code(r'''
def p9_logp(x):
    return 4 * (math.log(x) + math.log1p(-x)) if 0 < x < 1 else -np.inf

def p9_z_logp(z):
    return float(-5 * (np.logaddexp(0., -z) + np.logaddexp(0., z)))

p9_results = {"MH": p8_mcmc(p9_logp, rng=np.random.default_rng(903), x0=.5, step=.2)}
p9_hmc = p8_mcmc(p9_z_logp, grad=lambda z: 5 - 10 * special.expit(z),
                    method="HMC", step=.25, leapfrog_steps=4,
                    rng=np.random.default_rng(904))
p9_hmc["samples"] = special.expit(p9_hmc["samples"])
p9_results["HMC (logit)"] = p9_hmc
p9_results["AR"] = p8_rejection(lambda rng, n: rng.random(n),
                                  lambda x: 4 * np.log(4 * x * (1 - x)),
                                  rng=np.random.default_rng(905))
display(p8_summary(p9_results, .5, 1 / 44))
print("AR theoretical acceptance:", 256 / 630)
p8_compare_plot(p9_results, lambda x: stats.beta.pdf(x, 5, 5), (0, 1), .5,
                "Problem 9: Beta(5,5)")
''')
md(r'''
**(d) Comparison.** AR is particularly convenient here because a finite, tight uniform envelope is available; it has independent outputs at a known acceptance rate. MH has the simplest generic implementation but pays for boundary rejections and correlation. HMC avoids boundary issues after the logit transformation and often improves movement per transition, but requires the Jacobian, a gradient, and leapfrog tuning. For this one-dimensional beta distribution the AR construction is easier than HMC; in higher dimensions an AR envelope can deteriorate rapidly while HMC remains useful. The density, traces, ACFs, and moment errors above diagnose the chosen implementations rather than establish a universal ranking.
''')

md(r'''
## 10. Gibbs sampling a correlated bivariate normal

For $\rho\in\{0.6,-0.6\}$, the target has mean $(0,0)$ and covariance
$$\Sigma=\begin{pmatrix}1&\rho\\\rho&1\end{pmatrix}.$$
Completing the square in the joint normal density gives
$$X\mid Y=y\sim N(\rho y,1-\rho^2),\qquad
Y\mid X=x\sim N(\rho x,1-\rho^2).$$
One systematic Gibbs sweep first draws $X_{t+1}$ using $Y_t$, then $Y_{t+1}$ using the **new** $X_{t+1}$. Each step samples a full conditional and needs no MH correction. The resulting two-step sweep preserves the joint target. Its marginal lag-$k$ autocorrelation is $\rho^{2k}$, so $\rho=0.6$ and $-0.6$ have the same marginal serial correlation even though their within-state correlations have opposite signs. The stationary asymptotic integrated autocorrelation time is $(1+\rho^2)/(1-\rho^2)=2.125$.
''')
code(r'''
p10_results, p10_rows = {}, []
for p10_j, p10_rho in enumerate((.6, -.6)):
    p10_rng = np.random.default_rng(1003 + p10_j)
    p10_xy = np.empty((20000, 2))
    p10_x, p10_y = 0., 0.
    p10_sd = np.sqrt(1 - p10_rho**2)
    p10_start = time.perf_counter()
    for p10_it in range(22000):
        p10_x = p10_rho * p10_y + p10_sd * p10_rng.normal()
        p10_y = p10_rho * p10_x + p10_sd * p10_rng.normal()
        if p10_it >= 2000:
            p10_xy[p10_it - 2000] = p10_x, p10_y
    p10_elapsed = time.perf_counter() - p10_start
    p10_results[p10_rho] = p10_xy
    p10_rows.append({"rho": p10_rho, "mean_X": p10_xy[:, 0].mean(),
                     "mean_Y": p10_xy[:, 1].mean(), "var_X": p10_xy[:, 0].var(ddof=1),
                     "var_Y": p10_xy[:, 1].var(ddof=1),
                     "corr_XY": np.corrcoef(p10_xy.T)[0, 1],
                     "ESS_X": effective_sample_size(p10_xy[:, 0]),
                     "ESS_Y": effective_sample_size(p10_xy[:, 1]),
                     "MCSE_X": summarize_samples(p10_xy[:, 0])["mcse_mean"],
                     "MCSE_Y": summarize_samples(p10_xy[:, 1])["mcse_mean"],
                     "seconds": p10_elapsed})
display(pd.DataFrame(p10_rows).set_index("rho"))
p10_fig, p10_axes = plt.subplots(2, 2, figsize=(11, 7))
for p10_j, (p10_rho, p10_xy) in enumerate(p10_results.items()):
    p10_axes[p10_j, 0].scatter(*p10_xy[:2500].T, s=4, alpha=.2)
    p10_axes[p10_j, 0].set(xlabel="X", ylabel="Y", title=f"Joint draws, rho={p10_rho}")
    p10_axes[p10_j, 0].set_aspect("equal", adjustable="box")
    p10_axes[p10_j, 1].plot(p8_acf(p10_xy[:, 0], 25), label="X empirical ACF")
    p10_axes[p10_j, 1].plot(p8_acf(p10_xy[:, 1], 25), label="Y empirical ACF")
    p10_axes[p10_j, 1].plot(np.arange(26), p10_rho**(2 * np.arange(26)), "k--", label="exact ACF")
    p10_axes[p10_j, 1].set(xlabel="lag (sweeps)", ylabel="ACF")
    p10_axes[p10_j, 1].legend()
p10_fig.tight_layout()
plt.show()
''')

md(r'''
## 11. Chicken–egg inference with unknown hatching probability

**Model assumption.** The question gives parameters but does not restate the hierarchy. We use the usual chicken–egg model
$$N\sim\operatorname{Poisson}(\lambda),\quad p\sim\operatorname{Beta}(a,b)
\quad\text{independently},\qquad X\mid N,p\sim\operatorname{Binomial}(N,p).$$
Here $\lambda=10$, $a=b=1$, and $X=x=7$ is observed; $N\ge x$ is unobserved.

**(a) Gibbs full conditionals.** Multiplying the binomial likelihood by the beta prior gives
$$p\mid N,x\sim\operatorname{Beta}(a+x,b+N-x).$$
Writing $K=N-x$ and canceling factors constant in $N$ gives
$$K\mid p,x\sim\operatorname{Poisson}(\lambda(1-p)),\qquad N=x+K.$$
A sweep updates $N$ given the old $p$, then $p$ given the new $N$.

**(b) Collapsed MH.** Poisson thinning implies $X\mid p\sim\operatorname{Poisson}(\lambda p)$. Integrating out $N$ therefore gives
$$\pi(p\mid x)\propto p^{a+x-1}(1-p)^{b-1}e^{-\lambda p},\quad 0<p<1.$$
We run a symmetric Gaussian random walk on $p$, rejecting proposals outside $(0,1)$ and accepting valid proposals using the above posterior density ratio. This is an MH sampler for exactly the same marginal posterior as Gibbs.

For the given uniform prior, define
$$I_r=\int_0^1p^{x+r}e^{-10p}\,dp=\frac{\gamma(x+r+1,10)}{10^{x+r+1}}.$$
The reference posterior mean is $I_1/I_0$, and the variance is $I_2/I_0-(I_1/I_0)^2$. We evaluate these integrals by accurate quadrature below.
''')
code(r'''
p11_lambda, p11_a, p11_b, p11_x = 10., 1., 1., 7
p11_integrals = [integrate.quad(lambda p: p**(p11_x + r) * np.exp(-p11_lambda * p),
                                0, 1, epsabs=1e-13, epsrel=1e-12)[0] for r in range(3)]
p11_mean = p11_integrals[1] / p11_integrals[0]
p11_var = p11_integrals[2] / p11_integrals[0] - p11_mean**2
p11_rng = np.random.default_rng(1103)
p11_p, p11_N = .5, p11_x
p11_draws = np.empty(20000)
p11_start = time.perf_counter()
for p11_it in range(22000):
    p11_N = p11_x + p11_rng.poisson(p11_lambda * (1 - p11_p))
    p11_p = p11_rng.beta(p11_a + p11_x, p11_b + p11_N - p11_x)
    if p11_it >= 2000:
        p11_draws[p11_it - 2000] = p11_p
p11_results = {"Gibbs": {"samples": p11_draws, "acceptance": np.nan,
                           "elapsed": time.perf_counter() - p11_start}}
def p11_logpost(p):
    if not 0 < p < 1:
        return -np.inf
    return (p11_a + p11_x - 1) * math.log(p) + (p11_b - 1) * math.log1p(-p) - p11_lambda * p
p11_results["MH (collapsed)"] = p8_mcmc(p11_logpost, rng=np.random.default_rng(1104), x0=.5, step=.3)
print(f"Quadrature reference: posterior mean={p11_mean:.8f}, variance={p11_var:.8f}")
display(p8_summary(p11_results, p11_mean, p11_var))
p8_compare_plot(p11_results,
                lambda p: p**p11_x * np.exp(-p11_lambda*p) / p11_integrals[0],
                (0, 1), p11_mean, "Problem 11: posterior hatching probability")
''')
md(r'''
**(c) Comparison.** Gibbs uses simple beta and Poisson draws, needs no step-size tuning, and also generates latent egg counts. Its samples are still dependent because the two latent variables influence each other. Collapsed MH eliminates $N$ and requires only a one-dimensional density evaluation, but its efficiency depends on the proposal scale and includes boundary rejections. Gibbs has no MH acceptance test, so its acceptance entry is N/A. Compare both estimates with the quadrature reference on the scale of their reported MCSEs, and compare ESS per second rather than iteration counts alone. Collapsing removes a latent variable; it does not by itself guarantee that this particular MH implementation is faster than Gibbs.
''')

md(r'''
## 12. Gibbs sampling the three-dimensional joint distribution

The unnormalized mass/density is
$$\pi(x,p,n)\propto {n\choose x}p^x(1-p)^{n-x}\frac{4^n}{n!},
\quad n\ge0,\quad0\le x\le n,\quad0<p<1.$$
Summing over $x$ gives $1$ for the binomial factor, integrating over $p$ gives $1$, and summing over $n$ gives $e^4$. Thus the partition function is $Z=e^4$ (the density multiplier is $e^{-4}$), and the joint is the hierarchical model
$$N\sim\operatorname{Poisson}(4),\quad P\sim U(0,1),\quad N\perp P,
\qquad X\mid N,P\sim\operatorname{Binomial}(N,P).$$
The three Gibbs conditionals are
$$X\mid P=p,N=n\sim\operatorname{Binomial}(n,p),$$
$$P\mid X=x,N=n\sim\operatorname{Beta}(x+1,n-x+1),$$
$$N\mid(X=x,P=p)\ \overset{d}{=}\ x+\operatorname{Poisson}(4(1-p)).$$
In the last line, the intended notation is $N=x+K$ with $K\mid x,p\sim\operatorname{Poisson}(4(1-p))$. In a sweep, update $X$, then $P$, then $N$, always using the most recently updated values. The support constraint $N\ge X$ is then satisfied automatically.

Useful marginal benchmarks are
$$E[P]=\tfrac12,\quad\operatorname{Var}(P)=\tfrac1{12},\quad
E[N]=\operatorname{Var}(N)=4,$$
$$X\mid P=p\sim\operatorname{Poisson}(4p),\qquad
E[X]=2,\quad\operatorname{Var}(X)=E[4P]+\operatorname{Var}(4P)=\tfrac{10}{3}.$$
The exact marginal PMF of $X$ is
$$\Pr(X=k)=\int_0^1e^{-4p}\frac{(4p)^k}{k!}\,dp
=\frac{\gamma(k+1,4)}{4\,k!}=\tfrac14\operatorname{gammainc}(k+1,4),$$
where the final function denotes the **regularized** lower incomplete gamma function. Although $P$ and $N$ are independent marginally, $X$ depends on both. As further joint checks, $\operatorname{Cov}(X,N)=2$ and $\operatorname{Cov}(X,P)=1/3$.
''')
code(r'''
# 5,000 warm-up sweeps and 100,000 retained sweeps.
p12_rng = np.random.default_rng(1203)
p12_X, p12_P, p12_N = 2, .5, 4
p12_chain = np.empty((100000, 3))
for p12_it in range(105000):
    p12_X = p12_rng.binomial(p12_N, p12_P)
    p12_P = p12_rng.beta(p12_X + 1, p12_N - p12_X + 1)
    p12_N = p12_X + p12_rng.poisson(4 * (1 - p12_P))
    if p12_it >= 5000:
        p12_chain[p12_it - 5000] = p12_X, p12_P, p12_N
assert np.all(p12_chain[:, 2] >= p12_chain[:, 0])
p12_rows=[]
for p12_j, (p12_name, p12_m, p12_v) in enumerate((("X", 2, 10/3), ("P", .5, 1/12), ("N", 4, 4))):
    p12_rows.append({"variable":p12_name, **summarize_samples(p12_chain[:, p12_j]),
                      "exact_mean":p12_m, "exact_variance":p12_v,
                      "MCSE_variance":summarize_samples((p12_chain[:, p12_j]-p12_m)**2)["mcse_mean"]})
display(pd.DataFrame(p12_rows).set_index("variable"))
print("Empirical covariance matrix (X,P,N):\n", np.cov(p12_chain.T))
print("Exact covariance matrix (X,P,N):\n", np.array([[10/3, 1/3, 2], [1/3, 1/12, 0], [2, 0, 4]]))
p12_fig, p12_axes = plt.subplots(1, 3, figsize=(13, 3.5))
p12_k = np.arange(17)
for p12_ax, p12_column, p12_name, p12_pmf in [
    (p12_axes[0], 0, "X", .25 * special.gammainc(p12_k + 1, 4)),
    (p12_axes[2], 2, "N", stats.poisson.pmf(p12_k, 4))]:
    p12_freq = np.bincount(p12_chain[:, p12_column].astype(int), minlength=17)[:17] / len(p12_chain)
    p12_ax.bar(p12_k, p12_freq, alpha=.5, label="Gibbs")
    p12_ax.plot(p12_k, p12_pmf, "ko", ms=3, label="exact")
    p12_ax.set(xlabel=p12_name, ylabel="probability")
    p12_ax.legend()
p12_axes[1].hist(p12_chain[:, 1], bins=35, density=True, alpha=.5, label="Gibbs")
p12_axes[1].axhline(1, color="k", ls="--", label="Uniform(0,1)")
p12_axes[1].set(xlabel="P", ylabel="density")
p12_axes[1].legend()
p12_fig.tight_layout()
plt.show()
''')

md(r'''
## 13. Normal–normal posterior and MH proposal scale

Completing the square gives
$$\theta\mid y\sim N(m,v),\qquad
v=(\tau^{-2}+\sigma^{-2})^{-1},\qquad
m=v(\mu/\tau^2+y/\sigma^2).$$
For $y=3$, $\mu=0$, $\sigma^2=1$, $\tau^2=4$, the exact posterior mean is $m=2.4$ and its variance is $v=0.8$.

The problem lists $d$ without explicitly specifying its proposal interpretation. Here we use the common symmetric uniform random walk
$$\theta'\mid\theta\sim U(\theta-d,\theta+d),\qquad
\alpha=\min\{1,\exp[-((\theta'-m)^2-(\theta-m)^2)/(2v)]\}.$$
All six requested values $d\in\{0.1,0.5,1,5,10,100\}$ use 5,000 warm-up proposals and 50,000 retained proposals, starting at $\theta_0=0$ with fixed independent seeds. No thinning or removal of repeated states is applied. This permits an honest comparison of small-step diffusion and large-step rejection.
''')
code(r'''
p13_m, p13_v = 2.4, .8
p13_results = {}
for p13_i, p13_d in enumerate((.1, .5, 1., 5., 10., 100.)):
    p13_rng = np.random.default_rng(1303 + p13_i)
    p13_theta = 0.
    p13_out = np.empty(50000)
    p13_accept = 0
    p13_start = time.perf_counter()
    for p13_it in range(55000):
        p13_proposal = p13_theta + p13_rng.uniform(-p13_d, p13_d)
        p13_loga = -((p13_proposal - p13_m)**2 - (p13_theta - p13_m)**2) / (2 * p13_v)
        p13_take = np.log(max(p13_rng.random(), np.finfo(float).tiny)) < min(0., p13_loga)
        if p13_take:
            p13_theta = p13_proposal
        if p13_it >= 5000:
            p13_out[p13_it - 5000] = p13_theta
            p13_accept += p13_take
    p13_results[f"d={p13_d:g}"] = {"samples": p13_out, "acceptance": p13_accept/50000,
                                   "elapsed":time.perf_counter() - p13_start}
p13_table = p8_summary(p13_results, p13_m, p13_v)
display(p13_table)
p13_fig, p13_axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True, sharey=True)
for p13_ax, (p13_name, p13_result) in zip(p13_axes.flat, p13_results.items()):
    p13_ax.plot(p13_result["samples"][:1500], lw=.65)
    p13_ax.axhline(p13_m, color="k", ls="--")
    p13_ax.set(title=f"{p13_name}; acceptance={p13_result['acceptance']:.3f}",
               xlabel="retained iteration", ylabel="theta")
p13_fig.tight_layout()
plt.show()
p13_fig, p13_ax = plt.subplots(figsize=(9, 3))
for p13_name, p13_result in p13_results.items():
    p13_ax.plot(p8_acf(p13_result["samples"], 200), label=p13_name)
p13_ax.set(xlabel="lag", ylabel="ACF", title="Proposal scale changes serial dependence")
p13_ax.legend(ncol=3)
p13_fig.tight_layout()
plt.show()
print("Largest measured ESS per second:", p13_table["ess_per_second"].idxmax())
print("Small-step versus moderate-step ESS:", p13_table.loc[["d=0.1", "d=1", "d=5"], "ess"].to_dict())
''')
md(r'''
Small $d$ usually gives acceptance near one while exploring the posterior slowly; a smooth trace can indicate poor mixing rather than accuracy. Very large $d$ often proposes outside the posterior's main mass, creating long repeated-state plateaus. Intermediate scales balance movement and rejection. The exact posterior is unchanged across all six runs, but finite-run estimates and MCSEs vary. In particular, the $d=0.1$ run has much less information than its raw sample count suggests. An autocorrelation estimate from one run can itself miss slow modes, so these diagnostics should not be interpreted as a proof of convergence. Because the exact posterior is available here, direct normal simulation would be preferable if MH were not the assigned exercise.
''')

md(r'''
## 14. Student $t_5$: MH, MALA, HMC, and AR

The given density is the standard Student $t$ density with five degrees of freedom:
$$f(x)=\frac{8}{3\pi\sqrt5}\left(1+\frac{x^2}{5}\right)^{-3},\qquad
E[X]=0,\quad\operatorname{Var}(X)=\frac53.$$
Use $\ell(x)=-3\log(1+x^2/5)+C$ and gradient $\ell'(x)=-6x/(5+x^2)$.

**(a) MH.** A symmetric normal random walk uses $\min(1,e^{\ell(y)-\ell(x)})$.

**(b) MALA.** With noise scale $s$, propose
$$y=x+\frac{s^2}{2}\ell'(x)+sZ,\quad Z\sim N(0,1).$$
Writing $m(x)=x+s^2\ell'(x)/2$, the correct log acceptance ratio is
$$\log r=\ell(y)-\ell(x)-\frac{(x-m(y))^2}{2s^2}+\frac{(y-m(x))^2}{2s^2}.$$
Both proposal densities are required because their centers depend on the current state. Using only the target ratio would generally give the wrong stationary distribution.

**(c) HMC.** Apply the corrected leapfrog algorithm from Problem 8 to $H(x,v)=-\ell(x)+v^2/2$, using the gradient above.

**(d) AR with a proved global bound.** Choose the standard Cauchy proposal $q(x)=1/[\pi(1+x^2)]$. For $t=x^2\ge0$,
$$\frac{f(x)}{q(x)}=\frac{8}{3\sqrt5}\frac{1+t}{(1+t/5)^3}.$$
The derivative of its logarithm is
$$\frac1{1+t}-\frac3{5+t}=\frac{2-2t}{(1+t)(5+t)},$$
so the maximum occurs at $t=1$. Therefore
$$M=\frac{250}{81\sqrt5}\approx1.38029,\qquad
\Pr(\text{accept})=\frac1M=\frac{81\sqrt5}{250}\approx0.72449.$$
Generate Cauchy proposals and retain them with probability $f(y)/(Mq(y))$. Cauchy has heavier tails than the target, ensuring a finite envelope.
''')
code(r'''
p14_logp = lambda x: -3 * math.log1p(x*x/5)
p14_grad = lambda x: -6 * x / (5 + x*x)
p14_results = {
    "MH": p8_mcmc(p14_logp, step=2.5, rng=np.random.default_rng(1403)),
    "MALA": p8_mcmc(p14_logp, grad=p14_grad, method="MALA", step=1.4,
                    rng=np.random.default_rng(1404)),
    "HMC": p8_mcmc(p14_logp, grad=p14_grad, method="HMC", step=.3,
                   leapfrog_steps=7, rng=np.random.default_rng(1405))}
p14_M = 250 / (81 * np.sqrt(5))
p14_results["AR"] = p8_rejection(lambda rng, n: rng.standard_cauchy(n),
    lambda x: np.log(8/(3*np.sqrt(5))) + np.log1p(x*x) - 3*np.log1p(x*x/5) - np.log(p14_M),
    rng=np.random.default_rng(1406))
display(p8_summary(p14_results, 0., 5/3))
print(f"AR envelope M={p14_M:.8f}; exact acceptance={1/p14_M:.8f}")
p14_tail = 2 * stats.t.sf(3, 5)
display(pd.DataFrame([{"method": name, "P(|X|>3)": np.mean(np.abs(r['samples']) > 3),
                        "exact_tail": p14_tail,
                        "ESS_tail": effective_sample_size((np.abs(r['samples']) > 3).astype(float)),
                        "ESS_X_squared":effective_sample_size(r['samples']**2)}
                       for name, r in p14_results.items()]).set_index("method"))
p8_compare_plot(p14_results, lambda x: stats.t.pdf(x, 5), (-7, 7), 0,
                "Problem 14: heavy-tailed Student t(5)")
''')
md(r'''
**(e) Comparison.** MH is robust and requires no derivatives, but a local proposal may spend many correlated steps in a tail. MALA uses gradient drift to guide proposals; since $\ell'(x)\to0$ as $|x|\to\infty$, its drift becomes weak far into this heavy-tailed target. HMC can traverse larger distances, but still needs multiple gradient evaluations and is not immune to long tail excursions. Cauchy AR gives independent samples with a known, reasonably high acceptance rate; its main prerequisite is the analytic envelope, which may be unavailable for general targets.

Tail and squared-state ESS are reported because the mean alone can hide tail sampling errors. For $t_5$, $E[X^4]=25$, so even independent variance estimates are noisier than for a normal target. Compare variance discrepancies with the reported MCSE for $(X-E[X])^2$; this is an asymptotic approximation to the variance-estimate MCSE. For this particular density a built-in direct Student-$t$ generator is also available, although AR is the required direct method here.
''')

md(r'''
## 15. A two-component Gaussian mixture

The target is
$$f(x)=0.4\,\phi(x-2)+0.6\,\phi(x+2).$$
Its mean is $0.4(2)+0.6(-2)=-0.4$, second moment is $1+4=5$, and variance is $5-(-0.4)^2=4.84$.

For numerical stability, evaluate $\ell(x)=\log f(x)$ with log-sum-exp. If
$$w_+(x)=\frac{0.4\phi(x-2)}{f(x)}=\sigma\!\left(\log\frac{0.4}{0.6}+4x\right),$$
then
$$\ell'(x)=w_+(x)(2-x)+(1-w_+(x))(-2-x)=4w_+(x)-2-x.$$

**(a) MH, (b) MALA, and (c) HMC** use this log density and gradient in the algorithms already derived. MALA retains its forward/reverse Gaussian proposal correction. HMC retains its numerical-energy acceptance correction. Large enough MH proposals can cross the low-density region between modes; gradient guidance alone does not guarantee such crossings.

**(d) AR with a Gaussian envelope.** Choose $q(x)=N(0,s^2)$ with $s=3$. For a unit-variance component with mean $\mu$, completing the square gives
$$\frac{\phi(x-\mu)}{q(x)}
=s\exp\left[-\frac{s^2-1}{2s^2}\left(x-\frac{\mu s^2}{s^2-1}\right)^2
+\frac{\mu^2}{2(s^2-1)}\right]
\le s\exp\left(\frac{\mu^2}{2(s^2-1)}\right).$$
Both component means have $\mu^2=4$, so their convex combination satisfies
$$f(x)\le Mq(x),\qquad M=3e^{1/4}\approx3.85208.$$
This is a valid bound even though the separate component maxima occur at different locations. The exact AR acceptance probability is $1/M\approx0.25960$; accepted outputs are independent.

For an exact mode-balance diagnostic,
$$\Pr(X>0)=0.4\Phi(2)+0.6\Phi(-2)\approx0.40455.$$
This is not exactly the component mixing weight $0.4$, because the component distributions overlap.
''')
code(r'''
def p15_logp(x):
    a = math.log(.4) - .5*(x - 2)**2
    b = math.log(.6) - .5*(x + 2)**2
    high = max(a, b)
    return high + math.log1p(math.exp(-abs(a-b))) - .5*math.log(2*math.pi)

def p15_grad(x):
    return float(4*special.expit(math.log(.4/.6) + 4*x) - 2 - x)

p15_results = {
    "MH": p8_mcmc(p15_logp, step=3.5, x0=-2., rng=np.random.default_rng(1503)),
    "MALA": p8_mcmc(p15_logp, grad=p15_grad, method="MALA", step=1.5,
                    x0=-2., rng=np.random.default_rng(1504)),
    "HMC": p8_mcmc(p15_logp, grad=p15_grad, method="HMC", step=.3,
                   leapfrog_steps=10, x0=-2., rng=np.random.default_rng(1505))}
p15_M = 3*np.exp(.25)
def p15_log_accept(x):
    lp = np.logaddexp(np.log(.4)-.5*(x-2)**2, np.log(.6)-.5*(x+2)**2) - .5*np.log(2*np.pi)
    lq = -.5*np.log(2*np.pi) - np.log(3.) - x*x/18
    return lp - lq - np.log(p15_M)
p15_results["AR"] = p8_rejection(lambda rng, n: rng.normal(0, 3, n), p15_log_accept,
                                  rng=np.random.default_rng(1506))
display(p8_summary(p15_results, -.4, 4.84))
p15_positive = .4*special.ndtr(2) + .6*special.ndtr(-2)
p15_rows=[]
for p15_name, p15_result in p15_results.items():
    p15_sign = (p15_result["samples"] > 0).astype(float)
    p15_stat = summarize_samples(p15_sign)
    p15_rows.append({"method": p15_name, "P(X>0)":p15_sign.mean(),
                     "exact_P(X>0)":p15_positive, "MCSE_P(X>0)":p15_stat["mcse_mean"],
                     "ESS_sign":p15_stat["ess"],
                     "sign_changes":int(np.count_nonzero(np.diff(p15_sign)))})
display(pd.DataFrame(p15_rows).set_index("method"))
print(f"AR exact acceptance={1/p15_M:.8f}")
p8_compare_plot(p15_results,
                lambda x: .4*stats.norm.pdf(x, 2, 1) + .6*stats.norm.pdf(x, -2, 1),
                (-6, 6), -.4, "Problem 15: bimodal Gaussian mixture")
''')
md(r'''
**(e) Comparison and limitations.** A wider MH random walk can jump between modes, at the cost of rejection. MALA improves local motion using a gradient but may favor its current mode; both its ACF and sign-indicator ESS matter. HMC can cross the central barrier when the refreshed momentum gives sufficient kinetic energy; trajectory tuning affects crossing frequency and cost. The global AR proposal has no mode trapping and gives independent outputs, but discards about $74\%$ of proposals under this conservative envelope.

The sign-change count measures crossings of $x=0$, which are a useful diagnostic but are not identical to switching an unobserved mixture label. Agreement of moments alone is insufficient for a mixture: mode mass, traces, and sign ESS are also shown. These fixed-budget experiments illustrate the selected settings; they do not prove global optimality of any sampler. For this explicitly known finite mixture, an even simpler exact sampler would first draw the component label with probabilities $(0.4,0.6)$ and then draw its normal component. AR is implemented here to satisfy the requested method and demonstrate a rigorously valid envelope.
''')

out=Path('/home/jiangye/courses/SI252/HW3/.work/part2_cells.json')
out.write_text(json.dumps(cells, ensure_ascii=False, indent=2))
print(f'Wrote {len(cells)} cells to {out}')
