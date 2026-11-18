#!/usr/bin/env python
# coding: utf-8

# # SI252 — Homework 6: State-Space Models
# 
# **Jiangye · Student ID 2026133019**  
# Due: November 22, 2026, 10:59 pm
# 
# ## Reproduction and submission
# 
# This report contains the full written solutions, executable Python cells, and their actual outputs.
# Code is placed immediately after its corresponding question; purely theoretical questions retain their derivations.
# Shared inference functions are defined in Parts B, D, and E and reused in the experiments.
# Run the notebook from the first cell to the last using **Restart Kernel and Run All**.
# No pre-existing local Python files, figures, or saved results are required.
# 
# Install the dependencies with `python -m pip install numpy scipy matplotlib sympy jupyter nbconvert`.
# The code records the actual software versions below and uses master seed **2522026**.
# Outputs are written to a separate `HW6_notebook_output` folder. All simulations are recomputed;
# execution may take several minutes. Reported runtimes depend on the machine and system load.
# The original report's timing discussion refers to its recorded run; the executable outputs and cost plots
# below also show the timings measured during this notebook run.
# 
# The submission PDF prints every code cell and its output. It also embeds this executed `.ipynb`
# as a PDF attachment, so the complete runnable notebook can be extracted from the same submission file.

# In[1]:


from pathlib import Path
import os, sys, json, math, time, platform
import numpy as np
import scipy
from scipy import stats
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy
from IPython.display import display, Image

# Keep generated files separate from the reviewed report and its results.
start_dir = Path.cwd()
if start_dir.name == "code" and start_dir.parent.name == "HW6_notebook_output":
    start_dir = start_dir.parent.parent
output_dir = start_dir / "HW6_notebook_output"
for folder in ("code", "results", "fig_src", "fig"):
    (output_dir / folder).mkdir(parents=True, exist_ok=True)
os.chdir(output_dir / "code")
FIG, SRC = "../fig", "../fig_src"
plt.rcParams.update({"font.size": 9, "figure.dpi": 150,
                     "savefig.bbox": "tight"})
np.set_printoptions(precision=8, linewidth=90)
print("Python", platform.python_version())
for name, package in [("numpy", np), ("scipy", scipy),
                      ("matplotlib", matplotlib), ("sympy", sympy)]:
    print(name, package.__version__)
print("Master seed:", 2522026)


# # Part A. Unified State-Space Framework

# ## A1 Conditional independence and inference targets

# The factorization $p_\theta(z_{0:T},x_{1:T})=\mu_\theta(z_0)\prod_{t=1}^T f_{\theta,t}(z_t\mid z_{t-1})\,g_{\theta,t}(x_t\mid z_t)$ encodes exactly two assumptions:
# 
# (i) **Markov state evolution**: $z_t\perp z_{0:t-2},x_{1:t-1}\mid z_{t-1}$, i.e. the state is a sufficient statistic of the past for the future: $p(z_t\mid z_{0:t-1},x_{1:t-1})=f_{\theta,t}(z_t\mid z_{t-1})$.
# 
# (ii) **Observational independence given the state**: $x_t\perp z_{0:t-1},x_{1:t-1},x_{t+1:T},z_{t+1:T}\mid z_t$ and $p(x_t\mid z_{0:T},x_{-t})=g_{\theta,t}(x_t\mid z_t)$.
# 
# Observations are only *conditionally* independent given the full state sequence. After marginalizing $z$, $p(x_{1:T})=\sum_{z_{0:T}}\mu\prod f\,g$ couples successive observations through the shared hidden state, so $x_{1:T}$ is generally neither independent (as it would be for a mixture of i.i.d. draws) nor first-order Markov: for an HMM, $p(x_{t+1}\mid x_{1:t})=\sum_{i,j}\Pr(z_t=i\mid x_{1:t})a_{ij}b_{j,x_{t+1}}$ depends on the entire history through the filtered mode distribution --- a finite-state HMM's observation process generally has *infinite* memory (e.g. two persistent states with overlapping emissions: the predictive odds keep accumulating evidence over the whole past), so it is typically neither independent nor Markov of any finite order.
# 
# The state-estimation targets and the information each uses:
# 
# | Target         | Definition                                 | Information used                          |
# |:---------------|:-------------------------------------------|:------------------------------------------|
# | Prediction     | $p(z_t\mid x_{1:t-1})$                     | observations strictly before $t$          |
# | Filtering      | $p(z_t\mid x_{1:t})$                       | observations up to and including $t$      |
# | Smoothing      | $p(z_t\mid x_{1:T})$                       | all observations, including future ones   |
# | Joint-path MAP | $\arg\max_{z_{1:T}}p(z_{1:T}\mid x_{1:T})$ | all observations, whole-path objective    |
# | ML learning    | $\arg\max_\theta\log p_\theta(x_{1:T})$    | observations only (states never observed) |

# ## A2 Prediction, correction, and evidence

# **Prediction (Chapman--Kolmogorov)**: summing/integrating the joint over $z_{t-1}$, $p(z_t\mid x_{1:t-1})=\int f_{\theta,t}(z_t\mid z_{t-1})\,p(z_{t-1}\mid x_{1:t-1})\,\mathrm dz_{t-1}$. **Correction (Bayes)**: $p(z_t\mid x_{1:t})=\frac{g_{\theta,t}(x_t\mid z_t)\,p(z_t\mid x_{1:t-1})}{c_t}$, where the normalizer $c_t=p(x_t\mid x_{1:t-1})=\int g_{\theta,t}(x_t\mid z_t)p(z_t\mid x_{1:t-1})\,\mathrm dz_t$ follows from the law of total probability. Chaining the telescoping product $\prod_{t=1}^T c_t=\prod_t p(x_t\mid x_{1:t-1})=p(x_{1:T})$ gives $\log p(x_{1:T})=\sum_{t=1}^T\log c_t$. For a discrete observation $c_t$ is a probability, a number in $[0,1]$. For a continuous observation $c_t$ is the value of a density with respect to Lebesgue measure; densities integrate to one but are not bounded by one (e.g. $\mathcal N(0,0.01)$ has height $\approx 3.99$ at $0$), which is why log-likelihoods of continuous models may be positive and why evidence values across models with different observation representations are not directly comparable.

# ## A3 Exact finite representations and approximations

# **HMM**: the filter $p(z_t\mid x_{1:t})$ is a vector of $K$ numbers (plus a running log-scale); prediction multiplies by $A$ (a stochastic matrix maps the simplex to itself) and correction multiplies entrywise by $b_{\cdot,x_t}$ and renormalizes --- both closed on the simplex, so the representation is exact and finite. **Scalar linear Gaussian**: the filter is Gaussian $\mathcal N(m_t,P_t)$; prediction of a Gaussian under an affine map plus independent Gaussian noise is Gaussian with mean $am_{t-1}$, variance $a^2P_{t-1}+Q$, and correction is a product of two Gaussians (exponential of a quadratic), again Gaussian --- closure under both steps, so $(m_t,P_t)$ is an exact sufficient statistic. **EKF/UKF**: replace the non-Gaussian predicted/filtered density by a Gaussian, propagating only $(m_t,P_t)$ through linearized dynamics (EKF) or sigma-point moment matching (UKF). The family is closed *by construction*, but the true filter is not Gaussian, so the representation is approximate: the correction step itself uses wrong moments. **Particle filter**: represent the filter by weighted samples $\{z_t^{(i)},w_t^{(i)}\}$; both steps are exact in distribution (transition sampling, Bayes weight update) and the only error is Monte Carlo, with variance $O(1/N)$, plus resampling bias control. It can track multimodal or skewed posteriors that no single Gaussian can. For the HMM in Part B, which starts at $z_1$: take $\mu'(z_1)=\sum_{z_0}\mu(z_0)f_1(z_1\mid z_0)$, i.e. fold the first prediction into the initial distribution $\pi_i=\Pr(z_1=i)$; the first correction then directly uses $\pi$.

# # Part B. HMMs: Three Tasks and Algorithms

# ## B1 Evaluation by forward messages

# $p_\theta(z_{1:T},x_{1:T})=\pi_{z_1}b_{z_1x_1}\prod_{t=2}^T a_{z_{t-1}z_t}b_{z_tx_t}$. With $\alpha_t(i)=p_\theta(x_{1:t},z_t=i)$: $\alpha_1(i)=\pi_i b_{ix_1}$, $\alpha_t(j)=\bigl[\sum_i\alpha_{t-1}(i)a_{ij}\bigr]b_{jx_t}$, and $p_\theta(x_{1:T})=\sum_i\alpha_T(i)$. Cost: $O(K^2T)$ time, $O(K)$ memory versus $O(K^TT)$ for enumeration of latent paths (for B6: $2^4=16$ paths vs. 12 message multiplications).
# 
# **Scaled recursion**. Define $f_t(i)=\Pr(z_t=i\mid x_{1:t})$ and $c_t=p_\theta(x_t\mid x_{1:t-1})$. First step: $c_1=\sum_i\pi_ib_{ix_1}$, $f_1(i)=\pi_ib_{ix_1}/c_1$. For $t\ge2$: predict $\bar f_t(j)=\sum_i f_{t-1}(i)a_{ij}$ (a stochastic matrix applied to a probability vector, so it stays normalized), then $c_t=\sum_j\bar f_t(j)b_{jx_t}$ and $f_t(j)=\bar f_t(j)b_{jx_t}/c_t$. The likelihood never appears explicitly; instead $\log p_\theta(x_{1:T})=\sum_{t=1}^T\log c_t$. Each $\alpha_t$ would under/overflow geometrically ($\prod c_t$ scale), but the normalized $f_t$ always sums to one, so repeated normalization keeps every intermediate quantity in $[0,1]$ and only the logarithms of the $c_t$ accumulate. If some $c_t=0$ (impossible observation under structural zeros), the likelihood is exactly zero and the implementation should stop and report $\log p=-\infty$ (or $-\texttt{inf}$ with the failing time index) rather than divide by zero; the log-sum-exp convention returns $-\infty$ only when all summands are $-\infty$, which must be handled explicitly.

# **Executable implementation.** These functions are reused by the later experiments.

# In[2]:


def hmm_forward(pi, A, B, x):
    """Scaled filter f_t(i); returns (f, c) with
    c_t = p(x_t | x_{1:t-1})."""
    pi, A, B = np.asarray(pi, float), np.asarray(A, float), np.asarray(B, float)
    K = len(pi)
    T = len(x)
    alpha = np.zeros((T, K))
    c = np.zeros(T)
    a = pi * B[:, x[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0] if c[0] > 0 else a
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, x[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t] if c[t] > 0 else a
    return alpha, c


# In[3]:


def hmm_loglik(pi, A, B, x):
    _, c = hmm_forward(pi, A, B, x)
    return float(np.sum(np.log(c)))


# ## B2 Forward--backward

# $\beta_T(i)=1$; $\beta_t(i)=\sum_j a_{ij}b_{jx_{t+1}}\beta_{t+1}(j)$. Then $\gamma_t(i)=\frac{\alpha_t(i)\beta_t(i)}{\sum_k\alpha_t(k)\beta_t(k)}$ and $\xi_t(i,j)=\frac{\alpha_t(i)a_{ij}b_{jx_{t+1}}\beta_{t+1}(j)}{p_\theta(x_{1:T})}$, with the same denominator $\sum_{i,j}\alpha_t(i)a_{ij}b_{jx_{t+1}}\beta_{t+1}(j)=p_\theta(x_{1:T})$ for every $t$, which proves both normalize. Identities: $\sum_j\xi_t(i,j)=\frac{\alpha_t(i)\sum_ja_{ij}b_{jx_{t+1}}\beta_{t+1}(j)}{p_\theta(x)}=\frac{\alpha_t(i)\beta_t(i)}{p_\theta(x)}=\gamma_t(i)$ by the backward recursion, and $\sum_i\xi_t(i,j)=\frac{\bigl[\sum_i\alpha_t(i)a_{ij}\bigr]b_{jx_{t+1}}\beta_{t+1}(j)}{p_\theta(x)}=\frac{\alpha_{t+1}(j)\beta_{t+1}(j)}{p_\theta(x)}=\gamma_{t+1}(j)$ by the forward recursion. $f_t$ conditions on $x_{1:t}$ only (causal, used online); $\gamma_t$ conditions on $x_{1:T}$ (offline smoothing), so $\gamma$ is better informed about each individual $z_t$. My implementation uses the Rabiner scaled backward messages $\hat\beta_T(i)=1$, $\hat\beta_t(i)=\sum_ja_{ij}b_{jx_{t+1}}\hat\beta_{t+1}(j)/c_{t+1}$, with $\gamma_t=f_t\odot\hat\beta_t$ already normalized (sums to one exactly) and $\xi_t(i,j)=f_t(i)\,a_{ij}b_{jx_{t+1}}\hat\beta_{t+1}(j)/c_{t+1}$: the same $c_t$ convention as B1, since dividing $\beta$ by the predictive normalizers removes exactly the factors introduced in the forward pass.

# **Executable implementation.** These functions are reused by the later experiments.

# In[4]:


def hmm_scaled_messages(pi, A, B, x):
    """Scaled forward filter f_t(i) = Pr(z_t=i | x_{1:t}), scale c_t, and
    scaled backward messages beta_hat_t normalized so that
    sum_i f_t(i) beta_hat_t(i) = 1 at every t (Rabiner convention)."""
    pi, A, B = np.asarray(pi, float), np.asarray(A, float), np.asarray(B, float)
    K, T = len(pi), len(x)
    f = np.zeros((T, K))
    c = np.zeros(T)
    a = pi * B[:, x[0]]
    c[0] = a.sum()
    f[0] = a / c[0] if c[0] > 0 else a
    for t in range(1, T):
        a = (f[t - 1] @ A) * B[:, x[t]]
        c[t] = a.sum()
        f[t] = a / c[t] if c[t] > 0 else a
    beta = np.zeros((T, K))
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[:, x[t + 1]] * beta[t + 1])) / c[t + 1]
    return f, c, beta


# In[5]:


def hmm_forward_backward(pi, A, B, x):
    """gamma_t(i) = Pr(z_t=i|x_{1:T}), xi_t(i,j) (T-1,K,K)."""
    f, c, beta = hmm_scaled_messages(pi, A, B, x)
    T, K = f.shape
    gamma = f * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = np.zeros((max(T - 1, 0), K, K))
    for t in range(T - 1):
        m = f[t][:, None] * A * (B[:, x[t + 1]] * beta[t + 1])[None, :]
        xi[t] = m / m.sum()
    return gamma, xi, c


# ## B3 Viterbi decoding

# $\delta_1(j)=\pi_jb_{jx_1}$; $\delta_t(j)=\bigl[\max_i\delta_{t-1}(i)a_{ij}\bigr]b_{jx_t}$ with backpointer $\psi_t(j)=\arg\max_i\delta_{t-1}(i)a_{ij}$; terminate with $z_T^\star=\arg\max_j\delta_T(j)$ and backtrack $z_{t-1}^\star=\psi_t(z_t^\star)$. Because $p_\theta(z_{1:T}\mid x_{1:T})=p_\theta(z_{1:T},x_{1:T})/p_\theta(x_{1:T})$ and the denominator is constant in $z_{1:T}$, maximizing the joint density with $x_{1:T}$ fixed maximizes the posterior path probability. The only change relative to the forward recursion is replacing $\sum_i$ by $\max_i$ (and storing argmaxes); in log domain, $\log\delta_t(j)=\max_i[\log\delta_{t-1}(i)+\log a_{ij}]+\log b_{jx_t}$, which avoids products of small numbers. $z^{\mathrm{path}}$ minimizes the whole-path $0$--$1$ loss $\ell(z,\hat z)=\mathbf{1}\{z\ne\hat z\}$: it maximizes the probability of getting every index right, even if some individual indices are likely wrong. $z^{\mathrm{marg}}_t=\arg\max_i\gamma_t(i)$ minimizes the expected number of misclassified time indices $\sum_t\Pr(z_t\ne\hat z_t)$ because the per-time $0$--$1$ risks decouple. The two differ because a marginal-maximizing path can have tiny joint probability: the marginals may be supported on incompatible transitions (for B6 the marginal path $(1,1,2,1)$ uses $a_{21}=0.4$ once --- $2\to1$ at $t=4$ --- although the joint MAP path avoids that transition entirely).

# **Executable implementation.** These functions are reused by the later experiments.

# In[6]:


def hmm_viterbi(pi, A, B, x, log=False):
    """delta_t(j) = max_{z_{1:t-1}} p(z_{1:t-1}, z_t=j, x_{1:t}).
    Returns (path, delta, backpointers). Works in log domain if log=True."""
    pi, A, B = np.asarray(pi, float), np.asarray(A, float), np.asarray(B, float)
    K, T = len(pi), len(x)
    if log:
        lpi, lA, lB = np.log(pi), np.log(A), np.log(B)
        delta = np.zeros((T, K))
        delta[0] = lpi + lB[:, x[0]]
        psi = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            scores = delta[t - 1][:, None] + lA
            psi[t] = scores.argmax(axis=0)
            delta[t] = scores[psi[t], np.arange(K)] + lB[:, x[t]]
    else:
        delta = np.zeros((T, K))
        delta[0] = pi * B[:, x[0]]
        psi = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            scores = delta[t - 1][:, None] * A
            psi[t] = scores.argmax(axis=0)
            delta[t] = scores[psi[t], np.arange(K)] * B[:, x[t]]
    path = [int(delta[T - 1].argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t, path[-1]]))
    return np.array(path[::-1]), delta, psi


# ## B4 Baum--Welch as EM

# With $\gamma,\xi$ computed under $\theta^{\mathrm{old}}$: $$Q(\theta\mid\theta^{\mathrm{old}})=\sum_i\gamma_1(i)\log\pi_i+\sum_{t=1}^{T-1}\sum_{i,j}\xi_t(i,j)\log a_{ij}+\sum_{t=1}^T\sum_{i,k}\gamma_t(i)\mathbf{1}\{x_t=k\}\log b_{ik}.$$ Each parameter block appears in only one term with its own normalization constraint (rows sum to one), so the M-step maximizes blocks separately by constrained optimization. For $\pi$: maximize $\sum_i n_i\log\pi_i+\lambda(1-\sum_i\pi_i)$ with $n_i=\gamma_1(i)$ (or $\sum_{\ell}\gamma_1^{(\ell)}(i)$ over sequences $\ell$); stationarity $n_i/\pi_i=\lambda$ plus the constraint gives $\hat\pi_i=n_i/\sum_j n_j$; the identical argument applies to each row of $A$ with $n_{ij}=\sum_t\xi_t(i,j)$ and of $B$ with $n_{ik}=\sum_t\gamma_t(i)\mathbf{1}\{x_t=k\}$. The updates are expected counts divided by expected total counts (for multiple training sequences, $\hat\pi$ is the average of $\gamma_1$ over sequences): $\pi_i=\gamma_1(i)$, $a_{ij}=\frac{\sum_{t=1}^{T-1}\xi_t(i,j)}{\sum_{t=1}^{T-1}\gamma_t(i)}$, $b_{ik}=\frac{\sum_{t=1}^T\gamma_t(i)\mathbf{1}\{x_t=k\}}{\sum_{t=1}^T\gamma_t(i)}$. The transition denominator sums $\gamma$ only to $T-1$ because transitions out of $z_T$ never occur in the likelihood of a length-$T$ sequence; the emission denominator runs to $T$ because every time step emits one symbol. If a state has zero expected occupancy ($\sum_t\gamma_t(i)=0$), the fraction is $0/0$; the standard convention (used in my code) keeps the previous row, which is one fixed point of the block update and preserves stochasticity. For $n$ independent sequences, expected counts are simply added across sequences (each sequence contributes its own $\gamma^{(s)},\xi^{(s)}$); no $\xi$ crosses a sequence boundary because each sequence restarts from $\pi$ independently --- the model defines no transition between the last state of one sequence and the first of the next.
# 
# **ELBO justification**. For any $q$, $\log p_\theta(x)=\underbrace{\mathrm{E}_q[\log p_\theta(z,x)]-\mathrm{E}_q\log q}_{F(q,\theta)}+\mathrm{KL}(q\,\|\,p_\theta(\cdot\mid x))$, hence $F(q,\theta)\le\log p_\theta(x)$ always, with equality iff $q=p_\theta(\cdot\mid x)$. One EM iteration sets $q^{\mathrm{new}}=p_{\theta^{\mathrm{old}}}(\cdot\mid x)$ (E-step, equality in the bound) and then $\theta^{\mathrm{new}}=\arg\max_\theta F(q^{\mathrm{new}},\theta)=\arg\max Q(\theta\mid\theta^{\mathrm{old}})$ (M-step), so $\log p_{\theta^{\mathrm{new}}}(x)\ge F(q^{\mathrm{new}},\theta^{\mathrm{new}})\ge F(q^{\mathrm{new}},\theta^{\mathrm{old}})=\log p_{\theta^{\mathrm{old}}}(x)$: nondecrease. This guarantees only monotone nondecrease of the likelihood: the limit is a stationary point (which may be a saddle or lie on the boundary in degenerate cases), $F$ is not jointly concave, each M-step conditions on the current $q$, and different starts may converge to different stationary points (observed in F1(d)). Pseudocounts, clipping, and Dirichlet-MAP regularization are patches with the same intent, and their guarantees differ. Dirichlet-MAP ($\lambda\sum_i\log\pi_i$ added to the M-step objective, or equivalently $\lambda$ pseudo-counts under the $\alpha_i=\lambda_i+1$ convention --- pseudo-counts need not be integers) is a proper MAP-EM objective: the monotonicity proof goes through unchanged for the *penalized* surrogate, not the observed-data likelihood. Arbitrary clipping (floor the probabilities, renormalize) is *not* the maximization step of any explicit objective, so no EM-style monotonicity guarantee applies automatically --- neither for the likelihood nor for a penalized surrogate; it needs separate analysis and can destroy monotone convergence.

# **Executable implementation.** These functions are reused by the later experiments.

# In[7]:


def hmm_bw_step(pi, A, B, x):
    """One exact Baum-Welch M-step from E-step statistics of theta_old.
    Returns (pi_new, A_new, B_new, gamma, xi, ll_new_parts)."""
    pi, A, B = np.asarray(pi, float), np.asarray(A, float), np.asarray(B, float)
    gamma, xi, _ = hmm_forward_backward(pi, A, B, x)
    K, M = B.shape
    pi_new = gamma[0].copy()
    A_new = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
    B_new = np.zeros_like(B)
    for k in range(B.shape[1]):
        B_new[:, k] = gamma[np.asarray(x) == k].sum(axis=0) / gamma.sum(axis=0)
    return pi_new, A_new, B_new, gamma, xi


# In[8]:


def hmm_bw_train(seqs, K, M, pi0, A0, B0, max_iter=100, tol=1e-6):
    """Unregularized Baum-Welch over a list of sequences (independent
    restarts of the chain). Stops when (ll_new - ll_old)/max(1,|ll_old|) <
    tol; returns history (loglik per iteration, iteration 0 = init)."""
    pi, A, B = (np.asarray(v, float).copy() for v in (pi0, A0, B0))
    ll = sum(hmm_loglik(pi, A, B, x) for x in seqs)
    hist = [ll]
    n_iter = 0
    for it in range(max_iter):
        g0 = np.zeros(K)
        xi_sum = np.zeros((K, K))
        g_trans = np.zeros(K)   # sum of gamma over t = 1..T-1 (A denominator)
        g_all = np.zeros(K)     # sum of gamma over t = 1..T   (B denominator)
        gk = np.zeros((K, M))
        for x in seqs:
            gamma, xi, _ = hmm_forward_backward(pi, A, B, x)
            g0 += gamma[0]
            xi_sum += xi.sum(axis=0)
            g_trans += gamma[:-1].sum(axis=0)
            g_all += gamma.sum(axis=0)
            xa = np.asarray(x)
            for k in range(M):
                gk[:, k] += gamma[xa == k].sum(axis=0)
        pi = g0 / len(seqs)
        # zero expected occupancy: keep the previous row (unvisited state)
        A = np.where(g_trans[:, None] > 0,
                     xi_sum / np.where(g_trans[:, None] > 0, g_trans[:, None], 1.0), A)
        B = np.where(g_all[:, None] > 0,
                     gk / np.where(g_all[:, None] > 0, g_all[:, None], 1.0), B)
        ll_new = sum(hmm_loglik(pi, A, B, x) for x in seqs)
        hist.append(ll_new)
        n_iter = it + 1
        if ll_new < ll - 1e-8 * max(1.0, abs(ll)):
            raise RuntimeError("EM likelihood decreased: diagnostic failure")
        if (ll_new - ll) / max(1.0, abs(ll)) < tol:
            ll = ll_new
            break
        ll = ll_new
    return pi, A, B, hist, n_iter


# ## B5 Label symmetry

# For a permutation $\sigma$ of $\{1,\dots,K\}$ define $\pi'_{\sigma(i)}=\pi_i$, $a'_{\sigma(i)\sigma(j)}=a_{ij}$, $b'_{\sigma(i)k}=b_{ik}$. Then $p_{\theta'}(z'_{1:T},x)=\pi'_{z'_1}b'_{z'_1x_1}\prod a'_{z'_{t}z'_{t+1}}b'_{z'_{t+1}x_{t+1}}$ equals $p_\theta(z_{1:T},x)$ along the relabeled path $z_t=\sigma^{-1}(z'_t)$: substituting $i=\sigma^{-1}(i')$, $j=\sigma^{-1}(j')$ reindexes every sum in $p_{\theta'}(x)=\sum_{z'}\pi'_{z'_1}\dots$ term by term, so $p_{\theta'}(x)=p_\theta(x)$ for every sequence. Both axes of $A$ must be permuted because $a_{ij}$ carries a source label $i$ and a destination label $j$; only the rows of $B$ are permuted because the emission symbols $k$ are *observed* and have fixed meaning --- permuting columns of $B$ would relabel the data. With known true parameters, one global permutation must be used for all comparisons because the learned model is one object: $\sigma$ is a property of $(\hat\theta,\theta^\star)$, not of each test sequence. Choosing a different permutation per sequence would optimize decoding accuracy against the truth and overstate recovery (my F1 alignment uses $\hat\sigma=\arg\min_\sigma\|B^\star-{}_{\sigma}\hat B\|_F$ once per dataset; decoded states are relabeled by $\sigma^{-1}$).
# 
# **Does likelihood increase imply recovery?** No. The likelihood is a function of observations only; the map $\theta\mapsto p_\theta(x)$ is invariant to label permutations and nearly flat along directions poorly identified by the data (e.g. $\pi$ is informed only by $\gamma_1$, the posterior of a single time index, so with $T=150$ its estimate fluctuates by ${\approx}0.1$ in F1(c) while the likelihood is within $0.004$ of the oracle). Parameter recovery additionally requires identifiability up to labels, enough data for the Fisher information to concentrate, and the true model in the search class; state recovery is additionally limited by the decodable information content --- overlapping emissions ($\max_k b_{ik}\approx0.7$) bound achievable decoding accuracy away from $1$, with temporal dependence supplying the remaining information (the oracle reaches $\approx0.92$ in F1). EM improves the observation likelihood monotonically, but that is a different objective from $\|\hat A-A^\star\|$ or decoding accuracy.

# **Executable implementation.** These functions are reused by the later experiments.

# In[9]:


def hmm_best_permutation(B_learn, B_true):
    """Global label permutation minimizing ||B_perm - B_true||_F (rows of B
    relabelled). Returns perm with true_label -> learned_label."""
    from itertools import permutations
    best, bp = np.inf, None
    for p in permutations(range(B_learn.shape[0])):
        d = np.linalg.norm(B_learn[list(p)] - B_true, 'fro')
        if d < best:
            best, bp = d, list(p)
    return bp


# ## B6 Complete numerical case

# Exact fractions were obtained with Python's `Fraction` arithmetic and cross-checked in floating point (agreement to $10^{-16}$).
# 
# **1. Messages and marginals.** Forward messages (unscaled): $\alpha_1=(0.3,0.04)$, $\alpha_2=(0.0904,0.0342)$, $\alpha_3=(0.007696,0.028584)$, $\alpha_4=(0.00672832,0.00583776)$. Predictive normalizers $c_1=0.34$, $c_2=623/1700=0.366471$, $c_3=907/3115=0.291172$, $c_4=39269/113375=0.346364$. Evidence $L=\prod c_t=39269/3125000=0.01256608$ **(matches the checkpoint)**, $\log L=-4.37675$. Backward messages $\beta_t(i)$ and filtered/marginal posteriors:
# 
# | $t$ | $x_t$ | $\alpha_t(1)$ | $\alpha_t(2)$ | $\beta_t(1)$ | $\beta_t(2)$ | $f_t(1)$ | $\gamma_t(1)$ |
# |:---:|:-----:|:-------------:|:-------------:|:------------:|:------------:|:--------:|:-------------:|
# |  1  |   1   |      0.3      |     0.04      |   0.036736   |   0.038632   | 0.882353 |   0.877028    |
# |  2  |   2   |    0.0904     |    0.0342     |   0.087100   |   0.137200   | 0.725522 |   0.626595    |
# |  3  |   3   |   0.007696    |   0.028584    |   0.370000   |   0.340000   | 0.212128 |   0.226604    |
# |  4  |   2   |  0.00672832   |  0.00583776   |      1       |      1       | 0.535435 |   0.535435    |
# 
# (The $f_t=\gamma_t$ coincidence holds only at $t=T$; in general $\gamma_t(i)\propto\alpha_t(i)\beta_t(i)$.) $\gamma_t(2)=1-\gamma_t(1)$. Pairwise posteriors: $\xi_1=\begin{pmatrix}0.582234&0.294794\\0.044361&0.078612\end{pmatrix}$, $\xi_2=\begin{pmatrix}0.186324&0.440271\\0.040280&0.333125\end{pmatrix}$, $\xi_3=\begin{pmatrix}0.171484&0.055120\\0.363951&0.409445\end{pmatrix}$. Identity checks: $\sum_j\xi_t(i,j)=\gamma_t(i)$ and $\sum_i\xi_t(i,j)=\gamma_{t+1}(j)$ hold exactly in fractions (e.g. $\xi_1(1,\cdot)$ sums to $0.877028=\gamma_1(1)$).
# 
# **2. Decoding.** Viterbi messages $\delta_1=(0.3,0.04)$, $\delta_2=(0.084,0.027)$, $\delta_3=(0.00588,0.01512)$, $\delta_4=(0.0024192,0.0027216)$ with backpointers $\psi_2=(1,1)$, $\psi_3=(1,1)$, $\psi_4=(2,2)$, giving joint MAP path $\boxed{(1,1,2,2)}$ with $p(z,x)=0.0027216$. The timewise marginal path is $(1,1,2,1)$ with joint probability $0.0024192$: choosing $z_4=1$ maximizes $\gamma_4(1)=0.535$ individually but uses the weak transition $a_{21}=0.4$ from $z_3=2$, while the second-best marginal ($\gamma_4(2)=0.465$) rides the strong self-transition $a_{22}=0.6$. The two decoders optimize different losses (whole-path $0$--$1$ vs. per-time misclassification count) --- not an algorithmic contradiction.
# 
# **3. One EM step.** Using the $\gamma,\xi$ above (all computed under $\theta^{\mathrm{old}}$, no partial recomputation): $\pi^{\mathrm{new}}=\gamma_1=(0.877028,0.122972)$, $A^{\mathrm{new}}=\begin{pmatrix}0.543306&0.456694\\0.353285&0.646715\end{pmatrix}$, $B^{\mathrm{new}}=\begin{pmatrix}0.387096&0.512888&0.100017\\0.070904&0.483164&0.445932\end{pmatrix}$. All rows sum to one exactly (numerical residual $<10^{-15}$). Updated evidence $L^{\mathrm{new}}=0.0247022>{0.01256608}=L^{\mathrm{old}}$ --- monotonicity confirmed for this step ($\log L$ increases by $0.675$).
# 
# **4. Enumeration.** Summing/maximizing $\pi_{z_1}b_{z_1x_1}\prod a_{z_{t-1}z_t}b_{z_tx_t}$ over all $2^4=16$ paths reproduces: evidence $0.01256608$; joint MAP path $(1,1,2,2)$ with joint $0.0027216$; marginals $\gamma_t$ by path-sums; $\xi_t$ by two-index path sums. Largest discrepancy across all cross-checked quantities: $1.1\times10^{-16}$ (floating point round-off only).

# In[10]:


from fractions import Fraction
from itertools import product

pi_b6 = np.array([0.6, 0.4])
A_b6 = np.array([[0.7, 0.3], [0.4, 0.6]])
B_b6 = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
x_b6 = np.array([0, 1, 2, 1])  # zero-based symbols
f, c, bhat = hmm_scaled_messages(pi_b6, A_b6, B_b6, x_b6)
gamma, xi, _ = hmm_forward_backward(pi_b6, A_b6, B_b6, x_b6)
path, delta, psi = hmm_viterbi(pi_b6, A_b6, B_b6, x_b6)
alpha = f * np.cumprod(c)[:, None]
beta = bhat * np.array([np.prod(c[t+1:]) for t in range(4)])[:, None]
print("Unscaled alpha:\n", alpha)
print("Unscaled beta:\n", beta)
print("Predictive normalizers:", c)
print("Filtering posteriors:\n", f)
print("Smoothing posteriors:\n", gamma)
print("Pairwise posteriors:\n", xi)
print("Viterbi delta:\n", delta)
print("Backpointers (times 2..4, one-based):\n", psi[1:] + 1)
print("Joint MAP:", path + 1, "Marginal MAP:", gamma.argmax(1) + 1)

# Enumerate every path independently, using exact rational arithmetic.
fr = lambda value: Fraction(str(value))
weights = {}
for z in product(range(2), repeat=4):
    w = fr(pi_b6[z[0]]) * fr(B_b6[z[0], x_b6[0]])
    for t in range(1, 4):
        w *= fr(A_b6[z[t-1], z[t]]) * fr(B_b6[z[t], x_b6[t]])
    weights[z] = w
evidence = sum(weights.values())
ge = np.array([[float(sum(w for z, w in weights.items() if z[t] == i) / evidence)
                for i in range(2)] for t in range(4)])
xe = np.array([[[float(sum(w for z, w in weights.items()
                          if z[t] == i and z[t+1] == j) / evidence)
                 for j in range(2)] for i in range(2)] for t in range(3)])
largest = max(abs(float(evidence) - np.prod(c)),
              np.max(abs(ge - gamma)), np.max(abs(xe - xi)))
assert np.allclose(xi.sum(2), gamma[:-1])
assert np.allclose(xi.sum(1), gamma[1:])
assert tuple(path) == max(weights, key=weights.get)
assert largest < 1e-14
print("Exact evidence:", evidence, "=", float(evidence))
print("Largest enumeration discrepancy:", largest)
pn, an, bn, _, _ = hmm_bw_step(pi_b6, A_b6, B_b6, x_b6)
print("New pi:", pn, "\nNew A:\n", an, "\nNew B:\n", bn)
new_evidence = np.exp(hmm_loglik(pn, an, bn, x_b6))
assert new_evidence >= float(evidence)
print("Evidence after one EM step:", new_evidence)


# # Part C. Optimal Scalar Estimation

# ## C1 MMSE and Pythagoras

# \(a\) With $\mu(x)=\mathrm{E}[z\mid x]$, write $z-g(x)=(z-\mu(x))+(\mu(x)-g(x))$; the second bracket is a function of $x$, hence constant given $x$, so $\mathrm{E}[(z-g)^2\mid x]=\mathrm{E}[(z-\mu)^2\mid x]+(\mu-g)^2+2(\mu-g)\underbrace{\mathrm{E}[z-\mu\mid x]}_{=0}=\mathrm{Var}(z\mid x)+(\mu(x)-g(x))^2$. Taking expectations, $R(g)=\mathrm{E}\mathrm{Var}(z\mid x)+\mathrm{E}(\mu-g)^2\ge\mathrm{E}\mathrm{Var}(z\mid x)=R(\mu)$ with equality iff $\mu=g$ a.s.; any estimator differing from $\mu$ on a set of positive $x$-probability incurs strictly larger risk, which is uniqueness up to null events.
# 
# \(b\) For square-integrable $f$, $\mathrm{E}[(z-\mu(x))f(x)]=\mathrm{E}[\,\mathrm{E}[(z-\mu)\mid x]f(x)\,]=\mathrm{E}[0\cdot f]=0$ by conditioning on $x$. This is orthogonality to *every* function of the observation --- infinitely many directions --- whereas orthogonality to $1$ and $x$ alone is only two linear conditions, satisfied by any estimator with correctly matched first and mixed moments (see C3(b) for a counterexample where this does not give MMSE).
# 
# \(c\) Expanding as in (a) without conditioning: $R(g)=\mathrm{E}(z-\mu)^2+\mathrm{E}(\mu-g)^2$, since $\mathrm{E}[(z-\mu)(\mu-g)]=0$ by (b) with $f=\mu-g$. In Hilbert-space terms, $z$ is the vector, $\mu=P_{\mathcal V}z$ its projection onto $\mathcal V=\{$all square-integrable functions of $x\}$ (an information set), and $z-\mu$ the residual, orthogonal to $\mathcal V$. The decomposition $R(g)=R(\mu)+\|\mu-g\|^2$ is the Pythagorean theorem. With information $x_{1:t}$ and scalar target $z$, the same argument goes through verbatim with $\mu_t=\mathrm{E}[z\mid x_{1:t}]$ and $\mathcal V_t=L^2(\sigma(x_{1:t}))$: MMSE filtering is projection onto the filtration.

# ## C2 Affine LLSE

# \(a\) Minimize $J(\alpha,\beta)=\mathrm{E}(z-\alpha-\beta x)^2$. First-order conditions (normal equations): $\mathrm{E}[z]-\alpha-\beta\mathrm{E}[x]=0$ and $\mathrm{E}[(z-\alpha-\beta x)x]=0$. Writing $\bar z,\bar x$ for means, the first gives $\alpha=\bar z-\beta\bar x$; substituting into the second gives $\mathrm{Cov}(z,x)-\beta\mathrm{Var}(x)=0$, so $\beta^\star=\frac{\mathrm{Cov}(z,x)}{\mathrm{Var}(x)}$, $\alpha^\star=\bar z-\beta^\star\bar x$.
# 
# \(b\) Centering: $g^\star(x)=\bar z+\beta^\star(x-\bar x)$. Minimum risk $R_{\mathrm{aff}}=\mathrm{Var}(z)-\frac{\mathrm{Cov}(z,x)^2}{\mathrm{Var}(x)}$. Residual $r=z-g^\star(x)$ satisfies $\mathrm{E}r=\bar z-\alpha-\beta\bar x=0$, $\mathrm{E}[rx]=\mathrm{E}[zx]-\alpha\mathrm{E}x-\beta\mathrm{E}[x^2]=0$ by the normal equations: orthogonal to both $1$ and $x$. $\beta^\star$ is the coefficient of the projection of the centered $z-\bar z$ onto the one-dimensional space spanned by centered $x-\bar x$. If $\mathrm{Var}(x)=0$, $x$ is a.s. constant, carries no information beyond its mean; the normal equations force $\beta$ unidentified (only $\alpha=\bar z-\beta\bar x$ determined) and the optimal affine estimator degenerates to $\hat z=\bar z$.
# 
# \(c\) *LLSE $=$ MMSE iff $\mathrm{E}[z\mid x]$ is a.s. an affine function of $x$*. Sufficiency is immediate; necessity: MMSE uniqueness (C1a) forces $g^\star(x)=\mu(x)$ a.s. A moment-correct affine residual (orthogonal to $1$ and $x$) does *not* establish this: it only checks two moments, whereas $\mu$ must match the full conditional. C3(b) gives a case where the affine residual is orthogonal, yet $\mu(x)$ is nonlinear (in fact non-monotone) in $x$.

# ## C3 Gaussian exactness and a counterexample

# \(a\) For jointly Gaussian $(z,x)$ with $\mathrm{Var}(x)>0$: $\mathrm{E}[z\mid x]=\bar z+\frac{\mathrm{Cov}(z,x)}{\mathrm{Var}(x)}(x-\bar x)$, $\mathrm{Var}(z\mid x)=\mathrm{Var}(z)-\frac{\mathrm{Cov}(z,x)^2}{\mathrm{Var}(x)}$. The conditional mean is exactly affine, so by C2(c) LLSE $=$ MMSE; the conditional variance does not involve the realized $x$ because Gaussian conditioning shifts only the mean (the quadratic coefficient of the exponent is fixed by $\mathrm{Var}(x)$). Joint Gaussianity is sufficient, not necessary: any law with an affine conditional mean and $x$-free conditional variance (e.g. $z=bx+\varepsilon$ with $x$ arbitrary, $\varepsilon$ independent, mean-zero, non-Gaussian) has LLSE $=$ MMSE. (b) Outcomes $(z,v,x)$: $(-1,-2,-3),(-1,2,1),(1,-2,-1),(1,2,3)$, each probability $1/4$. $\mathrm{E}[zx]=\tfrac14((-1)(-3)+(-1)(1)+(1)(-1)+(1)(3))=\tfrac{3-1-1+3}{4}=1$, $\mathrm{E}[x^2]=\tfrac14(9+1+1+9)=5$, $\mathrm{Cov}(z,x)=\mathrm{E}[zx]-0=1$, so $\beta_{\mathrm{LLSE}=\mathrm{Cov}/\mathrm{Var}}=1/5$ and $\alpha=\mathrm{E}z-\beta\mathrm{E}x=0$: $\hat z_{\mathrm{LLSE}}=x/5$, risk $R_L=\mathrm{Var}(z)-\beta^2\mathrm{Var}(x)=1-\tfrac15=\tfrac45=0.8$. Conditional means: $\mu(-3)=-1$, $\mu(-1)=+1$, $\mu(1)=-1$, $\mu(3)=+1$, and MMSE risk $R_M=\mathrm{E}[(z-\mu)^2]=0$: every $x$ value occurs with exactly one $z$, so the realized $x$ determines $z$ exactly (note all outcomes have $|z|=1$, so it is the value of $x$, not $|z|$, that identifies the sign pattern). In my F2(d) enumeration: $\beta=0.2$, $R_L=0.8$, $R_M=0$; the affine residual $z-x/5$ satisfies $\mathrm{E}[(z-x/5)\cdot1]=0$ and $\mathrm{E}[(z-x/5)x]=0$, so it is orthogonal to $1$ and $x$, yet $\mu(x)$ is a highly nonlinear (two-point flip) function. The estimator is moment-correct but discards the shape of $\mathrm{E}[z\mid x]$; no Monte Carlo repetition shrinks this *structural* gap --- it is a property of the affine class, not sampling noise.

# In[11]:


outcomes_c3 = np.array([[-1, -2, -3], [-1, 2, 1],
                        [1, -2, -1], [1, 2, 3]], dtype=float)
z_c3, v_c3, x_c3 = outcomes_c3.T
beta_c3 = np.mean(z_c3 * x_c3) / np.mean(x_c3 ** 2)
conditional = {x: np.mean(z_c3[x_c3 == x]) for x in np.unique(x_c3)}
mmse_c3 = np.array([conditional[x] for x in x_c3])
affine_c3 = beta_c3 * x_c3
print("Cov(z,x) =", np.mean(z_c3 * x_c3), "Var(x) =", np.mean(x_c3 ** 2))
print("LLSE slope =", beta_c3, "conditional means =", conditional)
print("LLSE risk =", np.mean((z_c3-affine_c3)**2))
print("MMSE risk =", np.mean((z_c3-mmse_c3)**2))
print("Residual moments against 1,x,x^3:",
      [np.mean((z_c3-affine_c3)*x_c3**k) for k in [0, 1, 3]])


# ## C4 Two sensors, one static state

# \(a\) Posterior $\propto\exp\{-\tfrac12[z^2+\tfrac{(1-z)^2}{1}+\tfrac{(-1-z)^2}{4}]\}$. Completing the square: precision $\Lambda=1+1+\tfrac14=2.25$, so $P=1/2.25=4/9$; precision-weighted mean $\Lambda m=0+\tfrac{1}{1}\cdot1+\tfrac{1}{4}\cdot(-1)=0.75$, so $m=0.75/2.25=1/3$. Posterior $\mathcal N(1/3,4/9)$: precisions add, and the mean is the precision-weighted average of the prior mean ($0$, weight $1$) and the observations ($1$ with weight $1$, $-1$ with weight $1/4$). (b) Sensor 1 first: $\mathcal N(0,1)$ then observe $x_1=1$ with $R_1=1$: precision $1+1=2$, mean $=\tfrac12(0+1)=1/2$, i.e. $\mathcal N(1/2,1/2)$. Then sensor 2 with $R_2=4$, treating the intermediate posterior as the new prior: precision $=2+\tfrac14=2.25$, mean $=\tfrac{2\cdot1/2+0.25\cdot(-1)}{2.25}=\tfrac{0.75}{2.25}=1/3$, variance $4/9$. Reverse order: sensor 2 first gives precision $1+\tfrac14=1.25$, mean $\tfrac{0.25(-1)}{1.25}=-1/5$, variance $4/5$; then sensor 1: precision $1.25+1=2.25$, mean $\tfrac{1.25(-0.2)+1(1)}{2.25}=1/3$. Identical results. The independence needed is $v_1\perp v_2\perp z$ so that the two likelihood factors multiply; no process-noise variance is added between the updates because the state is *unchanged* between sensors --- there is no transition $f(z_t\mid z_{t-1})$ to convolve with (contrast Part D, where prediction adds $Q$).

# In[12]:


def sensor_update(mean, variance, observation, noise_variance):
    precision = 1 / variance + 1 / noise_variance
    return ((mean / variance + observation / noise_variance) / precision,
            1 / precision)

sensor1 = sensor_update(0, 1, 1, 1)
order12 = sensor_update(*sensor1, -1, 4)
sensor2 = sensor_update(0, 1, -1, 4)
order21 = sensor_update(*sensor2, 1, 1)
assert np.allclose(order12, order21)
print("Sensor 1 first:", sensor1, "then sensor 2:", order12)
print("Sensor 2 first:", sensor2, "then sensor 1:", order21)


# # Part D. Scalar Kalman Filtering: Three Viewpoints

# ## D1 Recursive LLSE and orthogonal innovations

# \(a\) Since $z_t=az_{t-1}+w_t$ with $w_t\perp V_{t-1}$ (noises independent of the past) and $m_{t-1}$ is the projection of $z_{t-1}$ onto $V_{t-1}$, linearity of projection gives $m_t^-=a\,m_{t-1}$, and the prediction error $z_t-m_t^-=a(z_{t-1}-m_{t-1})+w_t$ has variance $P_t^-=a^2P_{t-1}+Q$ (the two terms are orthogonal). The innovation $e_t=x_t-hm_t^-=(h(z_t-m_t^-)+v_t)$ lies in $V_t$ and is orthogonal to $V_{t-1}$: for any $u\in V_{t-1}$, $\mathrm{E}[e_tu]=h\,\mathrm{E}[(z_t-m_t^-)u]+\mathrm{E}[v_tu]=0$ since the projection residual is orthogonal to $V_{t-1}$ and $v_t$ is independent noise. Its variance is $S_t=h^2P_t^-+R$ and $\mathrm{Cov}(e_t,z_t-m_t^-)=hP_t^-$. (b) By the Gram--Schmidt/orthogonal decomposition $V_t=V_{t-1}\oplus\mathrm{span}\{e_t\}$ (the innovation is the new direction in $x_t$ not already in the past), the projection of $z_t$ is $m_t=m_t^-+K_te_t$ with $K_t$ chosen so the residual is orthogonal to $e_t$: $0=\mathrm{E}[(z_t-m_t)e_t]=\mathrm{Cov}(z_t-m_t^-,e_t)-K_tS_t=hP_t^--K_tS_t\Rightarrow K_t=\frac{P_t^-h}{S_t}$. Because $m_t$ is the orthogonal projection onto all of $V_t$, it is by construction the best affine (LLSE) estimate given the *entire* history $x_{1:t}$ --- no Gaussianity was used anywhere, only second moments and the orthogonality characterization of projections. (c) For arbitrary deterministic $K$, $z_t-m_t^--Ke_t=(z_t-m_t^-)-K[h(z_t-m_t^-)+v_t]$, and the two bracketed terms are uncorrelated ($v_t$ independent): $P_t(K)=(1-Kh)^2P_t^-+K^2R$ (Joseph form; manifestly a sum of nonnegative terms when $0\le Kh\le1$). Expanding around $K_t^\star=P_t^-h/S_t$ and using $S_t=h^2P_t^-+R$: $P_t(K)=P_t(K_t^\star)+S_t(K-K_t^\star)^2$, read off by collecting $K^2$ and $K$ coefficients ($[h^2P^-+R]K^2-2hP^-K+\dots$). The optimal update simplifies to $P_t=(1-K_t^\star h)P_t^-$; the excess risk $S_t(K-K_t^\star)^2$ is the price of using a suboptimal gain, quadratically in the gain error with curvature equal to the innovation variance. (d) $V_{t-1}$ is a *linear subspace* of $L^2$ (finite-variance affine functions of $x_{1:t-1}$), not a $\sigma$-algebra, so the argument goes through orthogonality rather than conditional expectation: $e_t\perp V_{t-1}$ (D1c) and $e_s\in V_{t-1}$ for $s<t$ (each past innovation is an affine function of the data it was built from), hence directly $\mathrm{E}[e_se_t]=0$: innovations are a white (uncorrelated) sequence. Without Gaussianity they need not be *independent* --- uncorrelatedness does not imply independence for non-Gaussian variables (e.g. $e$ and $e^2-1$ for a centered unit-variance $e$ with $\mathrm{E}e^3=0$, such as any symmetric distribution). The $P_t$ from this derivation is the *unconditional* error variance of the affine estimator, $\mathrm{E}[(z_t-m_t)^2]$, a deterministic number; $\mathrm{Var}(z_t\mid x_{1:t})$ is a conditional variance, a function of the data in general. Gaussianity (D2) is a *sufficient* condition for the two to coincide (and both be deterministic), not a necessary one --- exactly the C3 distinction: affine-optimality holds generally, distributional statements do not.

# **Executable implementation.** These functions are reused by the later experiments.

# In[13]:


def kf_run(a, h, Q, R, m0, P0, x, missing=None):
    """Scalar KF. missing: boolean array (True = hidden observation ->
    prediction-only step). Returns dict of arrays; Joseph-form update."""
    T = len(x)
    missing = np.zeros(T, bool) if missing is None else np.asarray(missing, bool)
    m = np.zeros(T); P = np.zeros(T); mp = np.zeros(T); Pp = np.zeros(T)
    e = np.full(T, np.nan); S = np.full(T, np.nan); K = np.full(T, np.nan)
    m_prev, P_prev = m0, P0          # (m0, P0) is the prior of z_0
    for t in range(T):
        mp[t] = a * m_prev
        Pp[t] = a * a * P_prev + Q
        if missing[t]:
            m[t], P[t] = mp[t], Pp[t]
            m_prev, P_prev = m[t], P[t]
            continue
        et = x[t] - h * mp[t]
        St = h * h * Pp[t] + R
        Kt = Pp[t] * h / St
        m[t] = mp[t] + Kt * et
        P[t] = (1 - Kt * h) ** 2 * Pp[t] + Kt ** 2 * R   # Joseph
        e[t], S[t], K[t] = et, St, Kt
        m_prev, P_prev = m[t], P[t]
    return dict(m=m, P=P, mp=mp, Pp=Pp, e=e, S=S, K=K,
                logc=np.where(missing, 0.0,
                              -0.5 * (np.log(2 * np.pi * S)
                                      + (np.where(missing, 0.0, x) - 0)**2 / S)
                              ) if False else
                np.array([0.0 if missing[t] else
                          -0.5 * (np.log(2 * np.pi * S[t]) + e[t]**2 / S[t])
                          for t in range(T)]))


# ## D2 Gaussian prediction, Bayes, and evidence

# \(a\) $p(z_t\mid x_{1:t-1})=\int\mathcal N(z_t;az_{t-1},Q)\,\mathcal N(z_{t-1};m_{t-1},P_{t-1})\,\mathrm dz_{t-1}=\mathcal N(m_t^-,P_t^-)$ with $m_t^-=am_{t-1}$, $P_t^-=a^2P_{t-1}+Q$: means compose linearly, and variances add by orthogonality of the two uncertainty sources --- propagated initial uncertainty $a^2P_{t-1}$ and fresh process noise $Q$. For $Q=0$ the map $z\mapsto az$ is deterministic, so prediction just squeezes/stretches the prior: $\mathcal N(am_{t-1},a^2P_{t-1})$, adding no uncertainty. (b) The product of exponentials gives a quadratic form in $z$ with precision $\frac{1}{P_t^-}+\frac{h^2}{R}$ and precision-weighted mean $\frac{m_t^-}{P_t^-}+\frac{hx_t}{R}$; inverting, $P_t=\Bigl(\frac1{P_t^-}+\frac{h^2}R\Bigr)^{-1}=\frac{P_t^-R}{P_t^-h^2+R}=(1-K_th)P_t^-,\quad
# m_t=P_t\Bigl(\frac{m_t^-}{P_t^-}+\frac{hx_t}{R}\Bigr)$. Substituting $K_t=P_t^-h/S_t$ reproduces $m_t=m_t^-+K_t(x_t-hm_t^-)$ exactly (innovation form $=$ precision form; verified numerically to $\sim10^{-11}$ in F2). For $h=1$: $m_t=m_t^-+K_t(x_t-m_t^-)$ with $K_t=P_t^-/(P_t^-+R)\in(0,1)$, a convex combination of prediction and observation, weight shifting toward the observation when the predictive variance is large relative to $R$. (c) Under the Gaussian assumptions, $p(z_t\mid x_{1:t})$ *is* $\mathcal N(m_t,P_t)$, and for squared error the MMSE estimator among all measurable functions of the data is the conditional mean (C1) --- here exactly $m_t$; this upgrades D1's affine-optimality to unrestricted optimality. $P_t$ is deterministic because it is computed from $(P_0,Q,R)$ alone through the Riccati recursion --- none of the updates involve the realized $x_t$. A smaller *conditional* variance is a statement about the expected squared error averaged over data; a particular realized update can move $m_t$ away from the true $z_t$ (e.g. a large noise realization $v_t$), increasing the realized squared error even as $P_t$ falls --- variance is an ex-ante property, error is ex-post. (d) $p(x_t\mid x_{1:t-1})=\int\mathcal N(x_t;hz,R)\,\mathcal N(z;m_t^-,P_t^-)\,\mathrm dz=\mathcal N(x_t;\,hm_t^-,S_t)$ with $S_t=h^2P_t^-+R$; its log density is $-\tfrac12\log(2\pi S_t)-\tfrac{e_t^2}{2S_t}$. By A2, $p(x_{1:T})=\prod_tc_t$ with $c_t$ exactly this predictive density evaluated at $x_t$ --- for continuous observations a density value, possibly exceeding one (A2). If observation $t$ is missing, no Bayes correction applies: the filter step degenerates to the prediction, $m_t=m_t^-$, $P_t=P_t^-$, and the likelihood increment $\log c_t$ is omitted (there is no observation to score).

# ## D3 Exact scalar Gaussian variational update

# \(a\) With $q=\mathcal N(m,s^2)$, $\mu^-=m_t^-$, $C=P_t^-$ (constants are kept below; only the *optimization* treats them as fixed): $$\begin{aligned}
# L_t&=\mathrm{E}_q\log\mathcal N(x_t;hz,R)-\mathrm{KL}(q\,\|\,\mathcal N(\mu^-,C))\\
# &=\underbrace{-\tfrac12\log(2\pi R)-\tfrac{1}{2R}\bigl[(x_t-hm)^2+h^2s^2\bigr]}_{\text{log-likelihood}}
# -\underbrace{\tfrac12\Bigl[\log\tfrac{C}{s^2}+\tfrac{s^2+(m-\mu^-)^2}{C}-1\Bigr]}_{\mathrm{KL}}.
# \end{aligned}$$ Contributions: the **residual** $(x_t-hm)^2/2R$ pulls $m$ toward the observation; the **variance term** $h^2s^2/2R$ penalizes spread that the likelihood cannot support; the **prior-deviation** $(m-\mu^-)^2/2C$ anchors $m$ to the prediction; the **entropy** $-\tfrac12\log(C/s^2)+\dots$ (equivalently $+\tfrac12\log s^2$ up to constants) rewards spread. (b) With $\eta=\log s^2$ (so $s^2=e^\eta$, $s^2>0$ automatic): $\partial L/\partial m=\frac{h(x_t-hm)}{R}-\frac{m-\mu^-}{C}=0$, Carrying the KL derivative and the likelihood derivative $-\tfrac{h^2e^\eta}{2R}$: $\frac{\partial L}{\partial\eta}=\tfrac12\Bigl(1-\frac{e^\eta}{C}\Bigr)-\frac{h^2e^\eta}{2R}$. Setting both to zero: the first gives $m^\star\bigl(\tfrac{h^2}R+\tfrac1C\bigr)=\tfrac{hx_t}R+\tfrac{\mu^-}C$, i.e. the precision-weighted mean; the second gives $e^{\eta^\star}=s^{2\star}=\bigl(\tfrac1C+\tfrac{h^2}R\bigr)^{-1}$: both equal the D2/D1 posterior moments. The objective is strictly concave in $(m,\eta)$ ($\partial^2L/\partial\eta^2=-\tfrac{e^\eta}2\bigl(\tfrac1C+\tfrac{h^2}R\bigr)<0$, the $m$ block quadratic negative-definite), so the stationary point is the unique global maximizer. My F2(a) BFGS runs recover it: worst parameter error $\approx2.4\times10^{-9}$ and gradient residual $\approx3.9\times10^{-9}$ across $Q\in\{0,0.25\}$, $t\in\{1,2,5,20,60,100\}$ (numerical-optimizer accuracy, far below the $10^{-6}$ requirement); the stationary-equation full VI *filter* matches the KF to $\approx5.6\times10^{-16}$, machine precision --- see F2(a) for both. (c) Since $p(z_t\mid x_{1:t})=\frac{p(x_t,z_t\mid x_{1:t-1})}{p(x_t\mid x_{1:t-1})}=\frac{\mathcal N(x_t;hz_t,R)\,\mathcal N(z_t;\mu^-,C)}{p(x_t\mid x_{1:t-1})}$, taking $\log$, expectation under $q$, and rearranging: $$\begin{aligned}
# \log p(x_t\mid x_{1:t-1})
# &=\mathrm{E}_q\bigl[\log p(x_t,z_t\mid x_{1:t-1})\bigr]-\mathrm{E}_q\bigl[\log p(z_t\mid x_{1:t})\bigr]\\
# &=\underbrace{\mathrm{E}_q[\log p(x_t\mid z_t)]+\mathrm{E}_q[\log p^-(z_t)]-\mathrm{E}_q[\log q]}_{L_t(q)}
# +\mathrm{KL}\bigl(q\,\bigl\|\,p(z_t\mid x_{1:t})\bigr),
# \end{aligned}$$ where $p^-(z_t)=\mathcal N(z_t;\mu^-,C)$ is the predictive prior; expanding the KL term's $\log p(z_t|x_{1:t})$ with the same joint decomposition gives exactly the extra $-\mathrm{E}_q[\log p^-(z_t)]$ and $+\log p(x_t|x_{1:t-1})$ pieces that make the identity close. Hence $\log p(x_t\mid x_{1:t-1})-L_t(q)=\mathrm{KL}(q\,\|\,p(z_t\mid x_{1:t}))\ge0$, with equality iff $q$ *is* the exact posterior. A variational *formulation* introduces no approximation when the family contains the exact posterior --- here the model is conjugate and the posterior is Gaussian, so maximizing the ELBO over all Gaussians returns the truth. Approximation begins only when the family or the predictive density is restricted (E-part, D3(e)). (d) A point-estimate objective, e.g. $J(m)=(x_t-hm)^2$ or MAP $\arg\max_zp(z\mid x_{1:t})$, has no variance output at all; optimizing $q$ yields both a location and an uncertainty. The term preventing collapse to $s^2\to0$ is the **entropy/KL prior term**: as $s^2\to0$, $\mathrm{KL}\to\infty$ through $\log(C/s^2)$ (while the likelihood term $\to$ its point value); the optimum balances the likelihood's variance penalty $h^2s^2/2R$ (linear in $s^2$) against the log-barrier. The mean alone is not the posterior: two distributions with the same mean can have very different variances and shapes (E4's bimodal posterior has mean $0$ but variance $1.246>1$); uncertainty quantification, coverage, and downstream decisions all depend on the second moment and shape. (e) If an approximate $\tilde p^-=\mathcal N(\tilde\mu,\tilde C)$ replaces the exact predictive density, unrestricted Gaussian optimization over $q$ returns exactly $\mathcal N(\tilde m,\tilde P)$, the Bayes rule update of $\tilde p^-$ with the true likelihood --- the *local* posterior given the surrogate prior. Its ELBO lower-bounds $\log\tilde p(x_t)$, the log of the surrogate normalizer $\tilde p(x_t)=\int\mathcal N(x_t;hz,R)\tilde p^-(z)\mathrm dz$ (and says nothing about the model's true log evidence). Thus each step is exact VI but the *sequential composition* is approximate: errors made in earlier approximations propagate through the next prediction. This is close to, but not exactly, the structure of EKF/UKF (Part E): both compose an approximate prior with an approximate Gaussian observation update, but the two differ in the second half --- the EKF linearizes the observation $h$ at the predicted mean (an affine surrogate likelihood), while the UKF performs an exact Gaussian regression of $z$ on $x$ through the sigma-point joint moments (a jointly Gaussian surrogate of $(z_t,x_t)$). No amount of local exactness recovers the true filtering distribution when it is non-Gaussian.

# **Executable implementation.** These functions are reused by the later experiments.

# In[14]:


def vi_update(m_, P_, h, R, xt):
    """Exact scalar Gaussian VI / stationary solution of the ELBO with exact
    predictive N(m_, P_): identical to the KF update. Returns (m, s2)."""
    S = h * h * P_ + R
    K = P_ * h / S
    return m_ + K * (xt - h * m_), P_ * (1 - h * K)


# In[15]:


def elbo_gauss(m, s2, m_, P_, h, R, xt):
    """L(q) = E_q[log N(x_t; h z, R)] - KL(q || N(m_, P_)), full constants."""
    Eres = (xt - h * m) ** 2 + h * h * s2           # E[(x - hz)^2]
    lik = -0.5 * np.log(2 * np.pi * R) - Eres / (2 * R)
    kl = 0.5 * (np.log(P_ / s2) + (s2 + (m - m_) ** 2) / P_ - 1.0)
    return lik - kl


# ## D4 Three-step numerical calculation ($a=h=1,Q=\tfrac14,R=1,m_0=0,P_0=1$)

# All quantities in exact fractions (computed with `Fraction`; decimals to 6 s.f.):
# 
# | $t$ |      $m_t^-$      |      $P_t^-$       |       $e_t$        |       $S_t$        |           $m_t$            |       $P_t$        |
# |:----|:-----------------:|:------------------:|:------------------:|:------------------:|:--------------------------:|:------------------:|
# | 1   |        $0$        |     $\tfrac54$     |        $1$         |     $\tfrac94$     |    $\tfrac59=0.555556$     |     $\tfrac59$     |
# | 2   |    $\tfrac59$     |  $\tfrac{29}{36}$  |   $-\tfrac1{18}$   |  $\tfrac{65}{36}$  | $\tfrac{69}{130}=0.530769$ |  $\tfrac{29}{65}$  |
# | 3   | $\tfrac{69}{130}$ | $\tfrac{181}{260}$ | $\tfrac{191}{130}$ | $\tfrac{441}{260}$ | $\tfrac{500}{441}=1.13379$ | $\tfrac{181}{441}$ |
# 
# $P_1=5/9$ **matches the checkpoint**. $K_t=(5/9,29/65,181/441)=(0.555556,0.446154,0.410431)$. Predictive log densities: $(-1.546626,-1.215227,-1.819454)$; sequence $\log p(x_{1:3})=-4.58131$. (b) Three derivations of $t=2$: (i) *LLSE*: regressing $z_2$ on $V_2$ gives affine coefficients $\alpha=0$, $(\beta_1,\beta_2)=(0.307692,0.446154)$ and $m_2=0.530769$, $P_2=0.446154$ (numerically identical to the filter); (ii) *Bayes precision*: $1/P_2^+=1/P_2^-+1/R=36/29+1=65/29\Rightarrow P_2=29/65$; (iii) *VI stationary equations*: $m=\mu^-+K(x-\mu^-)$, $s^2=(1/P^-+1/R)^{-1}$ give the same pair. For the deliberately nonoptimal $q=\mathcal N(0.37,0.61)$ (variance $0.61$) at $t=2$ with the fixed datum $x_2=0.5$: $\log p(x_2\mid x_1)=-1.215227400$ (matching the three-step log-density table above) and $L_2(q)=-1.271416711$, so $\mathrm{KL}(q\|p(z_2\mid x_{1:2}))=\log p(x_2\mid x_1)-L_2(q)=0.056189311>0$; the identity $\log\tilde p=L_t+\mathrm{KL}$ itself closes to $<10^{-15}$ (round-off) when both sides are evaluated exactly. (c) The corrections $K_te_t$ have signs $+,-,+$ tracking the innovations $e_t=(1,-\tfrac1{18},\tfrac{191}{130})$: the first observation pulls the estimate up hard (large gain $0.556$, prior uncertainty $\tfrac54$); the second is nearly uninformative (small $|e|$, small gain $0.446$) and barely moves the mean; the third is a large positive surprise that again dominates. Uncertainty *falls* monotonically ($1\to\tfrac59\to\tfrac{29}{65}\to\tfrac{181}{441}\approx0.410$) but by decreasing increments as the gain shrinks toward the Riccati limit. If only the realized observations changed, the data-dependent quantities $(e_t,m_t,\log c_t)$ change while $(P_t^-,S_t,K_t,P_t)$ are fixed functions of $(P_0,Q,R)$ --- this determinism is what F2 exploits to compare reported variance against empirical MSE over $J=500$ trajectories.

# In[16]:


"""D4: three-step scalar KF with exact fractions + ELBO identity + D5 Riccati."""
import numpy as np
from fractions import Fraction as F
import math

a = h = 1
Q = F(1, 4); R = F(1); m0 = F(0); P0 = F(1)
xs = [F(1), F(1, 2), F(2)]

m, P = m0, P0
rows = []
for t, xt in enumerate(xs, 1):
    m_ = a * m; P_ = a * a * P + Q
    e = xt - h * m_; S = h * h * P_ + R; K = P_ * h / S
    m = m_ + K * e
    P = (1 - K * h) ** 2 * P_ + K * K * R
    logc = -F(1, 2) * (math.log(2 * math.pi) + math.log(float(S)) + float(e) ** 2 / float(S))
    rows.append((t, m_, P_, e, S, K, m, P))
    print(f"t={t}: m-={m_} ({float(m_):.6f}) P-={P_} ({float(P_):.6f}) "
          f"e={e} ({float(e):.6f}) S={S} ({float(S):.6f}) K={K} ({float(K):.6f}) "
          f"m={m} ({float(m):.6f}) P={P} ({float(P_):.6f}->{float(P):.6f})")
    print(f"     logc = {logc} = {float(logc):.6f}")

# exact P1 should be 5/9
print("P1 =", rows[0][7], "check 5/9:", rows[0][7] == F(5, 9))

# log-likelihood (exact numerics for the Gaussian parts)
ll = 0.0
m, P = float(m0), float(P0)
for xt in [1.0, 0.5, 2.0]:
    mp = m; Pp = P + 0.25
    S = Pp + 1.0; e = xt - mp
    ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
    K = Pp / S; m = mp + K * e; P = (1 - K) ** 2 * Pp + K * K
print("sequence log-likelihood:", ll)

# ---- (b) t=2 three derivations
# state after t=1: m1, P1
m1 = F(5, 9); P1 = F(5, 9)   # from the exact recursion above
print("\nverify m1:", rows[0][6], "== 5/9?", rows[0][6] == m1)

# (i) LLSE normal equations at t=2: estimate z2 from x1,x2 (affine)
# Exact second moments: compute E[z2 x1], E[z2 x2], Var(x1), Var(x2), Cov(x1,x2), E[z2]
# z1=z0+w1, x1=z1+v1, z2=z1+w2, x2=z2+v2; z0~N(0,1),w~N(0,1/4),v~N(0,1)
Ez2 = 0.0
# joint moments by independence: z2=z0+w1+w2, x1=z0+w1+v1, x2=z0+w1+w2+v2
E_z2x1 = 1.0 + 0.25            # Var(z0)+Var(w1)
E_z2x2 = 1.0 + 0.25 + 0.25     # Var(z0)+Var(w1)+Var(w2)
Var_x1 = 1.0 + 0.25 + 1.0      # Var(z1)+R
Var_x2 = 1.5 + 1.0             # Var(z2)+R
Cov_x1x2 = 1.0 + 0.25          # Cov(z1,z2) = Var(z0)+Var(w1)
Ez2_, Ex_ = 0.0, 0.0
Sig = np.array([[Var_x1, Cov_x1x2], [Cov_x1x2, Var_x2]], float)
szx = np.array([E_z2x1, E_z2x2], float)
beta = np.linalg.solve(Sig, szx)
alpha = Ez2_ - beta @ np.array([Ex_, Ex_])
print("LLSE affine coefs (alpha, beta1, beta2):", alpha, beta)
xobs = np.array([1.0, 0.5])
m2_llse = alpha + beta @ xobs
# error variance of LLSE: Var(z2) - szx^T Sig^{-1} szx
Varz2 = 1.5
P2_llse = Varz2 - szx @ np.linalg.solve(Sig, szx)
print("m2 (LLSE) =", m2_llse, " P2 (LLSE) =", P2_llse)

# (ii) precision form
Pp2 = P1 + F(1, 4)
prec = 1 / Pp2 + 1
m2_bayes = (float(m1) / float(Pp2) + 0.5) / prec
print("m2 (Bayes precision) =", m2_bayes, " P2 =", 1 / prec)
print("fraction m2:", rows[1][6], float(rows[1][6]), " fraction P2:", rows[1][7], float(rows[1][7]))

# (iii) VI stationary
mv, sv2 = vi_update(float(m1), float(Pp2), 1, 1, 0.5)
print("m2 (VI stationary) =", mv, " s2 =", sv2)

# nonoptimal q: m=0.37, s2=0.61 ; predictive m-=m1, P-=Pp2
m_, P_ = float(m1), float(Pp2)
q = (0.37, 0.61)
Lq = elbo_gauss(q[0], q[1], m_, P_, 1, 1, 0.5)
S2 = P_ + 1.0
e2 = 0.5 - m_
logpx = -0.5 * (math.log(2 * math.pi * S2) + e2 * e2 / S2)
post_m, post_P = vi_update(m_, P_, 1, 1, 0.5)
kl = 0.5 * (math.log(post_P / q[1]) + (q[1] + (q[0] - post_m) ** 2) / post_P - 1)
print(f"log p(x2|x1) = {logpx:.10f}  ELBO = {Lq:.10f}  KL = {kl:.10f}  gap = {logpx - Lq - kl:.2e}")


# ## D5 Riccati limit and the static boundary

# \(a\) For $a=h=1$ and general $R>0$: $P_t^-=P_{t-1}+Q$ and $P_t=\Bigl(\tfrac1{P_{t-1}+Q}+\tfrac1R\Bigr)^{-1}=\tfrac{R\,(P_{t-1}+Q)}{P_{t-1}+Q+R}$. Fixed points: $P=\tfrac{R(P+Q)}{P+Q+R}\Rightarrow P^2+QP-QR=0$, so the nonnegative fixed point is $P^\star=\tfrac{\sqrt{Q^2+4QR}-Q}{2}$, with $P^{-\star}=P^\star+Q$ and $K^\star=\tfrac{P^{-\star}}{P^{-\star}+R}=\tfrac{P^\star}{R}$ (using $P^\star(P^\star+Q+R)=R(P^\star+Q)$). Convergence from *any* $P_0\ge0$: the map $g(P)=\tfrac{R(P+Q)}{P+Q+R}$ has $g'(P)=\tfrac{R^2}{(P+Q+R)^2}\le\bigl(\tfrac{R}{Q+R}\bigr)^2<1$ for all $P\ge0$ (Q\>0), a global contraction, so iterates converge geometrically to $P^\star$. For $Q=\tfrac14,R=1$: $P^\star=\tfrac{\sqrt{17}-1}{8}=0.390388$ (my run: $P_{100}=K_{100}=0.3903882$, converged to 7 digits; $K^\star=P^\star/R=P^\star$ for $R=1$). Positive steady-state uncertainty coexists with $\mathrm{Var}(z_t)=tQ+1\to\infty$ because the filter keeps discarding old uncertainty through observations: each measurement adds $1/R$ of precision while the prediction injects $Q$ of variance per step; the *estimation error* stays bounded even as the *state's* dispersion grows. (b) For $Q=0$: $P_t=\bigl(P_0^{-1}+tR^{-1}\bigr)^{-1}=\tfrac{P_0R}{R+tP_0}$ (the $P_0=0$ case is deterministic and stays at $0$; here $P_0=1$) --- precision grows *linearly*, so $P_t=O(1/t)$, not geometrically, and $m_t=P_t\bigl(\tfrac{m_0}{P_0}+\tfrac{\sum_{s\le t}x_s}{R}\bigr)$: the estimate is the precision-weighted average of the prior mean and all observations --- exactly C4's sequential fusion with $t$ sensors, order-invariant. The uncertainty limit is $0$ (perfect learning of the fixed $z_0$), versus a positive floor $P^\star$ when $Q>0$. If the true state evolves ($Q_{\mathrm{true}}>0$) but the filter assumes $Q=0$, its reported variance collapses as $O(1/t)$ while true errors keep accumulating; intervals become far too narrow --- the overconfidence quantified in F2 (coverage $0.21$, NEES $\approx270$ at $Q_{\mathrm{true}}=0.25$).

# In[17]:


P_iter = 1.0
for iteration in range(1, 101):
    P_pred = P_iter + 0.25
    P_iter = P_pred / (P_pred + 1.0)
P_star = (math.sqrt(0.25**2 + 4*0.25) - 0.25) / 2
print("P_100 =", P_iter, "P_star =", P_star,
      "difference =", abs(P_iter - P_star))
static_P = 1.0
for t in range(1, 101):
    static_P = static_P / (static_P + 1.0)
assert abs(static_P - 1/101) < 1e-14
print("Q=0: P_100 =", static_P, "closed form =", 1/101)


# # Part E. Scalar EKF, UKF, and Particle Filtering

# ## E1 Scalar extended Kalman filtering

# \(a\) *Prediction.* Expand $f_t$ to first order at the previous mean $m_{t-1}$: $f_t(z)=f_t(m_{t-1})+F_t(z-m_{t-1})+\tfrac12f_t''(\xi)(z-m_{t-1})^2$ with $F_t=f_t'(m_{t-1})$ (evaluation point: the posterior mean of the previous step). Propagating the Gaussian $\mathcal N(m_{t-1},P_{t-1})$ through the *affine surrogate* gives $m_t^-=f_t(m_{t-1})$, $P_t^-=F_t^2P_{t-1}+Q_t$: the mean uses $f_t$ at $m_{t-1}$, the variance uses the derivative $F_t$ and adds the process variance $Q_t$ (the noise is additive and independent, so variances add). *Update.* Expand $h_t$ at the *predicted* mean $m_t^-$: $h_t(z)\approx h_t(m_t^-)+H_t(z-m_t^-)$, $H_t=h_t'(m_t^-)$. Then $\hat x_t=h_t(m_t^-)$, innovation $e_t=x_t-\hat x_t$, innovation variance $S_t=H_t^2P_t^-+R_t$ (the two error sources $z-m_t^-$ and $v_t$ are independent), gain $K_t=P_t^-H_t/S_t$, and $m_t=m_t^-+K_te_t$, $P_t=(1-K_tH_t)^2P_t^-+K_t^2R_t$. *Joseph form.* The equivalent algebraic update $P_t=(1-K_tH_t)P_t^-$ is exact for the optimal gain but can go negative by cancellation when a nonoptimal $K$ drives $1-KH<0$; the Joseph form $(1-KH)^2P^-+K^2R$ is a sum of nonnegative terms for *every* $K$, which is why the assignment prescribes it (it is the variance of the error written as $(1-KH)(z-m^-)-Kv$, whose two terms are independent). (b) $f_t(\mathrm{E}z)\ne\mathrm{E}f_t(z)$ *generally* when $f_t$ has curvature and $z$ has spread: $\mathrm{E}f(z)=f(\mathrm{E}z)+\tfrac12f''(\mathrm{E}z)\mathrm{Var}(z)+\dots$ (Jensen), though curvature plus spread is not sufficient by itself (a centrally symmetric $z$ with $f(z)=z^3$ has $\mathrm{E}f(z)=0=f(\mathrm{E}z)$). The EKF drops this and all higher terms --- the prediction approximation is first-order in $P$ (error $O(f''P)$ in the mean, $O(f'{}'P^2)$ in the variance). The update approximation replaces the true likelihood $p(x_t\mid z)$, a non-Gaussian function of $z$, by a Gaussian in the affine surrogate of $h_t$; even under a Gaussian prior the exact posterior is then generally non-Gaussian. If both $f_t$ and $h_t$ are affine, $f_t(z)=az+b$, $h_t(z)=hz+c$: the Taylor expansions are exact (all higher derivatives vanish), so the EKF recursions reduce term by term to the scalar KF --- verified numerically in F3(a): against `kf_run`, $\max|m^{\mathrm{EKF}}-m^{\mathrm{KF}}|=0$, $\max|P^{\mathrm{EKF}}-P^{\mathrm{KF}}|=0$ (50 steps, $a=0.7$, $h=2$, $Q=0.3$, $R=0.8$). (c) For the F3 benchmark $f_t(z)=\tfrac{z}{2}+\tfrac{25z}{1+z^2}+8\cos(1.2t)$: $f_t'(z)=\tfrac12+25\,\tfrac{1-z^2}{(1+z^2)^2}$, evaluated at $m_{t-1}$. $h_t(z)=\tfrac{z^2}{20}$: $h_t'(z)=z/10$, evaluated at $m_t^-$. When $m_t^-=0$: $H_t=0$, so $K_t=0$ and $S_t=R_t$ --- the observation is (locally) invisible and the update is a no-op, regardless of how informative $x_t$ actually is about $z^2$. This is exactly the E4 failure mode made dynamic: near $z=0$ the model looks like pure noise to a first-order method, while the truth is symmetric two-sided information.

# **Executable implementation.** These functions are reused by the later experiments.

# In[18]:


def f_t(z, t):
    return 0.5 * z + 25 * z / (1 + z * z) + 8 * np.cos(1.2 * t)


# In[19]:


def fprime(z, t):
    return 0.5 + 25 * (1 - z * z) / (1 + z * z) ** 2


# In[20]:


def hfun(z):
    return z * z / 20.0


# In[21]:


def hprime(z):
    return z / 10.0


# In[22]:


def ekf(T, x, m0, P0, Q=10.0, R=1.0, f=None, fp=None, hf=None, hp=None):
    """Scalar EKF with Joseph update. Defaults use the F3 benchmark."""
    f = f_t if f is None else f
    fp = fprime if fp is None else fp
    hf = hfun if hf is None else hf
    hp = hprime if hp is None else hp
    m = np.zeros(T); P = np.zeros(T); mp = np.zeros(T); Pp = np.zeros(T)
    S = np.zeros(T); K = np.zeros(T); logc = np.zeros(T); xhat = np.zeros(T)
    m_, P_ = m0, P0
    for t in range(T):
        F = fp(m_, t + 1)       # same time argument as f (first uses t = 1)
        mp[t] = f(m_, t + 1)          # first transition uses t = 1
        Pp[t] = F * F * P_ + Q
        H = hp(mp[t])
        xhat[t] = hf(mp[t])
        S[t] = H * H * Pp[t] + R
        K[t] = Pp[t] * H / S[t]
        r = x[t] - xhat[t]
        m[t] = mp[t] + K[t] * r
        P[t] = (1 - K[t] * H) ** 2 * Pp[t] + K[t] ** 2 * R
        logc[t] = -0.5 * (np.log(2 * np.pi * S[t]) + r * r / S[t])
        m_, P_ = m[t], P[t]
    return dict(m=m, P=P, mp=mp, Pp=Pp, S=S, K=K, logc=logc, xhat=xhat)


# ## E2 Scalar unscented Kalman filtering

# With $\alpha=1,\beta=2,\kappa=0$: $\lambda=\alpha^2(1+\kappa)-1=0$, $c=1+\lambda=1$; sigma points $\chi_0=m$, $\chi_{1,2}=m\pm\sqrt{P}$ and weights $W_0^{(m)}=0$, $W_{1,2}^{(m)}=\tfrac12$; $W_0^{(c)}=0+1-1+2=2$, $W_{1,2}^{(c)}=\tfrac12$. (a) *Reproduction of input moments.* $\sum_iW_i^{(m)}\chi_i=0\cdot m+\tfrac12(m+\sqrt P)+\tfrac12(m-\sqrt P)=m$; $\sum_iW_i^{(c)}(\chi_i-m)^2=2\cdot0+\tfrac12P+\tfrac12P=P$. The sigma points are an exact quadrature of the Gaussian's first two moments. The two weight sets differ in role: $W^{(m)}$ define the (possibly signed) quadrature for *means* --- here $W_0^{(m)}=0$ means the center point carries no location weight --- while $W^{(c)}$ define the quadrature for *spread*; $W_0^{(c)}=2>0$ injects the kurtosis information ($\beta=2$) that keeps the variance estimate consistent for Gaussian inputs ($\mathrm{E}(z-m)^4=3P^2$). (b) Draw the three points of $\mathcal N(m_{t-1},P_{t-1})$ and push them through $f_t$: $g_i=f_t(\chi_i)$. Then $m_t^-=\sum_iW_i^{(m)}g_i$ and $P_t^-=\sum_iW_i^{(c)}(g_i-m_t^-)^2+Q_t$, the $+Q_t$ again from independent additive noise. (c) Draw *fresh* points $\chi'_i$ from $\mathcal N(m_t^-,P_t^-)$ (not the propagated state points --- see (d)) and transform through $h_t$: $\gamma_i=h_t(\chi'_i)$. Then $\hat x_t=\sum_iW_i^{(m)}\gamma_i$, $S_t=\sum_iW_i^{(c)}(\gamma_i-\hat x_t)^2+R_t$, $C_t^{zx}=\sum_iW_i^{(c)}(\chi'_i-m_t^-)(\gamma_i-\hat x_t)$. *Gaussian regression step.* Treat $(z_t,x_t)$ as jointly Gaussian with these moments; the conditional of $z_t\mid x_t$ is then Gaussian with $K_t=C_t^{zx}/S_t$, $m_t=m_t^-+K_t(x_t-\hat x_t)$, $P_t=P_t^- -K_t^2S_t$ ($=P_t^- -C_t^2/S_t$). (d) Reusing only the noiseless transformed state points $g_i$ in the observation stage would form the observation spread from the *state* quadrature alone; the spread that matters for $S_t$ and $C_t$ is that of the *predictive* state distribution $\mathcal N(m_t^-,P_t^-)$, which includes the accumulated $Q$ terms. Fresh points from $\mathcal N(m_t^-,P_t^-)$ carry that spread; the propagated points carry only $f_t$'s image of the previous spread, so the process-noise contribution to the joint state--observation covariance is omitted when the two stages are not kept separate (with additive noise and fresh points, $P_t^-$ enters $S_t$ exactly once through $\chi'$). For affine $f,h$ the sigma-point moments are exact (the quadrature is exact for affine images), so the regressions collapse to the scalar KF --- verified in F3(a): $\max|m^{\mathrm{UKF}}-m^{\mathrm{KF}}|=1.8\times10^{-15}$, $\max|P^{\mathrm{UKF}}-P^{\mathrm{KF}}|=3.1\times10^{-16}$. Exact observation moments do *not* imply an exact posterior: the update additionally assumes $(z_t,x_t)$ jointly Gaussian (Gaussian regression). In E4 the UKF reproduces $\mathrm{E}[x]$ and $\mathrm{Var}(x)$ exactly, yet $K=C^{zx}/S=0$ and it learns nothing, because the true posterior is a symmetric mixture that no Gaussian regression can represent.

# **Executable implementation.** These functions are reused by the later experiments.

# In[23]:


def ukf_weights(alpha=1.0, beta=2.0, kappa=0.0):
    lam = alpha * alpha * (1 + kappa) - 1
    c = 1 + lam
    Wm = np.array([lam / c, 1 / (2 * c), 1 / (2 * c)])
    Wc = np.array([lam / c + 1 - alpha * alpha + beta, 1 / (2 * c), 1 / (2 * c)])
    return lam, c, Wm, Wc


# In[24]:


def ukf(T, x, m0, P0, Q=10.0, R=1.0, f=None, hf=None):
    """Three-point additive-noise UKF with fresh observation-stage points."""
    f = f_t if f is None else f
    hf = hfun if hf is None else hf
    lam, c, Wm, Wc = ukf_weights()
    sc = np.sqrt(c)
    m = np.zeros(T); P = np.zeros(T); mp = np.zeros(T); Pp = np.zeros(T)
    S = np.zeros(T); K = np.zeros(T); logc = np.zeros(T)
    m_, P_ = m0, P0
    for t in range(T):
        chi = np.array([m_, m_ + sc * np.sqrt(P_), m_ - sc * np.sqrt(P_)])
        chif = np.array([f(z, t + 1) for z in chi])
        mp[t] = float(Wm @ chif)
        Pp[t] = float(Wc @ (chif - mp[t]) ** 2) + Q
        chi2 = np.array([mp[t], mp[t] + sc * np.sqrt(Pp[t]), mp[t] - sc * np.sqrt(Pp[t])])
        chih = hf(chi2)
        xhat = float(Wm @ chih)
        S[t] = float(Wc @ (chih - xhat) ** 2) + R
        Czx = float(Wc @ ((chi2 - mp[t]) * (chih - xhat)))
        K[t] = Czx / S[t]
        m[t] = mp[t] + K[t] * (x[t] - xhat)
        P[t] = Pp[t] - K[t] * K[t] * S[t]
        logc[t] = -0.5 * (np.log(2 * np.pi * S[t]) + (x[t] - xhat) ** 2 / S[t])
        m_, P_ = m[t], P[t]
    return dict(m=m, P=P, mp=mp, Pp=Pp, S=S, K=K, logc=logc)


# ## E3 Scalar particle filtering

# \(a\) *General proposal.* Target: the weighted cloud should approximate $p(z_t\mid x_{1:t})$ given a cloud approximating $p(z_{t-1}\mid x_{1:t-1})$. Importance sampling with proposal $\rho_t(z\mid z_{t-1}^{(i)},x_t)$ and target density $\propto p(x_t\mid z_t)\,p(z_t\mid z_{t-1}^{(i)})\,W_{t-1}^{(i)}$ gives unnormalized $\tilde W_t^{(i)}=W_{t-1}^{(i)}\,\dfrac{p(x_t\mid z_t^{(i)})\,p(z_t^{(i)}\mid z_{t-1}^{(i)})}{\rho_t(z_t^{(i)}\mid z_{t-1}^{(i)},x_t)}$ with $z_t^{(i)}\sim\rho_t$; the requirement $\rho_t>0$ whenever the numerator is positive (adequate support) keeps the ratio finite. *Bootstrap specialization* $\rho_t=\mathcal N(z;f_t(z_{t-1}^{(i)}),Q_t)$: the transition density in the numerator cancels the proposal, leaving $\tilde W_t^{(i)}=W_{t-1}^{(i)}\,p(x_t\mid z_t^{(i)})$ --- propagate each particle through the dynamics with noise, then reweight by the observation likelihood only. (b) *Normalization and evidence.* $\hat c_t=\sum_i\tilde W_t^{(i)}$ estimates the incremental predictive density $p(x_t\mid x_{1:t-1})$; $W_t^{(i)}=\tilde W_t^{(i)}/\hat c_t$. Log domain: $\ell_t^{(i)}=\log W_{t-1}^{(i)}+\log p(x_t\mid z_t^{(i)})+\log p(z_t^{(i)}\mid z_{t-1}^{(i)})-\log\rho_t(z_t^{(i)}\mid z_{t-1}^{(i)},x_t)$ (bootstrap: the last two terms cancel); then $\log\hat c_t=\max_i\ell_t^{(i)}+\log\sum_i\exp(\ell_t^{(i)}-\max_i\ell)$ (log-sum-exp) and $\log W_t^{(i)}=\ell_t^{(i)}-\log\hat c_t$. If the previous step did *not* resample, the $W_{t-1}^{(i)}$ are unequal and must be carried into $\ell_t$ --- dropping them would silently reset the cloud to the transition prior. After resampling the weights are equal ($W_{t-1}\equiv1/N$) and the constant $-\log N$ shifts every $\ell_t^{(i)}$ equally --- it cancels from the *normalized* $W_t^{(i)}$, but must be kept when the $\hat c_t$ themselves are accumulated into the evidence estimate, otherwise each step loses a factor $N$. (c) *Summaries before resampling.* Weighted mean $\hat m_t=\sum_iW_t^{(i)}z_t^{(i)}$; weighted variance $\hat P_t=\sum_iW_t^{(i)}(z_t^{(i)}-\hat m_t)^2$; equal-tailed quantile $\hat q_p=\inf\{z:\sum_{i:z_t^{(i)}\le z}W_t^{(i)}\ge p\}$ (piecewise-constant weighted empirical CDF). These are computed *before* resampling: resampling equalizes weights and injects $O(N^{-1/2})$ sampling noise into the locations without adding information (E4(d): forced resampling moved the mean from $0$ to $-0.25$ with $N=4$). A mean between two well-separated modes (E4: cloud mean ${\approx}0.018$, essentially symmetric, modes $\pm1.22$) describes neither; only the quantiles or the full cloud expose the bimodality. Even in a linear Gaussian model a finite cloud carries $O(N^{-1/2})$ Monte Carlo error, so $\hat m_t$ need not equal the KF mean exactly; the KF answer is approached as $N\to\infty$. (d) *ESS and systematic resampling.* $\mathrm{ESS}_t=1/\sum_i(W_t^{(i)})^2\in[1,N]$ (equality $N$ iff uniform). When $\mathrm{ESS}_t<N/2$: draw $u_0\sim\mathcal U(0,1/N)$, set $u_j=u_0+(j-1)/N$; ancestor $i(j)=\min\{i:\mathrm{cum}_i\ge u_j\}$ with $\mathrm{cum}_i=\sum_{k\le i}W_t^{(k)}$ --- each interval of length $1/N$ of the CDF receives exactly one $u$, so every weight $W>1/N$ is selected at least once and the copy counts are within one of $NW$ (deterministic given $u_0$; only $u_0$ is random, which reduces resampling noise relative to multinomial). The new cloud has equal weights $1/N$ but repeats locations: ancestral diversity is *not* restored --- distinct ancestor count typically falls below $N$ immediately (F3(d): mean distinct-ancestor fraction $\approx0.30$ per resampling step), and it is diversity of lineages, not of weights, that controls long-run degeneracy. (e) *Evidence.* For a *fixed* previous cloud, $\mathrm{E}[\hat c_t\mid\text{cloud}]$ equals the predictive likelihood of the empirical measure $\sum_iW_{t-1}^{(i)}\delta_{z_{t-1}^{(i)}}$ --- generally not the model's exact $p(x_t\mid x_{1:t-1})$, which the finite cloud itself only approximates. The unbiasedness of the *full* product $\hat Z_T=\prod_t\hat c_t$, $\mathrm{E}\hat Z_T=p(x_{1:T})$ under adequate proposals, is nevertheless a standard SMC result, but it is proved globally --- the unnormalized flow of measures targets the joint smoothing distribution at every $t$, and resampling preserves that targeting in expectation --- *not* by multiplying per-step unbiasedness statements (expectations of products of unbiased random factors need not be unbiased). Taking the expectation over the *complete* SMC randomness (data fixed, all particle draws and resampling from $t=1$ to $T$), Jensen gives $\mathrm{E}\log\hat Z_T\le\log\mathrm{E}\hat Z_T=\log p(x_{1:T})$: the log score is biased *down*, i.e. reported $-\sum_t\log\hat c_t$ is biased up, with equality iff $\hat Z_T$ is a.s. constant (per-step $\hat c_t$ volatility alone is neither necessary nor sufficient). Finite $N$ additionally leaves $O(N^{-1/2})$ error in every moment estimate; the empirical cloud is a random measure, not the filter. A missing observation has likelihood factor $1$: propagate, keep all weights (no reweighting, $\hat c_t=1$), skip resampling.

# **Executable implementation.** These functions are reused by the later experiments.

# In[25]:


def systematic_resample(W, u0, rng):
    """Systematic resampling; returns ancestor indices."""
    N = len(W)
    pos = u0 + np.arange(N) / N
    cum = np.cumsum(W)
    cum[-1] = 1.0
    return np.searchsorted(cum, pos, side='left').clip(0, N - 1)


# In[26]:


def weighted_quantiles(z, w, qs):
    """Weighted equal-tailed quantiles (inverse CDF with linear interp)."""
    idx = np.argsort(z)
    zs, ws = z[idx], w[idx]
    cw = np.cumsum(ws)
    cw /= cw[-1]
    return [float(np.interp(q, cw, zs)) for q in qs]


# In[27]:


def bootstrap_pf(x, N, m0, P0, Q, R, f=None, hf=None, seed=None,
                 resample_rule='ess', ess_threshold=None, T=None):
    """Bootstrap PF with transition proposal and optional systematic
    resampling (ESS < N/2). Log-domain weights via logsumexp.
    Returns summaries recorded BEFORE any resampling."""
    f = f_t if f is None else f
    hf = hfun if hf is None else hf
    rng = np.random.default_rng(seed)
    T = len(x) if T is None else T
    thr = N / 2 if ess_threshold is None else ess_threshold
    z = rng.normal(m0, np.sqrt(P0), N)
    logw = np.full(N, -np.log(N))
    out = dict(m=np.zeros(T), P=np.zeros(T), ess=np.zeros(T),
               logc=np.zeros(T), resampled=np.zeros(T, bool),
               q025=np.zeros(T), q975=np.zeros(T), distinct=np.zeros(T),
               logc_hat_total=0.0)
    for t in range(T):
        z = f(z, t + 1) + rng.normal(0, np.sqrt(Q), N)
        lw = logw - 0.5 * np.log(2 * np.pi * R) - (x[t] - hf(z)) ** 2 / (2 * R)
        m_ = np.max(lw)
        lse = m_ + np.log(np.sum(np.exp(lw - m_)))
        logw = lw - lse
        w = np.exp(logw)
        out['logc'][t] = lse
        out['m'][t] = float(np.sum(w * z))
        out['P'][t] = float(np.sum(w * (z - out['m'][t]) ** 2))
        out['ess'][t] = 1.0 / np.sum(w ** 2)
        out['q025'][t], out['q975'][t] = weighted_quantiles(z, w, [0.025, 0.975])
        if resample_rule == 'ess' and out['ess'][t] < thr:
            u0 = rng.random() / N
            anc = systematic_resample(w, u0, rng)
            z = z[anc]
            out['resampled'][t] = True
            out['distinct'][t] = len(np.unique(anc))
            logw = np.full(N, -np.log(N))
        elif resample_rule == 'always':
            u0 = rng.random() / N
            anc = systematic_resample(w, u0, rng)
            z = z[anc]
            out['resampled'][t] = True
            out['distinct'][t] = len(np.unique(anc))
            logw = np.full(N, -np.log(N))
    out['logc_total'] = float(out['logc'].sum())
    return out


# In[28]:


def gauss_ll(xt, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (xt - mean) ** 2 / var)


# ## E4 Bimodality, quadrature, four particles

# \(a\) Unnormalized posterior $\tilde p(z)\propto\exp\{-\tfrac{z^2}2-\tfrac{(1-z^2/2)^2}{1/2}\}$ (up to constants): even in $z$, so the posterior is symmetric about $0$ and $\mathrm{E}[z]=0$ exactly. Differentiating $\log\tilde p(z)=-\tfrac{z^2}2-2\bigl(1-\tfrac{z^2}2\bigr)^2$ gives $\frac{d}{dz}\log\tilde p=-z\bigl(2z^2-3\bigr)$; solving $=0$ gives $z=0$ and $z^2=3/2$: modes at $\pm\sqrt{3/2}=\pm1.22474$ with $\log\tilde p=-0.875$, local minimum at $0$ with $\log\tilde p=-2$. The observation "$x=1$" is most consistent with $|z|\approx1.22$, but since the two symmetric modes carry equal mass, the posterior mean --- the squared-error optimum --- is exactly $0$, *between* the modes: a point estimate can be optimal under squared loss while sitting at the posterior's least likely region. (b) Quadrature (midpoint rule): $Z=0.3049594633$ on $[-6,6]$, $h=0.01$; refining to $h=0.005$ and extending to $[-8,8]$ changes $Z$ and $\mathrm{E}z^2$ by $<10^{-10}$ (both checks reported by the code). $\mathrm{E}[z]=0$ (symmetry), $\mathrm{E}[z^2]=1.24610$, so the posterior variance $1.24610$ *exceeds* the prior variance $1$: the symmetric bimodal split moved mass outward. An observation can increase uncertainty when it is ambiguous between well-separated explanations. **Matches the checkpoint $0.3049594633$.** (c) **EKF**: at the prior mean, $h'(z)=z$, so $H=h'(0)=0$: no first-order sensitivity, $S=R=0.25$, $K=0$, and the update is a no-op: $m=0$, $P=1$. The EKF sees a flat observation model at the linearization point and learns nothing. **UKF**: prior sigma points $(0,\pm1)$; $g(z)=z^2/2$ gives $(0,\tfrac12)$; $\mu=\tfrac12$, moment-matched variance $\tfrac34$ --- these are exactly the prior-predictive moments $\mathrm{E}[x]=\mathrm{E}[z^2/2]=\tfrac12$, $\mathrm{Var}(x)=\tfrac14\mathrm{Var}(z^2)+R=\tfrac14(\mathrm{E}z^4-\mathrm{E}z^2{}^2)+\tfrac14=\tfrac14(3-1)+\tfrac14=\tfrac34$ (using $\mathrm{E}z^4=3$). Cross-covariance $C=\tfrac12\mathrm{E}[z^3]=0$ by symmetry, so $K=0$, $m=0$, $P=1$: the UKF gets the observation moments *exactly right* and still fails to update, because matching $\mathrm{E}[x],\mathrm{Var}(x)$ does not determine the posterior --- the likelihood's $z$-dependence is purely quadratic, invisible to any covariance with $z$ ($\mathrm{Cov}(z,z^2)=0$ by symmetry). Yes: moment-matching can be exactly correct on the predictive observation distribution and completely wrong about the posterior variance/shape. (d) Cloud $(-2,-1,1,2)$, $w_0=\tfrac14$: likelihoods $\mathcal N(1;z_i^2/2,0.25)=(0.107982,0.483941,0.483941,0.107982)$, normalized weights $(0.091213,0.408787,0.408787,0.091213)$, evidence approximation $\hat c=\tfrac14\sum\text{lik}=0.295962$, weighted mean $0$, weighted variance $1.547277$, $\widehat{ESS}=1/\sum w_i^2=2.85019$. ESS $>N/2=2$, so the E3 threshold would *not* trigger resampling. Forced systematic resampling with $u_0=0.1/4=0.025$: points $u=(0.025,0.275,0.525,0.775)$ against cumulative weights $(0.0912,0.5000,0.9088,1)$ select ancestors $(1,2,3,3)$ (0-indexed: $(0,1,2,2)$), new cloud $(-2,-1,1,1)$ with equal weights: the resampled mean is $-0.25$ versus $0$ before --- resampling introduces $O(N^{-1/2})$ noise into any moment estimate (here quite visible at $N=4$), which is why summaries are taken *before* resampling and why diversity collapses when the same ancestor is drawn repeatedly.

# In[29]:


"""E4: static nonlinear posterior z~N(0,1), x|z ~ N(z^2/2, 1/4), x=1.
Exact analysis + quadrature + EKF/UKF + four-particle diagnostics."""
import numpy as np

# ---------- exact analysis ----------
# unnormalized posterior  p~(z) = N(z;0,1) * N(x; z^2/2, 1/4), x = 1
# log p~(z) = -z^2/2 - (1 - z^2/2)^2/(2*(1/4)) + const
#           = -z^2/2 - 2(1 - z^2/2)^2 + const
def logp(z):
    return -0.5 * z**2 - 2.0 * (1.0 - 0.5 * z**2)**2

# expand: -2(z^4/4 - z^2 + 1) - z^2/2 = -z^4/2 + 2z^2 - 2 - z^2/2
#        = -z^4/2 + (3/2) z^2 - 2
# stationary: d/dz = -2z^3 + 3z = z(3 - 2z^2) = 0 -> z=0, z=+-sqrt(3/2)
# second derivative: -6z^2 + 3 -> z=0: +3 (local MIN of log-density? no: +3>0 => local min of logp => local min)
for z in [0.0, np.sqrt(1.5), -np.sqrt(1.5)]:
    print(f"stationary z={z:+.6f}  logp={logp(z):+.6f}  d2={3-6*z*z:+.3f}")
print("prior density value at 0 vs modes: unnormalized ratio exp(logp(mode)-logp(0)) =",
      np.exp(logp(np.sqrt(1.5)) - logp(0.0)))

# evidence by quadrature on grids
def quad(grid_lo, grid_hi, dx):
    z = np.arange(grid_lo + dx / 2, grid_hi, dx)  # midpoint rule
    lw = logp(z)
    m = lw.max()
    Z = np.sum(np.exp(lw - m)) * dx * np.exp(m)
    # moments under normalized posterior
    w = np.exp(lw - m)
    E1 = np.sum(w * z) * dx * np.exp(m) / Z
    E2 = np.sum(w * z**2) * dx * np.exp(m) / Z
    E3 = np.sum(w * z**3) * dx * np.exp(m) / Z
    E4m = np.sum(w * z**4) * dx * np.exp(m) / Z
    return Z, E1, E2, E3, E4m

for (lo, hi, dx) in [(-6, 6, 0.01), (-6, 6, 0.005), (-8, 8, 0.005)]:
    Zraw, E1, E2, E3, E4m = quad(lo, hi, dx)
    print(f"quad [{lo},{hi}] dx={dx}: Zraw={Zraw:.10f} E[z]={E1:+.8f} E[z^2]={E2:.8f} "
          f"Var={E2-E1**2:.8f} E[z^3]={E3:+.6f} E[z^4]={E4m:.6f}")

Zraw, E1, E2, E3, E4m = quad(-6, 6, 0.005)
print(f"accepted reference: Zraw={Zraw:.10f}  mean={E1:.8f}  var={E2-E1**2:.8f}")
# posterior mode heights
print("posterior density at modes:", np.exp(logp(np.sqrt(1.5)))/Zraw, " at 0:", np.exp(logp(0))/Zraw)

# exact mode locations and density values
zmode = np.sqrt(1.5)
print("modes at +-sqrt(3/2) =", zmode)

# ---------- EKF one update ----------
m0, P0, R, xobs = 0.0, 1.0, 0.25, 1.0
H = 0.0            # h'(0) = 0/10 -> but here h(z)=z^2/2 => h'(z)=z => h'(0)=0
xhat = 0.0         # h(0) = 0
S = H*H*P0 + R
K = P0*H/S
mE = m0 + K*(xobs-xhat); PE = (1-K*H)**2*P0 + K*K*R
print(f"\nEKF: xhat={xhat} S={S} K={K} m={mE} P={PE}")

# ---------- UKF (3-point, alpha=1,beta=2,kappa=0) ----------
# lambda = 1^2*(1+0)-1 = 0, c=1, sqrt(c P)=sqrt(P)
Wm = np.array([0.0, 0.5, 0.5]); Wc = np.array([2.0, 0.5, 0.5])
chi = np.array([0.0, np.sqrt(P0), -np.sqrt(P0)])
chih = chi**2/2
mu = float(Wm @ chih); Su = float(Wc @ (chih-mu)**2) + R
Czx = float(Wc @ ((chi-0.0)*(chih-mu)))
Ku = Czx/Su
mU = 0.0 + Ku*(1.0-mu); PU = P0 - Ku*Ku*Su
print(f"UKF: mu={mu} Su={Su} Czx={Czx} K={Ku} m={mU} P={PU}")

# exact prior-predictive observation moments (law of total (non)central moments)
# x = z^2/2 + v, z~N(0,1), v~N(0,1/4)
Ex = 0.5*(1+0) + 0            # E[z^2]/2 = 1/2
# Var(x) = Var(z^2/2) + R = (E[z^4]-E[z^2]^2)/4 + 1/4 = (3-1)/4 + 1/4 = 0.75
print(f"exact predictive: E[x]={Ex}  Var(x)={0.25*(3-1)+0.25}")
Cov_zx = 0.5*0.0   # 0.5*E[z^3] = 0 by symmetry
print("exact Cov(z,x) =", 0.5*0.0)

# ---------- four-particle diagnostics ----------
zc = np.array([-2.0, -1.0, 1.0, 2.0])
lik = np.exp(-0.5*(1.0 - zc**2/2)**2/0.25)/np.sqrt(2*np.pi*0.25)
w = lik/lik.sum()
Zhat = lik.mean()
wm = float(np.sum(w*zc)); wv = float(np.sum(w*(zc-wm)**2))
ess = 1.0/np.sum(w**2)
print(f"\ncloud likelihoods={lik} weights={w} evidence={Zhat:.8f}")
print(f"weighted mean={wm:.8f} var={wv:.8f} ESS={ess:.6f} (N/2=2 -> resample? {ess<2})")

# forced systematic resampling u0 = 0.1/4
u0 = 0.1/4
pos = u0 + np.arange(4)/4
cum = np.cumsum(w); cum[-1] = 1.0
anc = np.searchsorted(cum, pos, side='left').clip(0,3)
print(f"u = {pos}, cumulative weights = {cum}, ancestors = {anc}")
znew = zc[anc]
print("post-resample cloud:", znew, "mean:", znew.mean())
print("weights before resampling:", w)

# quadrature density on a grid for plotting (midpoint-rule reference values above)
import os; os.makedirs('../fig_src', exist_ok=True)
zg = np.linspace(-6, 6, 2401)
pd = np.exp(logp(zg))/Zraw
np.savez('../fig_src/e4_static.npz', zg=zg, pd=pd, Z=Zraw, Zraw=Zraw, E1=E1, E2=E2,
         mE=mE, PE=PE, mU=mU, PU=PU, lik=lik, w=w, zc=zc, anc=anc)
print("saved e4_static.npz (Z key = Zraw; normalization check: Z/pi =", Zraw/np.pi, ")")


# In[30]:


# Independent static importance sample, also used for the F3(c) comparison.
static_rng = np.random.default_rng(np.random.SeedSequence(
    entropy=2522026, spawn_key=(2, 999, 5000)))
static_z = static_rng.normal(0, 1, 5000)
static_lw = -0.5*np.log(2*np.pi*0.25) - (1-static_z**2/2)**2/(2*0.25)
static_w = np.exp(static_lw-static_lw.max())
static_w /= static_w.sum()
np.savez("../fig_src/f3_post.npz", zp=static_z, wp=static_w)
print("Static PF-5000 mean:", np.dot(static_w, static_z))


# In[31]:


d = np.load(f'{SRC}/e4_static.npz')
fig, ax = plt.subplots(figsize=(5.5, 3.2))
zg = d['zg']; pd = d['pd']
ax.plot(zg, pd, 'k-', lw=1.5, label='exact (quadrature)')
ax.plot(zg, stats.norm.pdf(zg, d['mE'], np.sqrt(d['PE'])), '--', label='EKF Gaussian')
ax.plot(zg, stats.norm.pdf(zg, d['mU'], np.sqrt(d['PU'])), '-.', label='UKF Gaussian')
try:
    p = np.load(f'{SRC}/f3_post.npz')
    edges = np.linspace(-4.0, 4.0, 91)   # 90 bins, width 0.0889
    ax.hist(p['zp'], bins=edges, weights=p['wp'], density=True, alpha=.25,
            color='C2', label='PF-5000 cloud (static-IS, bins width 0.089)')
except FileNotFoundError:
    pass
ax.scatter(d['zc'], d['w'] * 10, s=8, c='C2', label='4 diagnostic particles (w $\\times$ 10)')
ax.set(xlabel='z', ylabel='density', title='E4: static posterior by quadrature, EKF/UKF, particles')
ax.legend(fontsize=7)
fig.savefig(f'{FIG}/e4_static.png')
plt.close(fig)
display(Image(filename="../fig/e4_static.png"))


# *E4/F3(c): quadrature posterior, EKF and UKF Gaussians, four diagnostic particles, and an independent PF-5000 sample.*

# # Part F. Simulation and Result Analysis

# ## F1 Learning a three-state sensor model

# \(a\) Validation of the implementation against B6: all message/decoding/EM quantities above agree with the exact fractions to $10^{-16}$. Learning curves for *every start of every dataset* (the plots below, five panels): training log-likelihood is monotone increasing in every one of the 25 runs (EM guarantee, numerically checked). Stopping iterations (rows: dataset; columns: the five starts; cap 100):
# 
# | dataset | $s_1$ | $s_2$ | $s_3$ | $s_4$ | $s_5$ |
# |:--------|:-----:|:-----:|:-----:|:-----:|:-----:|
# | 0       |  31   |  73   |  29   |  29   |  55   |
# | 1       |  36   |  74   |  68   |  100  |  98   |
# | 2       |  100  |  38   |  100  |  55   |  28   |
# | 3       |  46   |  100  |  100  |  82   |  100  |
# | 4       |  100  |  100  |  100  |  100  |  100  |
# 
# 14 of 25 runs stop on the relative-increase $<10^{-6}$ criterion before the cap; 11 reach it (dataset 4 in all five runs). Transition counts never cross sequence boundaries because each of the 40 training sequences is generated independently from $\pi$; the code accumulates $\xi$ within sequences and the E-step denominators use $\sum_{t=1}^{T-1}$ per sequence. (b) Test NLL/observation and decoding accuracy over $J=5$ datasets (20 test sequences each), with the true-parameter oracle as reference:
# 
# | dataset |  learned NLL/obs  | oracle NLL/obs | Viterbi acc. | marginal acc. | oracle V./M. |     |
# |:--------|:-----------------:|:--------------:|:------------:|:-------------:|:------------:|:---:|
# | 0       | $1.1539\pm0.0096$ |    $1.1533$    |    0.916     |     0.923     | 0.912/0.921  |     |
# | 1       | $1.1029\pm0.0135$ |    $1.1000$    |    0.929     |     0.930     | 0.930/0.932  |     |
# | 2       | $1.1111\pm0.0183$ |    $1.1085$    |    0.910     |     0.916     | 0.911/0.917  |     |
# | 3       | $1.1038\pm0.0144$ |    $1.1008$    |    0.926     |     0.924     | 0.929/0.927  |     |
# | 4       | $1.1054\pm0.0164$ |    $1.1018$    |    0.921     |     0.920     | 0.928/0.924  |     |
# 
# Per-dataset paired gaps (learned $-$ oracle, same test data) are $+0.0006$ to $+0.0036$ NLL/obs: the learned model is consistently a hair *worse*, mean gap $+0.0026$ with paired s.e. $0.0005$ across the $J{=}5$ datasets ($\approx5$ s.e.; two-sided $p{\approx}0.007$) --- small but systematic, as expected from estimation error on 40 sequences. Dataset-level summaries (treating the 5 datasets as the repetition unit): learned NLL $1.1154\pm0.0097$; label-aligned decoding accuracy $0.9204\pm0.0033$ (Viterbi) and $0.9226\pm0.0023$ (marginal); paired accuracy differences (learned$-$oracle) $-0.0015\pm0.0017$ (Viterbi, $0.9$ s.e.) and $-0.0017\pm0.0010$ (marginal, $1.7$ s.e.) --- statistically indistinguishable from the oracle on decoding, marginally *worse* on marginal accuracy. Neither decoder dominates on every sequence (per-sequence counts show Viterbi ahead on some, marginal on others), as expected since they optimize different losses. (c) One global permutation per dataset (Frobenius on $B$, aligned parameters $\pi_\sigma=\hat\pi_{\sigma(i)}$, $A_\sigma=\hat A_{\sigma(i)\sigma(j)}$, decoded states relabeled by $\sigma^{-1}$). Aligned errors: $\|\hat A-A^\star\|_{\max}\le0.017$ on four of five datasets (one start reaches $0.091$), $\|\hat B-B^\star\|_{\max}\le0.029$, but $\|\hat\pi-\pi^\star\|_{\max}$ ranges $0.065$--$0.139$ --- the initial distribution is the weakly identified parameter (it enters the likelihood only through $z_1$). Likelihood improvement does not imply parameter recovery: the likelihood is flat along label permutations and along $\pi$-directions that barely change $p(x)$, while decoding accuracy is capped by the emissions' overlap, not by parameter error. (d) First five training sequences only, same validation/test sets, all five original starts rerun from scratch: test NLL/obs $1.1682\pm0.0102$ (worse than $1.1539$ with 40 sequences), decoding accuracy $0.894$ vs. $0.916$. Spread of validation log-likelihood across starts: $[-3526,-3358]$ (sub-5, width 168 nats) vs. $[-3599,-3338]$ (full, width 261 nats): the sub-5 spread is actually narrower, but in both cases the starts split into two distinct clusters of validation optima (sub-5: $-3358$ vs. $-3526$; full: $-3338$ vs. $-3599$), and with 8$\times$ less data the selected model is uniformly worse --- finite-sample identifiability, not initialization, is the binding constraint at $n=5$.

# **Executed experiment.** All five datasets and all five starts are recomputed; no saved fitted parameters are loaded.

# In[32]:


import numpy as np, json, sys
MASTER = 2522026
pi_t = np.array([0.5, 0.3, 0.2])
A_t = np.array([[0.94, 0.05, 0.01],
                [0.03, 0.93, 0.04],
                [0.02, 0.08, 0.90]])
B_t = np.array([[0.70, 0.20, 0.08, 0.02],
                [0.10, 0.65, 0.20, 0.05],
                [0.03, 0.12, 0.25, 0.60]])
K, M = 3, 4


# In[33]:


def gen_dataset(rng):
    tr, va, te = [], [], []
    for n, bucket in [(40, tr), (20, va), (20, te)]:
        for _ in range(n):
            z = [rng.choice(K, p=pi_t)]
            for t in range(149):
                z.append(rng.choice(K, p=A_t[z[-1]]))
            x = [rng.choice(M, p=B_t[zi]) for zi in z]
            bucket.append((np.array(z), np.array(x)))
    return tr, va, te


# In[34]:


def run_experiment(tr, va, te, rng, n_starts=5, tag=""):
    tr_x = [x for _, x in tr]
    va_x = [x for _, x in va]
    te_x = [x for _, x in te]
    results = []
    for s in range(n_starts):
        pi0 = rng.dirichlet(np.ones(K))
        A0 = np.array([rng.dirichlet(np.ones(K)) for _ in range(K)])
        B0 = np.array([rng.dirichlet(np.ones(M)) for _ in range(K)])
        pi, A, B, hist, niter = hmm_bw_train(tr_x, K, M, pi0, A0, B0,
                                             max_iter=100, tol=1e-6)
        llv = sum(hmm_loglik(pi, A, B, x) for x in va_x)
        results.append(dict(pi=pi, A=A, B=B, hist=hist, niter=niter,
                            val_ll=llv, init=dict(pi0=pi0, A0=A0, B0=B0)))
    best = max(results, key=lambda r: r['val_ll'])
    # learning curve figure data: training ll per iteration for each start
    # evaluation on test
    pi, A, B = best['pi'], best['A'], best['B']
    perm = hmm_best_permutation(B, B_t)
    out = {}
    def eval_model(pi, A, B, label, perm=None):
        nll, acc_v, acc_m, per_seq = [], [], [], []
        for z, x in te:
            nll.append(-hmm_loglik(pi, A, B, x) / len(x))
            pv, _, _ = hmm_viterbi(pi, A, B, x)
            g, _, _ = hmm_forward_backward(pi, A, B, x)
            pm = g.argmax(axis=1)
            if perm is not None:
                # perm: true label -> learned label; relabeling decoded paths
                # requires its inverse (learned -> true)
                inv = np.argsort(perm)
                pv = inv[pv]
                pm = inv[pm]
            acc_v.append(float(np.mean(pv == z)))
            acc_m.append(float(np.mean(pm == z)))
            per_seq.append((nll[-1], acc_v[-1], acc_m[-1]))
        return dict(nll=float(np.mean(nll)), nll_se=float(np.std(nll, ddof=1)/np.sqrt(len(nll))),
                    acc_v=float(np.mean(acc_v)), acc_m=float(np.mean(acc_m)),
                    acc_v_se=float(np.std(acc_v, ddof=1)/np.sqrt(len(acc_v))),
                    acc_m_se=float(np.std(acc_m, ddof=1)/np.sqrt(len(acc_m))), per_seq=per_seq)
    out['learned'] = eval_model(pi, A, B, 'learned')
    out['oracle'] = eval_model(pi_t, A_t, B_t, 'oracle')
    # decode with the learned model in its own labels, then relabel for scoring
    out['learned_aligned'] = eval_model(pi, A, B, 'learned_aligned', perm=perm)
    # aligned parameter errors (apply perm: learned label i -> true label perm[i])
    piL = pi[np.array(perm)]; AL = A[np.ix_(perm, perm)]; BL = B[np.array(perm)]
    out['perm'] = [int(p) for p in perm]
    out['err_pi'] = float(np.max(np.abs(piL - pi_t)))
    out['err_A'] = float(np.max(np.abs(AL - A_t)))
    out['err_B'] = float(np.max(np.abs(BL - B_t)))
    out['frob_A'] = float(np.linalg.norm(AL - A_t)); out['frob_B'] = float(np.linalg.norm(BL - B_t))
    out['nll_oracle_learned_gap'] = out['learned']['nll'] - out['oracle']['nll']
    out['curves'] = [r['hist'] for r in results]
    out['niters'] = [r['niter'] for r in results]
    out['val_lls'] = [r['val_ll'] for r in results]
    out['params'] = dict(pi=pi.tolist(), A=A.tolist(), B=B.tolist())
    return out


# In[35]:


def main():
    # separate recorded streams: data generation vs EM initialization
    data_rng, init_rng = [np.random.default_rng(k)
                          for k in np.random.SeedSequence(MASTER).spawn(2)]
    all_out = []
    for j in range(5):
        tr, va, te = gen_dataset(data_rng)     # data stream
        res = run_experiment(tr, va, te, init_rng, tag=f"ds{j}")
        res['dataset'] = j
        all_out.append(res)
        la = res['learned_aligned']
        print(f"ds{j}: learned NLL/obs={res['learned']['nll']:.4f}+-{res['learned']['nll_se']:.4f} "
              f"oracle={res['oracle']['nll']:.4f} accV={la['acc_v']:.3f}+-{la['acc_v_se']:.3f} "
              f"accM={la['acc_m']:.3f}+-{la['acc_m_se']:.3f} (oracle {res['oracle']['acc_v']:.3f}/{res['oracle']['acc_m']:.3f}) "
              f"perm={res['perm']} errA={res['err_A']:.3f} errB={res['err_B']:.3f} niters={res['niters']}")
    # (d) five-sequence subset of dataset 0: replay both streams so the data
    # and the five EM starts are exactly those of dataset 0
    data_rng2, init_rng2 = [np.random.default_rng(k)
                            for k in np.random.SeedSequence(MASTER).spawn(2)]
    tr, va, te = gen_dataset(data_rng2)
    sub = run_experiment(tr[:5], va, te, init_rng2, tag="sub5")
    print(f"sub5: learned NLL/obs={sub['learned']['nll']:.4f}+-{sub['learned']['nll_se']:.4f} "
          f"spread val_ll={min(sub['val_lls']):.1f}..{max(sub['val_lls']):.1f}")
    full0 = all_out[0]
    print(f"full0 spread val_ll={min(full0['val_lls']):.1f}..{max(full0['val_lls']):.1f}")
    json.dump(dict(datasets=all_out, sub5=sub,
                   full0_spread=[min(full0['val_lls']), max(full0['val_lls'])]),
              open('../results/f1_results.json', 'w'), indent=1)
    np.savez('../fig_src/f1_curves.npz',
             curves=np.array([np.array(c) for c in all_out[0]['curves']], dtype=object),
             niters=all_out[0]['niters'])
    print("saved f1")


# In[36]:


if __name__ == '__main__':
    import os
    os.makedirs('../results', exist_ok=True)
    os.makedirs('../fig_src', exist_ok=True)
    main()


# In[37]:


d = np.load(f'{SRC}/f1_curves.npz', allow_pickle=True)
curves = d['curves']
# per-start curves for ALL five datasets from the saved results json
import json
with open(f'{SRC}/../results/f1_results.json') as fh:
    f1 = json.load(fh)
ds_curves = [dd['curves'] for dd in f1['datasets']]  # 5 datasets x 5 starts
ds_niters = [dd['niters'] for dd in f1['datasets']]
fig, axes = plt.subplots(1, 5, figsize=(12, 2.5), sharey=False)
for j, ax in enumerate(axes):
    for s, cv in enumerate(ds_curves[j]):
        ax.plot(cv, lw=1, alpha=.8)
    ax.set_title(f'dataset {j}\n(iters {",".join(map(str, ds_niters[j]))})', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_xlabel('EM iter', fontsize=7)
axes[0].set_ylabel('train log-likelihood', fontsize=7)
fig.suptitle('F1(a): EM training curves, five random starts per dataset (cap 100)', fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f'{FIG}/f1_curves.png')
plt.close(fig)
display(Image(filename="../fig/f1_curves.png"))


# *F1(a): every initialization for every dataset; panel titles give stopping iterations (cap 100).*

# ## F2 Scalar Kalman filtering and exact Gaussian VI

# \(a\) **Distribution-optimization checks.** For the first trajectory of each $Q$, at $t\in\{1,2,5,20,60,100\}$, BFGS on the ELBO in $(m,\eta)$ from the predictive moments converges to the KF update: worst parameter error $2.0\times10^{-11}$ ($Q=0$) and $2.4\times10^{-9}$ ($Q=0.25$), objective error at the optimum $<10^{-15}$, gradient residuals up to $1.5\times10^{-11}$ ($Q=0$) and $3.9\times10^{-9}$ ($Q=0.25$) --- all far below the $10^{-6}$ tolerance. The analytic VI stationary equations agree identically; running the VI *filter* (fsolve on the stationary equations at every step) reproduces the KF trajectory to $\max|m-m^{\mathrm{KF}}|,\max|P-P^{\mathrm{KF}}|\le5.6\times10^{-16}$ for both $Q$. At $t=2$, $Q=0.25$ with the nonoptimal $q=\mathcal N(0.37,0.61)$: $\log p-L(q)-\mathrm{KL}=-3.3\times10^{-16}$ (exact identity, round-off). (b) **Calibration** ($J=500$, $T=100$; RMSE pooled over all $(j,t)$, bootstrap s.e. over trajectories):
# 
# | $Q_{\text{true}}=0$    |       RMSE        |  NLL  |   cover   | width |          NEES           |      NIS      |
# |:-----------------------|:-----------------:|:-----:|:---------:|:-----:|:-----------------------:|:-------------:|
# | KF ($Q{=}0$)           | $0.2014\pm0.0042$ | 1.443 |   0.955   | 0.69  |      $0.94\pm0.04$      | $1.00\pm0.01$ |
# | measurement            | $1.0012\pm0.0034$ |  ---  |   0.949   | 3.92  |           ---           |      ---      |
# | $Q_{\text{true}}=0.25$ |                   |       |           |       |                         |               |
# | KF                     | $0.6296\pm0.0031$ | 1.670 |   0.949   | 2.46  |     $1.009\pm0.010$     | $1.00\pm0.01$ |
# | KF ($Q{=}0$)           | $2.0115\pm0.0401$ | 3.469 | **0.187** | 0.69  | $\mathbf{271.7\pm12.0}$ | $5.05\pm0.16$ |
# | measurement            | $1.0017\pm0.0031$ |  ---  |   0.950   | 3.92  |           ---           |      ---      |
# 
# All methods share trajectories within each $Q$ (data, initial-state, and noise streams are spawned once and reused), so differences are paired; s.e. on pooled RMSE is a trajectory-bootstrap value ($B{=}2000$). NLL is the filter's one-step predictive score per observed step, $-\tfrac1{|\mathcal O|}\sum_{t\in\mathcal O}\log p(x_t\mid x_{1:t-1})$; the measurement baseline has no predictive density over $x$ (its "NLL" $-\log\mathcal N(x_t;z_t,R)$ would be an oracle conditional-noise score using the hidden state), so its NLL column is left blank. With $Q_{\text{true}}=0$ the correct filter and the $Q{=}0$ filter coincide by construction (identical streams, RMSE $0.2014$, $5\times$ better than the raw measurement; paired diff vs. measurement $-0.800\pm0.005$). With $Q_{\text{true}}=0.25$: the misspecified $Q{=}0$ filter is *worse than doing nothing* (RMSE $2.01$ vs. $1.00$; paired diff vs. measurement $+1.01\pm0.04$, vs. correct KF $+1.38\pm0.04$) while reporting tiny uncertainty (width $0.69$ vs. $2.46$): coverage collapses to $0.19$ and NEES explodes to $272$ --- the standardized errors are ${\sim}16\times$ larger than the model claims. NEES/NIS for the correct filter match the $\chi^2_1$ reference: run-level mean NEES $0.94$ ($Q{=}0$) and $1.01$ ($Q{=}0.25$). Calibration is assessed *pointwise in $t$*: for each fixed $t$ the $J=500$ run NEES values are independent $\chi^2_1$, so $J\cdot\mathrm{NEES}_t\sim\chi^2_J$ and the run-average has the exact band $[0.880,1.128]$ $=\chi^2_{500}/500$ central 95% --- the time-averaged NEES cannot use a $\chi^2(JT)$ argument because the same trajectory's $T$ values are strongly correlated; instead its run-level summary is reported with an across-runs s.e. ($1.009\pm0.010$, $0.942\pm0.043$). NIS $1.00\pm0.01$ in both experiments. Pointwise calibration --- realized MSE vs. reported $P_t$ at $t=1,5,20,100$ ($Q_{\text{true}}=0.25$): MSE $0.567/0.422/0.373/0.382$ vs. $P_t$ $0.556/0.393/0.390/0.390$ for the correct filter (within $8\%$ at every $t$; under the correct model $\mathrm{E}[(z_t-m_t)^2]=P_t$ holds at *every* $t$, so the residual gaps are finite-simulation error, not a model transient), while the $Q{=}0$ filter's realized MSE $0.564/0.616/1.578/7.456$ diverges from its collapsing reported variance ($1/(1+t)\to0.0099$). For the misspecified filter the reference fails exactly as theory predicts. Realized MSE tracks reported $P_t$ closely for the correct filters (the plots below), diverging for $Q{=}0$-misspecified as $P_t\to0$ while MSE grows. Static closed form $m_t=\sum_{s\le t}x_s/(1+t)$, $P_t=1/(1+t)$ matches the filter to $10^{-17}$; the $Q=0.25$ Riccati limit $P^\star=K^\star=0.3903882$ is reached by $t=100$. (c) **Missing observations** ($41\le t\le60$ hidden, $Q_{\text{true}}=0.25$; same 500 trajectories as (b), observation block dropped from the shared streams): prediction-only steps grow the reported variance from $0.39$ to $0.39+20\cdot0.25=5.39$ at $t=60$, then recover as observations resume (the plots below). On the *common observed times* (the only fair comparison --- the measurement baseline is undefined inside the gap): KF RMSE $0.636\pm0.003$, measurement baseline $1.005\pm0.004$ (paired diff $-0.369\pm0.004$); over the *missing block* (KF only, no baseline exists): KF $1.756\pm0.047$; over the *full horizon*: KF $0.970$. Correct-filter coverage on observed times $0.950\pm0.001$ --- intervals honestly widen during the gap. The $Q{=}0$ filter cannot grow uncertainty during the block: RMSE $2.107$ observed / $2.376$ block / $2.164$ full, coverage $0.211$. Block vs. full-horizon errors are reported separately because they answer different questions: the block isolates pure open-loop prediction skill ($1.76$), the full horizon mixes it with the $80\%$ of times where the filter is locked on. (d) **LLSE vs. MMSE** (C3 enumeration): $\beta_{\mathrm{LLSE}}=0.2$, affine risk $R_L=0.8$; conditional means $\{-3\to-1,-1\to1,1\to-1,3\to1\}$, MMSE risk $R_M=0$ (each observation determines $z$). The affine residual is orthogonal to $1$, $x$, and even $x^2$ (residuals $\times$ regressors: $0,-1.1\times10^{-16},1.1\times10^{-16}$) but not to $x^3$ ($4.8$) --- the *MMSE residual* $z-\mathrm{E}[z\mid x]$, not the conditional mean itself, is orthogonal to all square-integrable functions of $x$, and any finite moment check can pass while the estimator still misses the nonlinear structure. More Monte Carlo data would estimate these quantities more precisely but the gap $R_L-R_M=0.8$ is structural: it is the price of restricting to the affine class. (e) **Interpretation.** The $Q{=}0$ filter's overconfidence is *model misspecification*, not fluctuation: with $J=500$ and paired s.e. $0.04$ on the RMSE difference, the paired effect ($2.01$ vs. $1.00$, paired diff $+1.01\pm0.04$) is ${\sim}25$ paired standard errors. Finite-sample fluctuation explains the ${\pm}0.003$ scatter around each mean; it cannot explain a coverage collapse. Incomplete VI optimization is ruled out by (a): the BFGS ELBO optimum matches the analytic update to $\sim10^{-9}$ (parameter/gradient residuals), and the stationary-equation VI filter matches the KF to $\sim10^{-16}$ --- the VI computation is exact for all practical purposes. The exact-Gaussian-inference comparisons are: correct KF vs. VI (both exact, agree to $5.6\times10^{-16}$) and KF vs. its own $\chi^2$ calibration; the misspecified filter is exact inference *for the wrong model* (its intervals are exact for the $Q{=}0$ world); the measurement baseline involves no inferential model at all.

# **Executed experiment.** The complete J=500 simulations, VI checks, and missing-data comparison follow.

# In[38]:


import numpy as np, json, math, sys, os
from scipy.optimize import minimize, fsolve
from scipy import stats
MASTER = 2522026
J, T = 500, 100
BOOT_B = 2000
T_COMPARE = [1, 5, 20, 100]


# In[39]:


def gen(Q, rng):
    z = np.zeros(T); x = np.zeros(T)
    zp = rng.normal(0, 1)
    for t in range(T):
        if Q > 0:
            zp = zp + rng.normal(0, np.sqrt(Q))
        x[t] = zp + rng.normal(0, 1)
        z[t] = zp
    return z, x


# In[40]:


def pooled_rmse(mse_runs, boot_rng):
    """sqrt(mean over J,T) + trajectory-bootstrap SE."""
    mse_runs = np.asarray(mse_runs)
    rmse = float(np.sqrt(mse_runs.mean()))
    idx = boot_rng.integers(0, mse_runs.shape[0], size=(BOOT_B, mse_runs.shape[0]))
    vals = np.sqrt(mse_runs[idx].mean(axis=(1, 2)))
    return [rmse, float(vals.std(ddof=1))]


# In[41]:


def paired_rmse(mse_a, mse_b, boot_rng):
    """Pooled RMSE difference a-b with trajectory-bootstrap SE (paired)."""
    mse_a, mse_b = np.asarray(mse_a), np.asarray(mse_b)
    point = float(np.sqrt(mse_a.mean()) - np.sqrt(mse_b.mean()))
    idx = boot_rng.integers(0, mse_a.shape[0], size=(BOOT_B, mse_a.shape[0]))
    vals = np.sqrt(mse_a[idx].mean(axis=(1, 2))) - np.sqrt(mse_b[idx].mean(axis=(1, 2)))
    return [point, float(vals.std(ddof=1))]


# In[42]:


def scalar_stats(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))]


# In[43]:


def vi_filter(x, Q, m0=0.0, P0=1.0, R=1.0):
    """Full filter whose measurement update solves the VI stationary equations
    E_q[grad_z (log p(x|z) + log p(z))] = 0 and dELBO/ds^2 = 0 numerically
    (fsolve), independent of the innovation-form KF update. Returns m, P."""
    m, P = m0, P0
    ms, Ps = [], []
    for t in range(len(x)):
        mp, Pp = m, P + Q
        mu0 = mp + Pp / (Pp + R) * (x[t] - mp)     # warm start only
        s20 = Pp * R / (Pp + R)

        def F(p):
            mu, s2 = p
            # d/dmu: (x - mu)/R - (mu - mp)/Pp ; d/ds2: 1/(2 s2) - 1/(2R) - 1/(2Pp)
            return [(x[t] - mu) / R - (mu - mp) / Pp,
                    1.0 / s2 - 1.0 / R - 1.0 / Pp]

        sol, info, ier, _ = fsolve(F, [mu0, s20], full_output=True, xtol=1e-14)
        assert ier == 1, f"VI stationary solve failed at t={t}: {info}"
        m, P = float(sol[0]), float(sol[1])
        ms.append(m); Ps.append(P)
    return np.array(ms), np.array(Ps)


# In[44]:


def main():
    os.makedirs('../results', exist_ok=True); os.makedirs('../fig_src', exist_ok=True)
    boot_rng = np.random.default_rng(2026)
    # separate recorded data streams for the two Q values
    ss0, ss25 = np.random.SeedSequence(MASTER).spawn(2)
    results, first_traj = {}, {}
    stored = {}      # per-Q trajectory banks for downstream reuse
    for Q, seed in [(0.0, ss0), (0.25, ss25)]:
        rng = np.random.default_rng(seed)
        Z = np.zeros((J, T)); X = np.zeros((J, T))
        mse = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T)), 'meas': np.zeros((J, T))}
        nees = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T))}
        nis = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T))}
        cover, width, nll = {k: [] for k in mse}, {k: [] for k in mse}, {k: [] for k in mse}
        for j in range(J):
            z, x = gen(Q, rng)
            Z[j], X[j] = z, x
            if j == 0:
                first_traj[Q] = (z.copy(), x.copy())
            rk = kf_run(1, 1, Q, 1, 0, 1, x)
            r0 = kf_run(1, 1, 0.0, 1, 0, 1, x)
            for tag, r in [('kf', rk), ('kfQ0', r0)]:
                err = z - r['m']
                mse[tag][j] = err ** 2
                nees[tag][j] = err ** 2 / r['P']
                nis[tag][j] = r['e'] ** 2 / r['S']
                cover[tag].append(float(np.mean(np.abs(err) <= 1.96 * np.sqrt(r['P']))))
                width[tag].append(float(np.mean(2 * 1.96 * np.sqrt(r['P']))))
                nll[tag].append(float(-np.mean(r['logc'])))
            mse['meas'][j] = (z - x) ** 2
            cover['meas'].append(float(np.mean(np.abs(z - x) <= 1.96)))
            width['meas'].append(3.92)
            nll['meas'].append(float(-np.mean(-0.5 * np.log(2 * np.pi) - 0.5 * (z - x) ** 2)))
        stored[Q] = (Z, X, mse, nees)
        agg = {}
        for meth in mse:
            agg[meth] = dict(rmse=pooled_rmse(mse[meth], boot_rng),
                             cover=scalar_stats(cover[meth]),
                             width=scalar_stats(width[meth]),
                             nll=scalar_stats(nll[meth]))
        # paired differences (shared trajectories)
        agg['kf']['d_rmse_vs_meas'] = paired_rmse(mse['kf'], mse['meas'], boot_rng)
        agg['kfQ0']['d_rmse_vs_meas'] = paired_rmse(mse['kfQ0'], mse['meas'], boot_rng)
        agg['kfQ0']['d_rmse_vs_kf'] = paired_rmse(mse['kfQ0'], mse['kf'], boot_rng)
        # NEES/NIS run means (mean over time of per-run mean) + averaged curves
        for meth in nees:
            agg[meth]['nees_run'] = scalar_stats(nees[meth].mean(axis=1))
            agg[meth]['nis_run'] = scalar_stats(nis[meth].mean(axis=1))
            agg[meth]['nees_t'] = nees[meth].mean(axis=0).tolist()
            agg[meth]['mse_t'] = mse[meth].mean(axis=0).tolist()
        # chi2(J)/J band for the run-averaged NEES curve
        agg['nees_band_chi2_over_J'] = [float(v / J) for v in stats.chi2.ppf([0.025, 0.975], J)]
        # assignment comparison points: empirical MSE vs reported P_t
        z1, x1 = first_traj[Q]
        r_pts = kf_run(1, 1, Q, 1, 0, 1, x1)
        agg['mse_vs_P_at_t'] = {str(t): dict(mse=float(mse['kf'][:, t - 1].mean()),
                                             P=float(r_pts['P'][t - 1]),
                                             mse_kfQ0=float(mse['kfQ0'][:, t - 1].mean()))
                                for t in T_COMPARE}
        results[f'Q{Q}'] = agg
        print(f"Q={Q}: kf RMSE={agg['kf']['rmse']} kfQ0={agg['kfQ0']['rmse']} meas={agg['meas']['rmse']}")
        print(f"      kf NLL={agg['kf']['nll']} kfQ0 NLL={agg['kfQ0']['nll']}")
        print(f"      kf NEES={agg['kf']['nees_run']} NIS={agg['kf']['nis_run']}")
        print(f"      kfQ0 NEES={agg['kfQ0']['nees_run']} NIS={agg['kfQ0']['nis_run']}")
        print(f"      d(kfQ0-kf) RMSE={agg['kfQ0']['d_rmse_vs_kf']} d(kf-meas)={agg['kf']['d_rmse_vs_meas']}")
        print(f"      NEES band chi2({J})/{J}: {agg['nees_band_chi2_over_J']}")
        print(f"      MSE vs P at t: {agg['mse_vs_P_at_t']}")
    json.dump(results, open('../results/f2_main.json', 'w'), indent=1)

    # ---- (a) VI spot checks on the first trajectory of each Q
    vi_out = {}
    for Q in [0.0, 0.25]:
        z, x = first_traj[Q]
        ms, Ps, mps, Pps = [0.0], [1.0], [], []
        m, P = 0.0, 1.0
        for t in range(T):
            mp, Pp = m, P + Q
            mps.append(mp); Pps.append(Pp)
            S = Pp + 1; K = Pp / S
            m = mp + K * (x[t] - mp); P = (1 - K) ** 2 * Pp + K ** 2
            ms.append(m); Ps.append(P)
        rows = []
        for t in [1, 2, 5, 20, 60, 100]:
            mp, Pp, xt = mps[t - 1], Pps[t - 1], x[t - 1]
            mk, Pk = ms[t], Ps[t]

            def neg(p):
                return -elbo_gauss(p[0], math.exp(p[1]), mp, Pp, 1, 1, xt)

            def neg_grad(p):
                m_, s2 = p[0], math.exp(p[1])
                dm = (xt - m_) - (m_ - mp) / Pp              # h=1, R=1
                deta = 0.5 - 0.5 * s2 * (1.0 + 1.0 / Pp)      # d/d(log s^2)
                return [-dm, -deta]

            opt = minimize(neg, [mp, math.log(Pp)], jac=neg_grad, method='BFGS',
                           options=dict(gtol=1e-12))
            mv, sv2 = vi_update(mp, Pp, 1, 1, xt)
            rows.append(dict(t=t, opt_m=float(opt.x[0]), opt_s2=float(math.exp(opt.x[1])),
                             kf_m=mk, kf_P=Pk, vi_m=mv, vi_s2=sv2,
                             param_err=float(abs(opt.x[0] - mk) + abs(math.exp(opt.x[1]) - Pk)),
                             obj_err=float(abs(-opt.fun - elbo_gauss(mk, Pk, mp, Pp, 1, 1, xt))),
                             grad_res=float(np.max(np.abs(neg_grad(opt.x))))))
        vi_out[f'Q{Q}'] = rows
        worst = max(max(r['param_err'], r['obj_err'], r['grad_res']) for r in rows)
        print(f"Q={Q} VI-vs-KF worst error: {worst:.3e}")

        # full VI filter (stationary equations solved numerically) vs KF
        mv_, Pv_ = vi_filter(x, Q)
        mk_, Pk_ = kf_run(1, 1, Q, 1, 0, 1, x)['m'], kf_run(1, 1, Q, 1, 0, 1, x)['P']
        dev = dict(max_dm=float(np.max(np.abs(mv_ - mk_))),
                   max_dP=float(np.max(np.abs(Pv_ - Pk_))))
        vi_out[f'Q{Q}_full_filter'] = dev
        print(f"Q={Q} full VI filter vs KF: {dev}")

    # deliberate nonoptimal q: local evidence-ELBO-KL identity (Q=0.25, t=2)
    z, x = first_traj[0.25]
    r1 = kf_run(1, 1, 0.25, 1, 0, 1, x[:1])
    mp, Pp = r1['m'][0], r1['P'][0] + 0.25
    xt = x[1]
    q = (0.37, 0.61)
    Lq = elbo_gauss(q[0], q[1], mp, Pp, 1, 1, xt)
    S = Pp + 1
    logpx = -0.5 * (math.log(2 * math.pi * S) + (xt - mp) ** 2 / S)
    pm, pP = vi_update(mp, Pp, 1, 1, xt)
    kl = 0.5 * (math.log(pP / q[1]) + (q[1] + (q[0] - pm) ** 2) / pP - 1)
    gap = logpx - Lq - kl
    print(f"identity logp-ELBO-KL = {gap:.3e} (must be ~0)")
    json.dump(dict(vi=vi_out, identity_gap=gap), open('../results/f2_vi.json', 'w'), indent=1)

    # ---- (b) static averaging + Riccati limit checks
    z, x = first_traj[0.0]
    r0 = kf_run(1, 1, 0.0, 1, 0, 1, x)
    for t in [1, 5, 20, 100]:
        m_static = x[:t].sum() / (1.0 + t)          # m0=0,P0=1 precision weighting
        P_static = 1.0 / (1.0 + t)
        print(f"static t={t}: KF m={r0['m'][t-1]:.10f} closed-form={m_static:.10f} "
              f"dP={abs(r0['P'][t-1]-P_static):.2e}")
    z, x = first_traj[0.25]
    rq = kf_run(1, 1, 0.25, 1, 0, 1, x)
    Pstar = (math.sqrt(17) - 1) / 8
    print(f"Riccati: P_100={rq['P'][-1]:.8f} vs P*={Pstar:.8f} "
          f"K_100={rq['K'][-1]:.8f} vs K*={Pstar:.8f}")

    # ---- (c) missing observations, Q=0.25, hide 41..60 — REUSES the stored
    # positive-Q trajectories of the main experiment
    miss = np.zeros(T, bool); miss[40:60] = True
    obs = ~miss
    Z25, X25, _, _ = stored[0.25]
    mse_miss = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T)),
                'meas': np.full((J, T), np.nan)}
    cover_obs = {'kf': [], 'kfQ0': [], 'meas': []}
    for j in range(J):
        z, x = Z25[j], X25[j]
        xm = np.where(miss, 0.0, x)
        rk = kf_run(1, 1, 0.25, 1, 0, 1, xm, missing=miss)
        r0 = kf_run(1, 1, 0.0, 1, 0, 1, xm, missing=miss)
        for tag, r in [('kf', rk), ('kfQ0', r0)]:
            err = z - r['m']
            mse_miss[tag][j] = err ** 2
            cover_obs[tag].append(float(np.mean(np.abs(err[obs]) <= 1.96 * np.sqrt(r['P'][obs]))))
        # measurement baseline exists only at observed times
        mse_miss['meas'][j, obs] = (z[obs] - x[obs]) ** 2
        cover_obs['meas'].append(float(np.mean(np.abs(z[obs] - x[obs]) <= 1.96)))
    agg_missing = {}
    for meth in mse_miss:
        if meth == 'meas':
            rmse_obs = pooled_rmse(mse_miss[meth][:, obs], boot_rng)
            agg_missing[meth] = dict(rmse_obs=rmse_obs, cover_obs=scalar_stats(cover_obs[meth]))
        else:
            agg_missing[meth] = dict(
                rmse_full=pooled_rmse(mse_miss[meth], boot_rng),
                rmse_block=pooled_rmse(mse_miss[meth][:, ~obs], boot_rng),
                rmse_obs=pooled_rmse(mse_miss[meth][:, obs], boot_rng),
                cover_obs=scalar_stats(cover_obs[meth]))
    print("missing-block:", json.dumps(agg_missing))
    # paired pooled differences on the observed times (all three defined there)
    agg_missing['d_kf_minus_meas_obs'] = paired_rmse(mse_miss['kf'][:, obs],
                                                     mse_miss['meas'][:, obs], boot_rng)
    agg_missing['d_kfQ0_minus_meas_obs'] = paired_rmse(mse_miss['kfQ0'][:, obs],
                                                       mse_miss['meas'][:, obs], boot_rng)
    # figure data: first positive-Q trajectory with the same mask
    z, x = first_traj[0.25]
    xm = np.where(miss, 0.0, x)
    rk = kf_run(1, 1, 0.25, 1, 0, 1, xm, missing=miss)
    r0 = kf_run(1, 1, 0.0, 1, 0, 1, xm, missing=miss)
    np.savez('../fig_src/f2_missing.npz', z=z, x=np.where(miss, np.nan, x), miss=miss,
             mk=rk['m'], Pk=rk['P'], mq=r0['m'], Pq=r0['P'])
    json.dump(agg_missing, open('../results/f2_missing.json', 'w'), indent=1)

    # ---- (d) C3 exact enumeration
    outcomes = [(-1, -2, -3), (-1, 2, 1), (1, -2, -1), (1, 2, 3)]
    Ezx = np.mean([o[0] * o[2] for o in outcomes])
    Varx = np.mean([o[2] ** 2 for o in outcomes])
    beta = float(Ezx / Varx)
    cond = {xt: float(np.mean([o[0] for o in outcomes if o[2] == xt]))
            for xt in [-3, -1, 1, 3]}
    R_L = float(np.mean([(zt - beta * xt) ** 2 for zt, _, xt in outcomes]))
    R_M = float(np.mean([(zt - cond[xt]) ** 2 for zt, _, xt in outcomes]))
    c3 = dict(beta=beta, R_L=R_L, R_M=R_M, cond_means=cond,
              orth1=float(np.mean([zt - beta * xt for zt, _, xt in outcomes])),
              orthx=float(np.mean([(zt - beta * xt) * xt for zt, _, xt in outcomes])),
              orthx2=float(np.mean([(zt - beta * xt) * xt ** 2 for zt, _, xt in outcomes])),
              orthx3=float(np.mean([(zt - beta * xt) * xt ** 3 for zt, _, xt in outcomes])))
    print("C3:", c3)
    json.dump(c3, open('../results/f2_c3.json', 'w'), indent=1)

    # ---- figure data: from the stored main-experiment arrays (no regeneration)
    _, _, mse_main, nees_main = stored[0.25]
    _, _, mse0_main, nees0_main = stored[0.0]
    P25 = kf_run(1, 1, 0.25, 1, 0, 1, first_traj[0.25][1])['P']
    P0 = kf_run(1, 1, 0.0, 1, 0, 1, first_traj[0.0][1])['P']
    np.savez('../fig_src/f2_mse.npz',
             t=np.arange(1, T + 1),
             mse25=mse_main['kf'].mean(axis=0), P25=P25,
             mse25_kfQ0=mse_main['kfQ0'].mean(axis=0), mse25_meas=mse_main['meas'].mean(axis=0),
             nees25=nees_main['kf'].mean(axis=0), nees25_kfQ0=nees_main['kfQ0'].mean(axis=0),
             mse0=mse0_main['kf'].mean(axis=0), P0=P0,
             nees0=nees0_main['kf'].mean(axis=0),
             nees_lo=stats.chi2.ppf(0.025, J) / J, nees_hi=stats.chi2.ppf(0.975, J) / J)
    print(f"chi2({J})/{J} NEES band: [{stats.chi2.ppf(0.025, J) / J:.6f}, "
          f"{stats.chi2.ppf(0.975, J) / J:.6f}]")
    print("F2 done")


# In[45]:


if __name__ == '__main__':
    main()


# In[46]:


fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
d = np.load(f'{SRC}/f2_mse.npz')
t = d['t']
axes[0].plot(t, d['mse0'], color='C0', label='Q=0 MSE')
axes[0].plot(t, d['P0'], '--', color='C0', lw=1, alpha=.8, label='Q=0 $P_t$')
axes[0].plot(t, d['mse25'], color='C1', label='Q=0.25 MSE')
axes[0].plot(t, d['P25'], '-.', color='C1', lw=1, alpha=.8, label='Q=0.25 $P_t$')
axes[0].plot(t, d['mse25_kfQ0'], color='C3', lw=1, alpha=.8, label='Q0-filter MSE')
if 'mse25_meas' in d:
    axes[0].axhline(float(np.mean(d['mse25_meas'])), color='C4', lw=.9, ls=':',
                    alpha=.8, label='meas baseline')
axes[0].set(xlabel='t', ylabel='MSE / variance', title='F2(b): MSE vs reported $P_t$')
axes[0].set_ylim(0, 1.2)
# empty zone (verified against npz): t 15-100 x y 0.48-1.02 -- orange <=0.44, blue <=0.03,
# red kfQ0 >= 1.22 (off-axis), baseline ~1.03 above the box
axi = axes[0].inset_axes([0.62, 0.52, 0.36, 0.28])
axi.plot(t, d['mse25_kfQ0'], color='C3', lw=1)
axi.set_title('Q0-filter full range', fontsize=6)
axi.tick_params(labelsize=5)
axes[0].legend(fontsize=5.5, ncol=2, loc='lower left', bbox_to_anchor=(0.14, 0.40),
               framealpha=0.9, handlelength=1.2, columnspacing=0.8, labelspacing=0.25)
axes[1].plot(t, d['nees0'], color='C0', label='Q=0: mean NEES')
axes[1].plot(t, d['nees25'], color='C1', label='Q=0.25: mean NEES')
axes[1].plot(t, d['nees25_kfQ0'], color='C3', lw=1, alpha=.8, label='Q=0.25, Q0-filter NEES')
axes[1].axhline(d['nees_lo'], color='k', lw=.8, ls=':')
axes[1].axhline(d['nees_hi'], color='k', lw=.8, ls=':', label='$\\chi^2_{500}/500$ 95% band')
axes[1].set(xlabel='t', ylabel='mean NEES', ylim=(0, 4),
            title='F2(b): run-averaged NEES (Q0 peak 756 off-scale)')
# empty zone: t 6-100 x y 1.2-4 (above chi^2 band 1.13, kfQ0 clipped out of ylim)
axn = axes[1].inset_axes([0.08, 0.58, 0.38, 0.30])
axn.plot(t, np.maximum(d['nees25_kfQ0'], 1e-3), color='C3', lw=1)
axn.set_yscale('log')
axn.set_title('Q0 NEES, log scale', fontsize=6)
axn.tick_params(labelsize=5)
axes[1].legend(fontsize=6, loc='upper right', framealpha=0.9, handlelength=1.4, labelspacing=.3)
fig.savefig(f'{FIG}/f2_mse.png')
plt.close(fig)
display(Image(filename="../fig/f2_mse.png"))


# *F2(b): empirical MSE versus reported variance, and run-averaged NEES; insets show the full misspecified-filter range.*

# In[47]:


d = np.load(f'{SRC}/f2_missing.npz')
fig, ax = plt.subplots(figsize=(9, 3.0))
t = np.arange(len(d['z']))
ax.fill_between(t, d['mk'] - 1.96 * np.sqrt(d['Pk']), d['mk'] + 1.96 * np.sqrt(d['Pk']),
                color='C0', alpha=.25, label='KF 95% band')
ax.plot(t, d['z'], 'k.', ms=2, label='true $z_t$')
ax.plot(t, d['x'], 'C3.', ms=2, alpha=.6, label='observed $x_t$')
ax.plot(t, d['mk'], 'C0', lw=1, label='KF estimate')
ax.axvspan(40, 59, color='0.85', label='missing block 41-60')
ax.set(xlabel='t', ylabel='state', title='F2(c): Q=0.25 KF with a 20-step missing block')
ax.legend(fontsize=7, ncol=2)
fig.savefig(f'{FIG}/f2_missing.png')
plt.close(fig)
display(Image(filename="../fig/f2_missing.png"))


# *F2(c): observations 41–60 are withheld; the correct KF uncertainty grows during the gap.*

# ## F3 Nonlinear filtering

# \(a\) **Consistency.** $f'_t(z)=0.5+\tfrac{25(1-z^2)}{(1+z^2)^2}$, $h'(z)=z/10$. For affine $f(z)=0.7z$, $h(z)=2z$: EKF and UKF reproduce the exact KF to machine precision ($\max|m_{\mathrm{EKF}}-m_{\mathrm{KF}}|=0$, $\max|m_{\mathrm{UKF}}-m_{\mathrm{KF}}|=1.8\times10^{-15}$, variances to $3\times10^{-16}$). Particle weights/resampling verified against the E4(d) hand calculation (ancestors $(0,1,2,2)$, cloud $(-2,-1,1,1)$, mean $-0.25$). (b) **Accuracy and calibration** ($J=30$ trajectories shared across methods; RMSE pooled over all $(j,t)$, bootstrap s.e. over trajectories):
# 
# |         |     RMSE      |    NLL/step    | cover | width | ESS  |   time/traj (s)    |
# |:--------|:-------------:|:--------------:|:-----:|:-----:|:----:|:------------------:|
# | EKF     | $23.9\pm3.3$  | $12.31\pm0.52$ | 0.453 |  7.0  | ---  | $3.7\times10^{-4}$ |
# | UKF     | $7.69\pm0.07$ | $3.89\pm0.02$  | 0.996 | 51.8  | ---  | $1.6\times10^{-3}$ |
# | PF-200  | $4.59\pm0.12$ | $2.67\pm0.03$  | 0.930 | 10.6  | ---  | $6.0\times10^{-3}$ |
# | PF-1000 | $4.46\pm0.10$ | $2.62\pm0.02$  | 0.949 | 10.8  | ---  | $1.4\times10^{-2}$ |
# | PF-5000 | $4.48\pm0.11$ | $2.61\pm0.02$  | 0.953 | 10.9  | 1707 | $6.2\times10^{-2}$ |
# 
# The EKF is the *worst* on the predictive score (NLL/step $+12.3$ vs. PF's $2.61$): its mean is badly biased (RMSE $23.9$) while the *observation* predictive variance $S_t=H^2P_t^-+R$ it assigns is moderate, so standardized innovations $|x_t-\hat x_t|/\sqrt{S_t}$ reach ${\sim}30$ across the runs and the Gaussian log-density explodes --- the score is an observation-prediction quantity (innovation over $S_t$), distinct from the *state* posterior width $7.0$ that enters coverage. The root cause is the local-linearization error: linearizing $h(z)=z^2/20$ at a badly biased $m_t^-$ gives both a wrong mean and an understated $S_t$, so large innovations meet overconfident predictive variances. The UKF shows the opposite pathology: near-perfect coverage $0.996$ achieved with width $51.8$ (vs. PF's $10.9$): intervals so wide they cover almost anything, while its RMSE is $71\%$ above PF-5000 --- wide-but-honest rather than wrong-and-confident. Both extremes illustrate why score, RMSE, coverage, and width must be reported jointly. All methods share trajectories (data stream spawned once, per-method particle streams spawned separately), so paired differences vs. PF-5000 are meaningful: $d_{\mathrm{RMSE}}$(UKF$-$PF5000)$=3.21\pm0.09$, $d_{\mathrm{RMSE}}$(PF200$-$PF5000)$=0.11\pm0.09$, $d_{\mathrm{RMSE}}$(PF1000$-$PF5000)$=-0.02\pm0.02$, $d_{\mathrm{NLL}}$(UKF$-$PF5000)$=1.28\pm0.02$ (bootstrap/MC s.e.); PF-1000 vs. PF-5000 is a statistical tie. No numerical failures occurred in any run ($0$ nonfinite estimates or nonpositive variances across all methods and both $R$ settings). An independent PF-5000 re-run on the first trajectory's data gives RMSE $3.922$ vs. $3.912$ for the reported run --- a $0.01$ within-run Monte Carlo fluctuation, the relevant noise scale for same-data comparisons and an order of magnitude below the $0.11$ cross-trajectory s.e.; the two quantities answer different questions. (c) **Posterior shape** (the E4 plot above; the plots below for the dynamic benchmark): the E4 quadrature posterior is bimodal at $\pm1.22$ with mean $0$; the particle cloud (reproduced with $N=5000$) splits between the modes; EKF/UKF Gaussians sit at the prior (gain zero) --- distributional error invisible to RMSE (the exact posterior and both Gaussians have mean exactly $0$; the PF-5000 cloud mean is $\approx0.018$, near-symmetric but not exact; all are RMSE-equivalent to first order, yet only the particle representation carries the bimodal shape). At $t=10,25,50$ of the first trajectory the weighted histograms are skewed/multimodal (the squared observation leaves a sign ambiguity between $\pm\sqrt{20x_t}$ branches whenever both are reachable), while EKF/UKF Gaussians are unimodal by construction; the PF mean can fall *between* mass concentrations where no actual state is likely. RMSE alone cannot see this: two filters with equal RMSE may have completely different posterior shapes, and downstream decisions (mode selection, uncertainty-aware control) depend on the shape. (d) **Degeneracy and cost** (the plots below,the corresponding plot): mean pre-resampling ESS for $N=5000$ is $1707$ ($34\%$ of $N$); resampling triggers on $76.7\%$ of steps; after resampling only $29.8\%$ of selected ancestors are distinct, and $0.033$ steps per run have ESS$<2$ --- finite values, not arithmetic failures, but genuine degeneracy: once a few particles dominate the likelihood (the observation is very informative about $|z|$ but not its sign), resampling duplicates them. Equal post-resampling weights thus do not guarantee diversity: path degeneracy accumulates and mode coverage could be lost entirely if all copies of one sign-branch died. Runtime is linear in $N$ ($6.0$ms $\to$ $62$ms for $200\to5000$); RMSE gains saturate ($4.59\to4.46\to4.48$; PF-1000 vs. PF-5000 paired difference is not significant): beyond $N\approx1000$ the residual differences are dominated by finite-$N$ realization noise and trajectory sampling variation --- the PF carries the full particle cloud, so reporting its mean does not project the filter onto a Gaussian family; no further systematic improvement is detectable at this $J$. (e) **Stress test $R=0.1$** (controlled: the *same* latent trajectories $z$ and the same standard-normal noise draws $\varepsilon$ as the main experiment, $J=30$; only $R$ changes, $x_t=h(z_t)+\sqrt{0.1}\,\varepsilon_t$): the likelihood concentrates into $1/\sqrt{10}$ of the width, so importance weights degenerate further. EKF: RMSE $24.8$, NLL $36.6\pm2.7$ (far off-mode and *more* confident --- state width shrinks to $3.4$ --- so the score explodes); UKF still covers ($0.99$) only by inflating width to $52.0$; PF-200's NLL deteriorates to $5.20\pm0.95$ (per-trajectory mean of occasional likelihood-collapse steps; ESS diagnostics from an *independent* PF run on the same stress data, separate particle seed: ESS mean $37.4$ $=$ $19\%$ of $N$, resampling on $87.5\%$ of steps, ESS$<2$ on $4.9$ steps per run) while PF-5000 stays healthy ($2.36$) and improves in RMSE ($4.20$ vs. $4.48$ at $R=1$). Cross-$R$ paired differences ($R{=}0.1$ minus $R{=}1$, same latent $z$ and noise draws; RMSE point estimates quoted descriptively, significance from paired per-run MSE and NLL diffs): PF-5000 improves on both axes (RMSE $4.48\to4.20$, $d_{\mathrm{RMSE}}=-0.28$ with bootstrap s.e. $0.05$, $5.8$ s.e.; $d_{\mathrm{NLL}}=-0.257\pm0.007$, $37$ paired s.e. --- the sharper likelihood locates $|z|$ more precisely and the larger particle budget stays non-degenerate); PF-200 degrades on *both* axes: NLL $+2.53\pm0.95$ ($2.7$ s.e.) and RMSE $4.59\to5.27$ ($d_{\mathrm{RMSE}}=+0.68$ with paired-bootstrap s.e. $0.26$, $2.6$ s.e.; paired MSE test $t=2.33$, $p{\approx}0.027$) --- at this budget the sharper likelihood overwhelms the 200-particle filter; EKF's NLL explodes ($+24.3\pm2.5$, $10$ s.e.); UKF barely moves. (A statement about this experiment, not a guarantee for arbitrary data or seeds.) Paired differences vs. PF-5000 within the main experiment ($R{=}1$, same trajectories): EKF $d_{\mathrm{RMSE}}=+19.4\pm3.2$, $d_{\mathrm{NLL}}=+9.70\pm0.51$; UKF $+3.21\pm0.09$/$+1.28\pm0.02$; PF-200 $+0.11\pm0.09$/$+0.05\pm0.03$; PF-1000 $-0.02\pm0.02$/$+0.003\pm0.003$ --- PF-1000 vs. PF-5000 is within noise on both metrics; the PF-1000/PF-5000 RMSE ordering flips across $R$ but the gap is within one s.e., so no ordering claim is made. A sharper likelihood penalizes any representation that cannot place mass precisely where the likelihood is large --- the Gaussian filters because they are in the wrong place, the small-$N$ PF because it sometimes has no particle there at all. Zero numerical failures even here.

# **Executed experiment.** Main and stress experiments share latent states and standard-normal observation noise; particle streams are separate.

# In[48]:


import numpy as np, json, math, sys, os, time
MASTER = 2522026
J, T = 30, 100
METHODS = ['ekf', 'ukf', 'pf200', 'pf1000', 'pf5000']


# In[49]:


def h(z):
    return z * z / 20.0


# In[50]:


def gen_std(T, rng, R=1.0):
    """One trajectory from a dedicated data stream. Observation noise is a
    standard-normal draw scaled by sqrt(R), so the R=0.1 stress test shares
    trajectories and draws with R=1."""
    z = np.zeros(T); x = np.zeros(T); vstd = np.zeros(T)
    zp = rng.normal(0, math.sqrt(5.0))
    for t in range(1, T + 1):
        zp = 0.5 * zp + 25 * zp / (1 + zp * zp) + 8 * np.cos(1.2 * t) \
            + rng.normal(0, math.sqrt(10.0))
        z[t - 1] = zp
        vstd[t - 1] = rng.normal(0, 1.0)
        x[t - 1] = zp * zp / 20.0 + math.sqrt(R) * vstd[t - 1]
    return z, x, vstd


# In[51]:


def gen_datasets(J, T, R, data_seed):
    """All J trajectories from one spawned data stream. Returns (z, x, eps)
    where eps are the standard-normal observation-noise draws: x = h(z) +
    sqrt(R)*eps, so any R reuses the same z and eps (controlled comparison)."""
    rng = np.random.default_rng(data_seed)
    zs = np.zeros((J, T)); xs = np.zeros((J, T)); eps = np.zeros((J, T))
    for j in range(J):
        zs[j], xs[j], eps[j] = gen_std(T, rng, R)
    return zs, xs, eps


# In[52]:


def particle_seed(rep, N):
    """Spawned particle-stream seed for repetition `rep`, particle count N.
    Disjoint from every data seed by construction (spawn key differs)."""
    return np.random.SeedSequence(entropy=MASTER, spawn_key=(2, rep, N))


# In[53]:


def run_all(z, x, Ns=(200, 1000, 5000), R=1.0, seed=None, want_particles=True):
    out = {}
    t0 = time.perf_counter()
    out['ekf'] = ekf(T, x, 0.0, 5.0, Q=10.0, R=R)
    out['ekf']['time'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out['ukf'] = ukf(T, x, 0.0, 5.0, Q=10.0, R=R)
    out['ukf']['time'] = time.perf_counter() - t0
    if want_particles:
        for N in Ns:
            t0 = time.perf_counter()
            pf = bootstrap_pf(x, N, 0.0, 5.0, 10.0, R, seed=seed(N)
                              if callable(seed) else seed)
            pf['time'] = time.perf_counter() - t0
            out[f'pf{N}'] = pf
    return out


# In[54]:


def failures(res, kind, N=None):
    """Count numerical failures: non-finite estimates, nonpositive variances
    (Gaussian filters), or degenerate weights (PF)."""
    nf = 0
    if not np.all(np.isfinite(res['m'])):
        nf += int(np.sum(~np.isfinite(res['m'])))
    if kind == 'gauss':
        nf += int(np.sum(~(res['P'] > 0)) if np.all(np.isfinite(res['P']))
                  else T)
    else:
        nf += int(np.sum(~np.isfinite(res['ess'])))
    return nf


# In[55]:


def pooled(zs, est):
    """Assignment RMSE: sqrt(mean over J,T of squared error) + bootstrap SE."""
    se = np.mean((zs - est) ** 2)
    rmse = math.sqrt(se)
    return rmse, se


# In[56]:


def boot_se(per_traj, stat=np.sqrt, B=2000, rng=None):
    rng = rng or np.random.default_rng(0)
    J = len(per_traj)
    idx = rng.integers(0, J, size=(B, J))
    vals = stat(per_traj[idx].mean(axis=1))
    return float(vals.std(ddof=1))


# In[57]:


def main():
    os.makedirs('../results', exist_ok=True); os.makedirs('../fig_src', exist_ok=True)
    ss = np.random.SeedSequence(MASTER)
    # spawn keys: 0 = data stream (z and standard-normal noise, reused for
    # both R settings), 2 = particle streams
    data_seed_R1 = np.random.SeedSequence(entropy=MASTER, spawn_key=(0, 0))
    pseed = particle_seed

    # ---- main experiment R=1 ----
    zs, xs, eps_std = gen_datasets(J, T, 1.0, data_seed_R1)
    agg = {m: dict(mse=[], nll=[], cover=[], width=[], time=[], fails=[])
           for m in METHODS}
    first = None
    for j in range(J):
        res = run_all(zs[j], xs[j], seed=lambda N: particle_seed(j, N))
        if j == 0:
            first = (zs[j], xs[j], res)
        for m in METHODS:
            kind = 'gauss' if m in ('ekf', 'ukf') else 'part'
            r = res[m]
            err = zs[j] - r['m']
            d = dict(mse=float(np.mean(err ** 2)),
                     nll=float(-np.mean(r['logc'])),
                     fails=failures(r, kind))
            if kind == 'gauss':
                d['cover'] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(r['P'])))
                d['width'] = float(np.mean(2 * 1.96 * np.sqrt(r['P'])))
            else:
                lo, hi = r['q025'], r['q975']
                d['cover'] = float(np.mean((zs[j] >= lo) & (zs[j] <= hi)))
                d['width'] = float(np.mean(hi - lo))
            d['time'] = r['time']
            for k in agg[m]:
                agg[m][k].append(d[k])

    summary = {}
    boot_rng = np.random.default_rng(7)
    for m in METHODS:
        mse = np.array(agg[m]['mse'])
        rmse = math.sqrt(mse.mean())
        summary[m] = dict(
            rmse=[rmse, boot_se(mse, rng=boot_rng)],
            nll=[float(np.mean(agg[m]['nll'])),
                 float(np.std(agg[m]['nll'], ddof=1) / math.sqrt(J))],
            cover=[float(np.mean(agg[m]['cover'])), float(np.std(agg[m]['cover'], ddof=1) / math.sqrt(J))],
            width=[float(np.mean(agg[m]['width'])), float(np.std(agg[m]['width'], ddof=1) / math.sqrt(J))],
            time=[float(np.mean(agg[m]['time']))],
            fails=int(sum(agg[m]['fails'])))
        print(m, {k: [round(x, 4) for x in v] if isinstance(v, list) else v
                  for k, v in summary[m].items()})

    # paired differences vs PF-5000 (the strongest method): same trajectories,
    # per-trajectory MSE and NLL differences with bootstrap / MC standard errors
    paired = {}
    a_pf = np.array(agg['pf5000']['mse'])
    for m in METHODS:
        if m == 'pf5000':
            continue
        a_m = np.array(agg[m]['mse'])
        idx = boot_rng.integers(0, J, size=(2000, J))
        d_rmse_boot = np.sqrt(a_m[idx].mean(axis=1)) - np.sqrt(a_pf[idx].mean(axis=1))
        dm = a_m - a_pf
        dn = np.array(agg[m]['nll']) - np.array(agg['pf5000']['nll'])
        paired[m] = dict(
            d_rmse=[float(math.sqrt(a_m.mean()) - math.sqrt(a_pf.mean())),
                    float(d_rmse_boot.std(ddof=1))],
            d_mse=[float(dm.mean()), float(dm.std(ddof=1) / math.sqrt(J))],
            d_nll=[float(dn.mean()), float(dn.std(ddof=1) / math.sqrt(J))])
    summary['paired_vs_pf5000'] = paired
    json.dump(summary, open('../results/f3_main.json', 'w'), indent=1)

    # ---- consistency: EKF/UKF reduce to KF for affine functions ----
    x0 = xs[0]
    lin_f = lambda z, t: 0.7 * z
    lin_fp = lambda z, t: 0.7
    lin_h = lambda z: 2.0 * z
    lin_hp = lambda z: 2.0
    re = ekf(50, x0[:50], 0.2, 1.5, Q=0.3, R=0.8, f=lin_f, fp=lin_fp, hf=lin_h, hp=lin_hp)
    ru = ukf(50, x0[:50], 0.2, 1.5, Q=0.3, R=0.8, f=lin_f, hf=lin_h)
    rk = kf_run(0.7, 2.0, 0.3, 0.8, 0.2, 1.5, x0[:50])
    print("affine-limit max|EKF-KF| m:", np.max(np.abs(re['m'] - rk['m'])),
          "P:", np.max(np.abs(re['P'] - rk['P'])))
    print("affine-limit max|UKF-KF| m:", np.max(np.abs(ru['m'] - rk['m'])),
          "P:", np.max(np.abs(ru['P'] - rk['P'])))

    # ---- posterior shape data: E4 reproduction + dynamic t=10,25,50 ----
    z0 = zs[0]
    def logp(zz):
        return -0.5 * zz ** 2 - 2.0 * (1.0 - 0.5 * zz ** 2) ** 2
    zg = np.linspace(-4, 4, 1601)
    lw = logp(zg); lw -= lw.max()
    Zq = np.trapezoid(np.exp(lw), zg)
    pd = np.exp(lw) / Zq
    # PF reproduction of E4 with N=5000 (own stream)
    rngp = np.random.default_rng(np.random.SeedSequence(entropy=MASTER, spawn_key=(2, 999, 5000)))
    zp = rngp.normal(0, 1, 5000)
    logw = -0.5 * np.log(2 * np.pi * 0.25) - (1.0 - zp ** 2 / 2) ** 2 / (2 * 0.25)
    logw -= logw.max()
    wp = np.exp(logw); wp /= wp.sum()
    # dynamic: particle clouds at t=10,25,50 (spawned stream)
    def pf_with_clouds(x, N, seed_seq, times):
        rng = np.random.default_rng(seed_seq)
        z = rng.normal(0, math.sqrt(5.0), N)
        logw = np.full(N, -math.log(N))
        clouds = {}
        for t in range(T):
            z = f_t(z, t + 1) + rng.normal(0, math.sqrt(10.0), N)
            lw = logw - 0.5 * np.log(2 * math.pi) - (x[t] - z ** 2 / 20) ** 2 / 2
            m_ = lw.max(); lse = m_ + np.log(np.exp(lw - m_).sum())
            logw = lw - lse; w = np.exp(logw)
            if (t + 1) in times:
                clouds[t + 1] = (z.copy(), w.copy())
            ess = 1.0 / np.sum(w ** 2)
            if ess < N / 2:
                u0 = rng.random() / N
                cum = np.cumsum(w); cum[-1] = 1.0
                anc = np.searchsorted(cum, u0 + np.arange(N) / N, side='left').clip(0, N - 1)
                z = z[anc]
                logw = np.full(N, -math.log(N))
        return clouds
    clouds = pf_with_clouds(x0, 5000, np.random.SeedSequence(entropy=MASTER, spawn_key=(2, 1000, 5000)), [10, 25, 50])
    np.savez('../fig_src/f3_post.npz', zg=zg, pd=pd, zp=zp, wp=wp,
             ztrue=z0, x0=x0,
             **{f'cloud{t}': np.stack(clouds[t]) for t in [10, 25, 50]},
             m_ekf=first[2]['ekf']['m'], P_ekf=first[2]['ekf']['P'],
             m_ukf=first[2]['ukf']['m'], P_ukf=first[2]['ukf']['P'],
             m_pf=first[2]['pf5000']['m'], P_pf=first[2]['pf5000']['P'],
             q025=first[2]['pf5000']['q025'], q975=first[2]['pf5000']['q975'])
    # independent large-particle run on same data (different spawned stream)
    pf_ind = bootstrap_pf(x0, 5000, 0.0, 5.0, 10.0, 1.0,
                          seed=particle_seed(9999, 5000))
    r1_ = float(np.sqrt(np.mean((z0 - first[2]['pf5000']['m']) ** 2)))
    r2_ = float(np.sqrt(np.mean((z0 - pf_ind['m']) ** 2)))
    print("independent PF5000 RMSE same data:", r2_, "vs first run:", r1_)
    summary['indep_pf5000_traj0'] = [r1_, r2_]
    json.dump(summary, open('../results/f3_main.json', 'w'), indent=1)

    # ---- (d) degeneracy stats and ESS series for pf5000 across all runs ----
    ess_series, resamp_frac, distinct_frac, ess_lt2 = [], [], [], []
    for j in range(J):
        pf = bootstrap_pf(xs[j], 5000, 0.0, 5.0, 10.0, 1.0,
                          seed=particle_seed(j, 5000))
        ess_series.append(pf['ess'])
        resamp_frac.append(pf['resampled'].mean())
        sel = pf['distinct'][pf['resampled']]
        distinct_frac.append(sel.mean() / 5000 if len(sel) else np.nan)
        ess_lt2.append((pf['ess'] < 2).sum())
    np.savez('../fig_src/f3_ess.npz', ess=np.array(ess_series),
             resamp_frac=np.array(resamp_frac), distinct_frac=np.array(distinct_frac),
             ess_lt2=np.array(ess_lt2))
    print("mean ESS:", np.mean(ess_series), f"({np.mean(ess_series)/5000:.1%} of N)",
          "mean resample frac:", np.mean(resamp_frac),
          "mean distinct ancestor frac (per resampled step):", np.nanmean(distinct_frac),
          "steps with ESS<2 per run:", np.mean(ess_lt2))

    # ---- (e) stress test R=0.1: controlled -- same latent z and same
    # standard-normal noise draws as R=1; only R changes (x = h(z) + sqrt(R)*eps)
    zs2 = zs.copy()
    xs2 = h(zs) + math.sqrt(0.1) * eps_std
    agg2 = {m: dict(mse=[], nll=[], cover=[], width=[], time=[], fails=[]) for m in METHODS}
    for j in range(J):
        res = run_all(zs2[j], xs2[j], R=0.1,
                      seed=lambda N: particle_seed(5000 + j, N))
        for m in METHODS:
            kind = 'gauss' if m in ('ekf', 'ukf') else 'part'
            r = res[m]
            err = zs2[j] - r['m']
            d = dict(mse=float(np.mean(err ** 2)),
                     nll=float(-np.mean(r['logc'])),
                     fails=failures(r, kind))
            if kind == 'gauss':
                d['cover'] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(r['P'])))
                d['width'] = float(np.mean(2 * 1.96 * np.sqrt(r['P'])))
            else:
                lo, hi = r['q025'], r['q975']
                d['cover'] = float(np.mean((zs2[j] >= lo) & (zs2[j] <= hi)))
                d['width'] = float(np.mean(hi - lo))
            d['time'] = r['time']
            for k in agg2[m]:
                agg2[m][k].append(d[k])
    stress = {}
    for m in METHODS:
        mse = np.array(agg2[m]['mse'])
        stress[m] = dict(
            rmse=[math.sqrt(mse.mean()), boot_se(mse, rng=boot_rng)],
            nll=[float(np.mean(agg2[m]['nll'])),
                 float(np.std(agg2[m]['nll'], ddof=1) / math.sqrt(J))],
            cover=[float(np.mean(agg2[m]['cover'])),
                   float(np.std(agg2[m]['cover'], ddof=1) / math.sqrt(J))],
            width=[float(np.mean(agg2[m]['width'])),
                   float(np.std(agg2[m]['width'], ddof=1) / math.sqrt(J))],
            time=[float(np.mean(agg2[m]['time']))],
            fails=int(sum(agg2[m]['fails'])))
        print("stress", m, {k: [round(x, 4) for x in v] if isinstance(v, list) else v
                           for k, v in stress[m].items()})
    # cross-R paired differences (same latent z and noise draws, only R changes):
    # d = metric(R=0.1) - metric(R=1), per trajectory
    cross_R = {}
    xseed = np.random.default_rng(20261118)   # fixed seed for reproducible bootstrap SEs
    for m in METHODS:
        a_hi = np.array(agg2[m]['mse'])
        a_lo = np.array(agg[m]['mse'])
        dm = a_hi - a_lo                       # per-trajectory MSE diff
        dn = np.array(agg2[m]['nll']) - np.array(agg[m]['nll'])
        # paired bootstrap over trajectories: resample indices jointly, RMSE diff per resample
        idx = xseed.integers(0, J, size=(20000, J))
        d_rmse_boot = np.sqrt(a_hi[idx].mean(axis=1)) - np.sqrt(a_lo[idx].mean(axis=1))
        cross_R[m] = dict(
            d_rmse=[float(math.sqrt(a_hi.mean()) - math.sqrt(a_lo.mean())),
                    float(d_rmse_boot.std(ddof=1))],
            d_mse=[float(dm.mean()), float(dm.std(ddof=1) / math.sqrt(J))],
            d_nll=[float(dn.mean()), float(dn.std(ddof=1) / math.sqrt(J))])
    stress['cross_R_paired'] = cross_R
    print("cross-R paired (stress - main):",
          {m: {k: [round(x, 4) for x in v] for k, v in d.items()} for m, d in cross_R.items()})
    # stress degeneracy stats for pf200/pf5000
    for NN in (200, 5000):
        esss, rf, dfr, lt2 = [], [], [], []
        for j in range(J):
            pf = bootstrap_pf(xs2[j], NN, 0.0, 5.0, 10.0, 0.1,
                              seed=particle_seed(7000 + j, NN))
            esss.append(pf['ess']); rf.append(pf['resampled'].mean())
            sel = pf['distinct'][pf['resampled']]
            dfr.append(sel.mean() / NN if len(sel) else np.nan)
            lt2.append((pf['ess'] < 2).sum())
        stress[f'pf{NN}_degen'] = dict(mean_ess=[float(np.mean(esss)), float(np.mean(esss) / NN)],
                                       resamp_frac=float(np.mean(rf)),
                                       distinct_frac=float(np.nanmean(dfr)),
                                       ess_lt2_per_run=float(np.mean(lt2)))
        print(f"stress pf{NN} degeneracy:", stress[f'pf{NN}_degen'])
    json.dump(stress, open('../results/f3_stress.json', 'w'), indent=1)
    print("F3 done")


# In[58]:


if __name__ == '__main__':
    main()


# In[59]:


d = np.load(f'{SRC}/f3_post.npz')
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
for ax, t in zip(axes, [10, 25, 50]):
    zc, wc = d[f'cloud{t}']
    edges = np.linspace(-40, 40, 81)  # width 1.0
    ax.hist(zc, bins=edges, weights=wc, density=True, alpha=.5, label='PF particles (bin width 1.0)')
    mk, Pk = d['m_ekf'][t - 1], d['P_ekf'][t - 1]
    zg = np.linspace(min(zc.min(), mk - 4 * np.sqrt(Pk)), max(zc.max(), mk + 4 * np.sqrt(Pk)), 400)
    ax.plot(zg, stats.norm.pdf(zg, mk, np.sqrt(Pk)), 'r--', lw=1, label='EKF')
    mk, Pk = d['m_ukf'][t - 1], d['P_ukf'][t - 1]
    ax.plot(zg, stats.norm.pdf(zg, mk, np.sqrt(Pk)), 'g-.', lw=1, label='UKF')
    ax.axvline(d['ztrue'][t - 1], color='k', lw=.8)
    ax.set(title=f't={t}', xlabel='z', ylabel='density')
axes[0].legend(fontsize=7)
fig.suptitle('F3: filtering posteriors, first trajectory', y=1.02)
fig.savefig(f'{FIG}/f3_post.png')
plt.close(fig)
display(Image(filename="../fig/f3_post.png"))


# *F3(c): weighted particle histograms and Gaussian approximations at t=10,25,50.*

# In[60]:


d = np.load(f'{SRC}/f3_post.npz')
fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
t = np.arange(100)
axes[0].plot(t, d['ztrue'], 'k-', lw=1, label='true $z_t$')
axes[0].plot(t, d['m_pf'], 'C0-', lw=.9, label='PF-5000 mean')
axes[0].fill_between(t, d['q025'], d['q975'], color='C0', alpha=.25, label='PF 95% band')
axes[0].plot(t, d['m_ekf'], 'C3', lw=.8, alpha=.8, label='EKF')
axes[0].plot(t, d['m_ukf'], 'C2', lw=.8, alpha=.8, label='UKF')
axes[0].set(ylabel='state', title='F3: first trajectory, filters vs truth')
axes[0].legend(fontsize=7, ncol=2)
d2 = np.load(f'{SRC}/f3_ess.npz')
ess = d2['ess']
lines = axes[1].plot(ess.T, color='C0', alpha=.25, lw=.8)
lines[0].set_label('per-run ESS')
axes[1].axhline(2500, color='k', ls=':', lw=1, label='N/2 resampling threshold')
axes[1].set(xlabel='t', ylabel='ESS (PF-5000)', ylim=(0, 5000))
axes[1].legend(fontsize=7)
fig.savefig(f'{FIG}/f3_ess.png')
plt.close(fig)
display(Image(filename="../fig/f3_ess.png"))


# *F3(d): first-trajectory estimates and pre-resampling ESS across all 30 trajectories.*

# In[61]:


main = json.load(open('../results/f3_main.json'))
stress = json.load(open('../results/f3_stress.json'))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for res, tag in [(main, 'R=1'), (stress, 'R=0.1')]:
    Ns = {'ekf': 1, 'ukf': 3, 'pf200': 200, 'pf1000': 1000, 'pf5000': 5000}
    mk = ['o', 's', '^', 'v', 'D']
    for meth, mkr in zip(Ns, mk):
        axes[0].errorbar(res[meth]['time'][0], res[meth]['rmse'][0],
                         yerr=res[meth]['rmse'][1], marker=mkr, ms=4, ls='none',
                         label=f"{meth} ({tag})" if tag == 'R=1' else None)
        axes[1].errorbar(res[meth]['time'][0], res[meth]['nll'][0],
                         yerr=res[meth]['nll'][1], marker=mkr, ms=4, ls='none',
                         label=f"{meth} ({tag})" if tag == 'R=1' else None)
        if tag == 'R=0.1':
            axes[0].plot(res[meth]['time'][0], res[meth]['rmse'][0], marker=mkr, ms=4,
                         ls='none', color=f'C{list(Ns).index(meth)}', mfc='none')
            axes[1].plot(res[meth]['time'][0], res[meth]['nll'][0], marker=mkr, ms=4,
                         ls='none', color=f'C{list(Ns).index(meth)}', mfc='none')
axes[0].set(xscale='log', xlabel='runtime per trajectory (s)', ylabel='RMSE',
            title='F3(e): accuracy vs cost')
axes[1].set(xscale='log', xlabel='runtime per trajectory (s)', ylabel='NLL/step',
            title='F3(e): log score vs cost')
axes[0].legend(fontsize=7)
fig.savefig(f'{FIG}/f3_cost.png')
plt.close(fig)
display(Image(filename="../fig/f3_cost.png"))


# *F3(d,e): RMSE and predictive NLL versus runtime, measured in this notebook execution.*

# # Part G. Synthesis and Research Extension

# ## G1 One framework, different objectives

# | Method      | Target                        | Repr.                 | Exact when                          | Approximation                          | Cost / diagnostic                         |
# |:------------|:------------------------------|:----------------------|:------------------------------------|:---------------------------------------|:------------------------------------------|
# | Forward     | $p(x_{1:T})$                  | $\alpha_t$ ($K$)      | always (HMM)                        | none                                   | $O(K^2T)$; $\sum_i f_{t,i}=1$             |
# | Fwd--bwd    | $\gamma_t,\xi_t$              | $\alpha,\beta$ ($2K$) | always                              | none                                   | $O(K^2T)$; $\sum_j\xi=\gamma$             |
# | Viterbi     | $\arg\max_z p(z_{1:T}\mid x)$ | $\delta_t,\psi_t$     | always                              | none                                   | $O(K^2T)$; path prob. check               |
# | Baum--Welch | $\hat\theta$                  | counts $\gamma,\xi$   | EM stationary pt                    | local optima only                      | iters$\times O(K^2T)$; $\ell$ nondecrease |
# | KF (LLSE)   | affine-optimal $\hat z$       | $(m_t,P_t)$           | linear model, $2$nd moments only    | none (in class)                        | $O(T)$; orthogonality                     |
# | KF (Bayes)  | $p(z_t\mid x_{1:t})$          | $\mathcal N(m_t,P_t)$ | linear *Gaussian*                   | none                                   | $O(T)$; NEES $\sim\chi^2_1$               |
# | KF (VI)     | $\arg\max_q \mathrm{ELBO}$    | $q=\mathcal N(m,s^2)$ | Gaussian family $\supset$ posterior | none (tight at opt.)                   | $O(T)$; KL gap $=0$                       |
# | EKF         | approx. filter                | $(m_t,P_t)$           | affine $f,h$                        | linearization of $f,h$ at means        | $O(T)$; biased innovation                 |
# | UKF         | approx. filter                | $(m_t,P_t)$           | affine $f,h$                        | sigma-pt moments + Gaussian regression | $O(T)$; wide intervals                    |
# | PF          | approx. filter                | $\{z^{(i)},w^{(i)}\}$ | $N\to\infty$                        | Monte Carlo                            | $O(NT)$; ESS collapse                     |
# 
# Judgments (with qualifications): (a) *False*. D1 derives the same recursion from projections and second moments alone; Gaussianity is needed only for the stronger *distributional* statements of D2 (posterior equals $\mathcal N(m_t,P_t)$, MMSE among all estimators, $\chi^2$ calibration). Counterexample: any linear model with non-Gaussian noise has the identical affine-optimal recursion. (b) *False*. As D3 shows, maximizing an ELBO over a family containing the exact posterior is exact (the bound is tight at the optimum --- here the conjugate Gaussian model). VI is approximate exactly when the family or surrogate prior excludes the truth. (c) *False*. E4 is the counterexample: the posterior is bimodal with modes $\pm\sqrt{3/2}$; a single scalar state can carry any mixture shape once the observation is a nonlinear function of it. (d) *False*. E4(c): the UKF's predictive observation moments $\mu=1/2$, $S=3/4$ are *exactly* the prior-predictive moments, yet its posterior (no update, $P=1$) is completely wrong (true variance $1.246$, bimodal). Matching moments of the marginal of $x$ does not constrain the conditional $p(z\mid x)$. (e) *False in general*. Reported variance is an ex-ante average; realized error is ex-post. F2: the $Q{=}0$ misspecified filter reports smaller $P_t$ than the correct filter on every step while its realized squared error is $9\times$ larger. A smaller variance reflects honest calibration only if the model is correct; otherwise it measures confidence, not accuracy.

# ## G2 Research note: switching dynamics (track R1)

# **Model and hypothesis.** A scalar linear-Gaussian state whose coefficients are modulated by a two-state Markov chain: $s_t\in\{1,2\}$ Markov with $P=\begin{pmatrix}0.95&0.05\\0.05&0.95\end{pmatrix}$, $\Pr(s_1=1)=0.7$; $z_t\mid s_t,z_{t-1}\sim\mathcal N(a_{s_t}z_{t-1},Q_{s_t})$ with $(a_1,Q_1)=(0.99,0.01)$ (calm) and $(a_2,Q_2)=(-0.99,0.5)$ (wild, sign-flipping); $x_t\mid z_t\sim\mathcal N(z_t,1)$; $z_0\sim\mathcal N(0,1)$ independent of $s_1$; all noises mutually independent. Hypothesis: Rao--Blackwellizing the scalar state (sampling only modes, carrying one exact KF per particle) strictly dominates a joint bootstrap PF at equal particle budget on mode accuracy *and* state RMSE, because the conditional posterior $p(z_{1:t}\mid s_{1:t},x_{1:t})$ is Gaussian and can be integrated exactly --- per-step Monte Carlo sampling then covers only the *mode* ($\{1,2\}$) rather than the joint (state, mode) space: the continuous state and its transition noise are integrated analytically by the inner KF instead of being sampled. **Derivation.** Conditional on a full mode path $s_{1:t}$, the model is a time-varying scalar KF, so $p(z_t\mid s_{1:t},x_{1:t})=\mathcal N(m_t^{s},P_t^{s})$ with the usual predict/update recursions using $a_{s_t},Q_{s_t}$. Marginalizing states, the incremental weight of a mode path is exactly the one-step predictive likelihood $\Pr(s_t\mid s_{t-1})\,\mathcal N\bigl(x_t;\,m_t^{s,-},\,P_t^{s,-}+R\bigr)$, so the RBPF propagates $(s^{(i)},m^{(i)},P^{(i)})$, samples $s_t\mid s_{t-1}^{(i)}$ from the transition prior, runs the exact KF step, and reweights by the scalar predictive density. The exact joint filter $p(z_t\mid x_{1:t})$ is a mixture over *mode histories*: after $t$ steps it has up to $2^t$ Gaussian components (each history carrying its own $(m,P)$), growing without bound --- the approximation problem is precisely the collapse of this mixture. A GPB2-style alternative merges components sharing the current mode (2 components at each step), paying moment-matching error per merge; the RBPF instead keeps a random $N$-component subsample and pays Monte Carlo error per step. **Pilot experiment.** $J=50$ trajectories, $T=200$; RBPF and joint (naive) PF at $N=500$ with separate particle streams per method, systematic resampling at ESS $<N/2$; GPB2-style 2-component mixture bank (moment-matched merge, *not* exact --- see failure modes). All methods share data streams (master seed 2522026); RMSE pooled over $(j,t)$ with bootstrap s.e., differences *paired* on shared trajectories:
# 
# |              |    state RMSE     |   mode accuracy   |     NLL/step      |
# |:-------------|:-----------------:|:-----------------:|:-----------------:|
# | RBPF-500     | $0.6078\pm0.0127$ | $0.8730\pm0.0108$ | $1.7300\pm0.0130$ |
# | joint PF-500 | $0.6119\pm0.0120$ | $0.8727\pm0.0106$ | $1.7336\pm0.0133$ |
# | mixture bank | $0.6082\pm0.0120$ | $0.8754\pm0.0104$ | $1.7305\pm0.0130$ |
# 
# ![R1 pilot: first-trajectory state and mode estimates.](attachment:r1_note.png)
# 
# **Interpretation.** At this operating point the hypothesized joint dominance (strictly better on *both* mode accuracy and state RMSE) is *not* supported: paired differences vs. RBPF are $d_{\mathrm{RMSE}}$(naive$-$rbpf)$\,=+0.0041\pm0.0015$ ($2.8$ paired s.e. --- a small but real RBPF advantage on state RMSE) while $d_{\mathrm{mode\ acc}}$(naive$-$rbpf)$\,=-0.0003\pm0.0021$ ($0.1$ s.e., no difference); the bank is statistically indistinguishable from the RBPF on both ($d_{\mathrm{RMSE}}=+0.0004\pm0.0005$, $0.7$ s.e.; $d_{\mathrm{mode\ acc}}=+0.0024\pm0.0014$, $1.7$ s.e.) and beats the naive PF on state RMSE ($d=+0.0038\pm0.0015$, $2.6$ s.e.). The reason is informative: with $R=1$ and $Q_2=0.5$, the state is observed well enough that the Rao--Blackwellized variance reduction is small relative to the shared uncertainty about the *mode* (all methods sit near ${\approx}0.87$ mode accuracy --- the binding constraint). The classical RBPF advantage grows when the sampled and integrated subspaces decouple more strongly (longer memory, higher-dimensional states, or smaller $R$ where the analytic KF step captures likelihood curvature the bootstrap proposal misses --- cf. F3(e), where the concentrated likelihood is exactly what hurts the joint PF). **Failure modes.** (i) RBPF degeneracy on the *mode* space: if the observation strongly identifies the state but not the mode, all weight concentrates on few mode paths (across the 50 RBPF runs, on average $2.2\%$ of steps have pre-resampling ESS${}<N/10$ and the minimum ESS is $8$ out of $N=500$; the naive joint PF is similar at $3.1\%$ but its minimum ESS drops to $1.8$); resampling then copies entire mode histories and the mixture-of-KFs loses mode-memory diversity --- the analogue of F3(d)'s ancestor collapse. (ii) The mixture bank is *approximate*: GPB2 merging moment-matches away mode-history information. With sticky transitions ($P_{ii}=0.95$) the 2-component collapse is nearly lossless here --- against the unmerged $2^t$-component exact filter over the first $T=10$ steps (one trajectory, deviation taken as the max over *all* steps $1{\le}t{\le}10$) the deviation is $\max_t|m^{\mathrm{bank}}_t-m^{\mathrm{exact}}_t|=8.8\times10^{-3}$, $\max_t|P^{\mathrm{bank}}_t-P^{\mathrm{exact}}_t|=8.7\times10^{-3}$ (terminal $t{=}10$: $3.9\times10^{-3}$, $6.5\times10^{-3}$) --- small but not zero, and only verified for one trajectory and $T=10$; if the chain alternated rapidly the pruned history would carry real information and the bank's NLL would degrade. (iii) Cost (measured, s/trajectory): RBPF $0.87$, naive joint PF $0.71$, bank $0.0028$ --- the RBPF is *slower* than the naive PF at equal $N$ here, because its per-particle exact-KF inner loop (500 sequential scalar filter steps per update) dominates the naive PF's single transition/weight pair; the bank is ${\approx}300\times$ faster than both; its error vs. the exact mixture is small on this model but not zero (failure mode (ii)). An equal-*cost* comparison would give the RBPF fewer particles; whether its small ($2.8$ paired s.e.) RMSE advantage survives at matched cost is an open question, not tested here. Limitations: single parameter point, $J=50$, no smoothing, no parameter learning.

# **End of research note. Executable implementation and pilot outputs follow.**
# 
# ESS applies only to particle methods. The deterministic mixture bank has no particle weights, so its min_ess=None (null in JSON) means "not applicable". This diagnostic is reported only for particle methods.

# In[62]:


import numpy as np, json, sys, os, time, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MASTER = 2522026
a = np.array([0.99, -0.99])
Q = np.array([0.01, 0.5])
R = 1.0
Ptrans = np.array([[0.95, 0.05], [0.05, 0.95]])
pi_s = np.array([0.7, 0.3])
m0, P0 = 0.0, 1.0


# In[63]:


def gen_switch(T, rng):
    # s_1 ~ pi_s, then Markov transitions; z_t given mode as in the model
    s = np.zeros(T, int); z = np.zeros(T); x = np.zeros(T)
    zp = rng.normal(m0, np.sqrt(P0))
    for t in range(T):
        if t == 0:
            sp = rng.choice(2, p=pi_s)      # s_1 ~ pi_s (not via a hidden s_0)
        else:
            sp = rng.choice(2, p=Ptrans[sp])
        zp = a[sp] * zp + rng.normal(0, np.sqrt(Q[sp]))
        s[t] = sp; z[t] = zp
        x[t] = zp + rng.normal(0, np.sqrt(R))
    return s, z, x


# In[64]:


def kf_step(m, P, xt, as_, Qs, R=R, miss=False):
    mp = as_ * m; Pp = as_ ** 2 * P + Qs
    if miss:
        return mp, Pp, 0.0
    S = Pp + R; K = Pp / S
    e = xt - mp
    logc = -0.5 * (np.log(2 * np.pi * S) + e * e / S)
    return mp + K * e, (1 - K) ** 2 * Pp + K ** 2, logc


# In[65]:


def rbpf(x, N, rng):
    """Rao-Blackwellized PF: sample modes, Kalman-update the scalar state."""
    S = np.array([rng.choice(2, p=pi_s) for _ in range(N)]) if False else rng.choice(2, p=pi_s, size=N)
    m = np.full(N, m0); P = np.full(N, P0)
    logw = np.full(N, -np.log(N))
    T = len(x)
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)),
               logc=np.zeros(T), ess=np.zeros(T))
    for t in range(T):
        # s_1 ~ pi_s; s_t | s_{t-1} ~ Ptrans for t >= 2 (no extra t=0 transition)
        if t > 0:
            S = np.array([rng.choice(2, p=Ptrans[si]) for si in S])
        logc_i = np.zeros(N)
        for i in range(N):
            m[i], P[i], lc = kf_step(m[i], P[i], x[t], a[S[i]], Q[S[i]])
            logc_i[i] = lc
        lw = logw + logc_i
        mx = lw.max(); lse = mx + np.log(np.exp(lw - mx).sum())
        logw = lw - lse; w = np.exp(logw)
        out['logc'][t] = lse
        out['m'][t] = float(np.sum(w * m)); out['P'][t] = float(np.sum(w * (m - out['m'][t]) ** 2 + w * P))
        out['P'][t] = float(np.sum(w * (P + (m - out['m'][t]) ** 2)))
        out['mode_prob'][t] = [float(np.sum(w * (S == 0))), float(np.sum(w * (S == 1)))]
        out['ess'][t] = 1.0 / np.sum(w ** 2)
        if out['ess'][t] < N / 2:
            u0 = rng.random() / N
            cum = np.cumsum(w); cum[-1] = 1.0
            anc = np.searchsorted(cum, u0 + np.arange(N) / N, side='left').clip(0, N - 1)
            S, m, P = S[anc], m[anc], P[anc]
            logw = np.full(N, -np.log(N))
    return out


# In[66]:


def naive_pf(x, N, rng):
    T = len(x)
    s = rng.choice(2, p=pi_s, size=N)
    z = rng.normal(m0, np.sqrt(P0), N)
    logw = np.full(N, -np.log(N))
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)),
               logc=np.zeros(T), ess=np.zeros(T))
    for t in range(T):
        if t > 0:
            s = np.array([rng.choice(2, p=Ptrans[si]) for si in s])
        z = a[s] * z + rng.normal(0, np.sqrt(Q[s]))
        lw = logw - 0.5 * np.log(2 * np.pi * R) - (x[t] - z) ** 2 / (2 * R)
        mx = lw.max(); lse = mx + np.log(np.exp(lw - mx).sum())
        logw = lw - lse; w = np.exp(logw)
        out['logc'][t] = lse
        out['m'][t] = float(np.sum(w * z))
        out['P'][t] = float(np.sum(w * (z - out['m'][t]) ** 2))
        out['mode_prob'][t] = [float(np.sum(w * (s == 0))), float(np.sum(w * (s == 1)))]
        out['ess'][t] = 1.0 / np.sum(w ** 2)
        if out['ess'][t] < N / 2:
            u0 = rng.random() / N
            cum = np.cumsum(w); cum[-1] = 1.0
            anc = np.searchsorted(cum, u0 + np.arange(N) / N, side='left').clip(0, N - 1)
            s, z = s[anc], z[anc]
            logw = np.full(N, -np.log(N))
    return out


# In[67]:


def mixture_kf_bank(x, rng=None, collapse=True, n_comp=2):
    """Deterministic per-mode-history mixture, collapsed after every step to
    two components by moment-matching within each current mode: a GPB2-style
    approximation, not an exact filter (component histories are forgotten)."""
    T = len(x)
    # components: (w, m, P, s)
    comps = [(pi_s[i], m0, P0, i) for i in range(2)]
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)), logc=np.zeros(T))
    for t in range(T):
        new = []
        for (w_, m_, P_, s_) in comps:
            for j in range(2):
                mn, Pn, lc = kf_step(m_, P_, x[t], a[j], Q[j])
                wj = w_ * pi_s[j] * np.exp(lc) if t == 0 else w_ * Ptrans[s_, j] * np.exp(lc)
                new.append((wj, mn, Pn, j))
        tot = sum(c[0] for c in new)
        out['logc'][t] = np.log(tot)
        new = [(w_ / tot, m_, P_, s_) for (w_, m_, P_, s_) in new]
        # merge per current mode j
        merged = []
        for j in range(2):
            sel = [c for c in new if c[3] == j]
            wj = sum(c[0] for c in sel)
            mj = sum(c[0] * c[1] for c in sel) / wj
            Pj = sum(c[0] * (c[2] + (c[1] - mj) ** 2) for c in sel) / wj
            merged.append((wj, mj, Pj, j))
        comps = merged
        mtot = sum(c[0] * c[1] for c in comps)
        out['m'][t] = mtot
        out['P'][t] = sum(c[0] * (c[2] + (c[1] - mtot) ** 2) for c in comps)
        out['mode_prob'][t] = [comps[0][0], comps[1][0]]
    return out


# In[68]:


def main():
    os.makedirs('../fig', exist_ok=True)
    T, J = 200, 50
    ss = np.random.SeedSequence(MASTER)
    data_key, rbpf_key, naive_key = ss.spawn(3)
    data_rng = np.random.default_rng(data_key)
    agg = {k: dict(mse=[], mode_acc=[], nll=[], time=[], ess_lt_N10=[],
                   ess_min=[]) for k in ['rbpf', 'naive', 'bank']}
    first = None
    for j in range(J):
        s, z, x = gen_switch(T, data_rng)
        t0 = time.perf_counter(); rr = rbpf(x, 500, np.random.default_rng(rbpf_key.spawn(1)[0])); tr = time.perf_counter() - t0
        t0 = time.perf_counter(); rn = naive_pf(x, 500, np.random.default_rng(naive_key.spawn(1)[0])); tn = time.perf_counter() - t0
        t0 = time.perf_counter(); rb = mixture_kf_bank(x); tb = time.perf_counter() - t0
        if j == 0:
            first = (s, z, x, rr, rn, rb)
        for name, r, tt in [('rbpf', rr, tr), ('naive', rn, tn), ('bank', rb, tb)]:
            agg[name]['mse'].append(float(np.mean((z - r['m']) ** 2)))
            agg[name]['mode_acc'].append(float(np.mean(r['mode_prob'].argmax(1) == s)))
            agg[name]['nll'].append(float(-np.mean(r['logc'])))
            agg[name]['time'].append(tt)
            if 'ess' in r:
                agg[name]['ess_lt_N10'].append(float(np.mean(r['ess'] < 500 / 10)))
                agg[name]['ess_min'].append(float(r['ess'].min()))
            else:
                agg[name]['ess_lt_N10'].append(0.0); agg[name]['ess_min'].append(float('nan'))
    # pooled RMSE (assignment definition) + trajectory bootstrap SE
    boot = np.random.default_rng(11)
    summary = {}
    mse = {k: np.array(agg[k]['mse']) for k in agg}
    for name in agg:
        idx = boot.integers(0, J, size=(2000, J))
        v = np.sqrt(mse[name][idx].mean(axis=1))
        summary[name] = dict(
            rmse=[float(np.sqrt(mse[name].mean())), float(v.std(ddof=1))],
            mode_acc=[float(np.mean(agg[name]['mode_acc'])),
                      float(np.std(agg[name]['mode_acc'], ddof=1) / np.sqrt(J))],
            nll=[float(np.mean(agg[name]['nll'])),
                 float(np.std(agg[name]['nll'], ddof=1) / np.sqrt(J))],
            time_s=[float(np.mean(agg[name]['time']))],
            frac_steps_ess_lt_N10=[float(np.mean(agg[name]['ess_lt_N10']))],
            min_ess=[float(np.nanmin(agg[name]['ess_min']))
                     if not np.all(np.isnan(agg[name]['ess_min'])) else None])
        print(name, {k: [round(y, 4) if y is not None else None for y in x]
                     if isinstance(x, list) else (round(x, 4) if x is not None else None)
                     for k, x in summary[name].items()})
    # paired differences (shared trajectories)
    for a_, b_ in [('naive', 'rbpf'), ('bank', 'rbpf'), ('naive', 'bank')]:
        d = mse[a_] - mse[b_]
        idx = boot.integers(0, J, size=(2000, J))
        db = np.sqrt(mse[a_][idx].mean(axis=1)) - np.sqrt(mse[b_][idx].mean(axis=1))
        summary[f'd_{a_}_minus_{b_}'] = dict(
            d_rmse=[float(np.sqrt(mse[a_].mean()) - np.sqrt(mse[b_].mean())),
                    float(db.std(ddof=1))],
            d_nll=[float(np.mean(np.array(agg[a_]['nll']) - np.array(agg[b_]['nll']))),
                   float(np.std(np.array(agg[a_]['nll']) - np.array(agg[b_]['nll']), ddof=1) / math.sqrt(J))],
            d_mode_acc=[float(np.mean(np.array(agg[a_]['mode_acc']) - np.array(agg[b_]['mode_acc']))),
                        float(np.std(np.array(agg[a_]['mode_acc']) - np.array(agg[b_]['mode_acc']), ddof=1) / math.sqrt(J))])
        print(f'd({a_}-{b_})', summary[f'd_{a_}_minus_{b_}'])
    # exact small-T reference: unmerged component tree, T=10, same pi_s init;
    # bank deviation = max over ALL steps t=1..Tex (not just the terminal one)
    s0, z0, x0 = first[0], first[1], first[2]
    Tex = 10
    comps = [(pi_s[i], m0, P0, i) for i in range(2)]
    mex_t = np.zeros(Tex); Pex_t = np.zeros(Tex)
    for t in range(Tex):
        newc = []
        for (w_, m_, P_, s_) in comps:
            for j in range(2):
                mn, Pn, lc = kf_step(m_, P_, x0[t], a[j], Q[j])
                wj = w_ * pi_s[j] * np.exp(lc) if t == 0 else w_ * Ptrans[s_, j] * np.exp(lc)
                newc.append((wj, mn, Pn, j))
        tot = sum(c[0] for c in newc)
        comps = [(w_ / tot, m_, P_, s_) for (w_, m_, P_, s_) in newc]
        mex_t[t] = sum(c[0] * c[1] for c in comps)
        Pex_t[t] = sum(c[0] * (c[2] + (c[1] - mex_t[t]) ** 2) for c in comps)
    rb10 = mixture_kf_bank(x0[:Tex])
    summary['bank_vs_exact_T10'] = dict(
        max_dm=float(np.max(np.abs(rb10['m'][:Tex] - mex_t))),
        max_dP=float(np.max(np.abs(rb10['P'][:Tex] - Pex_t))),
        terminal_dm=float(abs(rb10['m'][Tex - 1] - mex_t[-1])),
        terminal_dP=float(abs(rb10['P'][Tex - 1] - Pex_t[-1])))
    print('bank vs unmerged exact (T=10, max over steps):', summary['bank_vs_exact_T10'])
    json.dump(summary, open('../results/r1_results.json', 'w'), indent=1)
    s, z, x, rr, rn, rb = first
    np.savez('../fig_src/r1.npz', s=s, z=z, x=x,
             m_rbpf=rr['m'], P_rbpf=rr['P'], m_naive=rn['m'],
             m_bank=rb['m'], P_bank=rb['P'],
             mp_rbpf=rr['mode_prob'], mp_bank=rb['mode_prob'])
    print("R1 done")


# In[69]:


if __name__ == '__main__':
    main()


# In[70]:


d = np.load(f'{SRC}/r1.npz')
T = len(d['z'])
fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
t = np.arange(T)
axes[0].plot(t, d['z'], 'k-', lw=1, label='true $z_t$')
axes[0].plot(t, d['m_rbpf'], 'C0-', lw=.9, label='RBPF-500')
axes[0].fill_between(t, d['m_rbpf'] - 1.96 * np.sqrt(d['P_rbpf']),
                     d['m_rbpf'] + 1.96 * np.sqrt(d['P_rbpf']), color='C0', alpha=.25)
axes[0].plot(t, d['m_naive'], 'C3-', lw=.9, alpha=.8, label='joint PF-500')
axes[0].plot(t, d['m_bank'], 'C2--', lw=.9, alpha=.9, label='2-comp. mixture')
axes[0].set(ylabel='state', title='R1 pilot: switching scalar KF, first trajectory')
axes[0].legend(fontsize=7, ncol=2)
axes[1].step(t, d['s'], 'k-', lw=1, where='post', label='true mode')
axes[1].plot(t, d['mp_rbpf'][:, 1], 'C0-', lw=.9, label='RBPF $P(s_t{=}2|x)$')
axes[1].plot(t, d['mp_bank'][:, 1], 'C2--', lw=.9, label='mixture $P(s_t{=}2|x)$')
axes[1].set(ylabel='mode 2 prob.', xlabel='t')
axes[1].legend(fontsize=7)
fig.savefig(f'{FIG}/r1_switch.png')
plt.close(fig)

display(Image(filename="../fig/r1_switch.png"))


# *G2/R1: first trajectory, scalar estimates and uncertainty, and filtered mode probabilities.*

# ## Final numerical checks

# In[71]:


f1_check = json.load(open("../results/f1_results.json"))
for dataset in f1_check["datasets"]:
    for curve in dataset["curves"]:
        assert np.all(np.diff(curve) >= -1e-7)
f3_check = json.load(open("../results/f3_stress.json"))
for method in ("ekf", "ukf", "pf200", "pf1000", "pf5000"):
    assert f3_check[method]["fails"] == 0
vi_check = json.load(open("../results/f2_vi.json"))
assert abs(vi_check["identity_gap"]) < 1e-12
assert abs(vi_check["vi"]["Q0.25_full_filter"]["max_dm"]) < 1e-12
print("All 25 EM curves are monotone; all stress filters report zero numerical failures.")
print("KF/VI and evidence-ELBO-KL checks passed.")
print("Generated results:", sorted(p.name for p in Path("../results").glob("*.json")))

