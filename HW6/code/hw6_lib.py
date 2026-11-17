"""
HW6 core library: self-implemented inference recursions.

HMM forward / scaled forward / backward / Viterbi / Baum-Welch,
scalar Kalman filter (innovation form), scalar Gaussian VI update,
EKF / 3-point UKF / bootstrap particle filter, quadrature tools.

Only numpy / scipy.optimize / matplotlib are used; all recursions are
implemented from scratch.
"""
import numpy as np
from scipy.optimize import minimize

# ----------------------------------------------------------------------
# Part B: HMM machinery (pi: (K,), A: (K,K) row-stochastic, B: (K,M))
# ----------------------------------------------------------------------

def hmm_forward(pi, A, B, x):
    """Unscaled alpha_t(i) = p(x_{1:t}, z_t = i); returns (alpha, c) with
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


def hmm_loglik(pi, A, B, x):
    _, c = hmm_forward(pi, A, B, x)
    return float(np.sum(np.log(c)))


def hmm_bw_train(seqs, K, M, pi0, A0, B0, max_iter=100, tol=1e-6):
    """Unregularized Baum-Welch over a list of sequences (independent
    restarts of the chain). Stops when (ll_old - ll_new)/max(1,|ll_old|) <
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


def hmm_best_permutation(B_learn, B_true):
    """Global label permutation minimizing ||B_perm - B_true||_F (rows of B
    relabelled). Returns perm with learned_label -> true_label."""
    from itertools import permutations
    best, bp = np.inf, None
    for p in permutations(range(B_learn.shape[0])):
        d = np.linalg.norm(B_learn[list(p)] - B_true, 'fro')
        if d < best:
            best, bp = d, list(p)
    return bp


# ----------------------------------------------------------------------
# Part D: scalar Kalman filter (innovation form) and Gaussian VI update
# ----------------------------------------------------------------------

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


def vi_update(m_, P_, h, R, xt):
    """Exact scalar Gaussian VI / stationary solution of the ELBO with exact
    predictive N(m_, P_): identical to the KF update. Returns (m, s2)."""
    S = h * h * P_ + R
    K = P_ * h / S
    return m_ + K * (xt - h * m_), P_ * (1 - h * K)


def elbo_gauss(m, s2, m_, P_, h, R, xt):
    """L(q) = E_q[log N(x_t; h z, R)] - KL(q || N(m_, P_)), full constants."""
    Eres = (xt - h * m) ** 2 + h * h * s2           # E[(x - hz)^2]
    lik = -0.5 * np.log(2 * np.pi * R) - Eres / (2 * R)
    kl = 0.5 * (np.log(P_ / s2) + (s2 + (m - m_) ** 2) / P_ - 1.0)
    return lik - kl


# ----------------------------------------------------------------------
# Part E: nonlinear filters for
#   z_t = f_t(z_{t-1}) + w_t,  x_t = h(z_t) + v_t
# ----------------------------------------------------------------------

def f_t(z, t):
    return 0.5 * z + 25 * z / (1 + z * z) + 8 * np.cos(1.2 * t)


def fprime(z, t):
    return 0.5 + 25 * (1 - z * z) / (1 + z * z) ** 2


def hfun(z):
    return z * z / 20.0


def hprime(z):
    return z / 10.0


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


def ukf_weights(alpha=1.0, beta=2.0, kappa=0.0):
    lam = alpha * alpha * (1 + kappa) - 1
    c = 1 + lam
    Wm = np.array([lam / c, 1 / (2 * c), 1 / (2 * c)])
    Wc = np.array([lam / c + 1 - alpha * alpha + beta, 1 / (2 * c), 1 / (2 * c)])
    return lam, c, Wm, Wc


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


def systematic_resample(W, u0, rng):
    """Systematic resampling; returns ancestor indices."""
    N = len(W)
    pos = u0 + np.arange(N) / N
    cum = np.cumsum(W)
    cum[-1] = 1.0
    return np.searchsorted(cum, pos, side='left').clip(0, N - 1)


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


def weighted_quantiles(z, w, qs):
    """Weighted equal-tailed quantiles (inverse CDF with linear interp)."""
    idx = np.argsort(z)
    zs, ws = z[idx], w[idx]
    cw = np.cumsum(ws)
    cw /= cw[-1]
    return [float(np.interp(q, cw, zs)) for q in qs]


def gauss_ll(xt, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (xt - mean) ** 2 / var)
