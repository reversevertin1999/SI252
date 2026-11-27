"""Vectorised stochastic-bandit learners and simulator for SI252 HW7.

Every learner runs M independent repetitions in parallel; all state arrays
have a leading repetition axis of length M.  Information flow is one-way:

    learner.act(t)          -> arm indices for round t, computed from the learner's
                               own state (a summary of the observed history) and
                               its own random stream only
    learner.observe(t,a,y)  -> state update from the realised rewards

The true means mu are known only to simulate(), which generates rewards from
pre-drawn uniforms U[r, a, n] (the n-th pull of arm a in repetition r) and
scores pseudo-regret.  Learners never receive mu, the best arm, the gaps, or U.
Rounds are 1-based: forced initialisation occupies rounds 1..K.
"""
import math

import numpy as np

Z95 = 1.959963984540054          # 97.5% standard-normal quantile


# ---------------------------------------------------------------------------
# Numerical primitives (shared by Part F and the learners)
# ---------------------------------------------------------------------------
def softmax_policy(theta):
    """Row-wise numerically stable softmax; theta: (..., K) -> probabilities."""
    z = theta - theta.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax(theta):
    """Row-wise log softmax computed without forming exp of large numbers."""
    z = theta - theta.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def ucb_index(mu_hat, n, t):
    """UCB1 index mu_hat + sqrt(2 log t / n); t is the current 1-based round."""
    return mu_hat + np.sqrt(2.0 * math.log(t) / n)


def beta_posterior(s, n, u0=1.0, v0=1.0):
    """Beta(u0 + s, v0 + n - s): posterior after s successes in n pulls."""
    return u0 + s, v0 + n - s


def sample_categorical(p, rng):
    """One draw per row of p (M, K) from Categorical(p) using one uniform per row."""
    c = rng.random(p.shape[0])
    return np.minimum((c[:, None] > np.cumsum(p, axis=1)).sum(axis=1), p.shape[1] - 1)


# ---------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------
class BanditLearner:
    """Pull counts N and reward sums S per repetition; empirical-best recommendation."""

    name = "base"

    def __init__(self, M, K):
        self.M, self.K = M, K
        self.N = np.zeros((M, K), dtype=np.int64)
        self.S = np.zeros((M, K))
        self.rng = None                      # action randomisation stream (injected)
        self.diag = {}                       # running invariant diagnostics

    @property
    def mu_hat(self):
        return self.S / np.maximum(self.N, 1)

    def _update_counts(self, a, y):
        rows = np.arange(self.M)
        self.N[rows, a] += 1
        self.S[rows, a] += y

    def checkpoint(self):
        return {}

    def act(self, t):
        raise NotImplementedError

    def observe(self, t, a, y, forced=False):
        self._update_counts(a, y)


class EpsilonGreedy(BanditLearner):
    """Exploit the empirical maximiser with probability 1-eps_t, otherwise uniform."""

    name = "eps-greedy"

    def __init__(self, M, K, eps):
        super().__init__(M, K)
        self.eps = eps                       # float or callable t -> eps_t

    def eps_t(self, t):
        return self.eps(t) if callable(self.eps) else self.eps

    def action_probs(self, t):
        """(M, K) action distribution: (1-eps) on the empirical maximiser + eps/K."""
        eps = self.eps_t(t)
        p = np.full((self.M, self.K), eps / self.K)
        p[np.arange(self.M), np.argmax(self.mu_hat, axis=1)] += 1.0 - eps
        return p

    def act(self, t):
        eps = self.eps_t(t)
        g = np.argmax(self.mu_hat, axis=1)             # first maximum = smallest index
        explore = self.rng.random(self.M) < eps
        rand = self.rng.integers(0, self.K, self.M)
        return np.where(explore, rand, g)


class UCB1(BanditLearner):
    """Deterministic maximiser of mu_hat + sqrt(2 log t / N); smallest index on ties."""

    name = "UCB1"

    def action_probs(self, t):
        p = np.zeros((self.M, self.K))
        p[np.arange(self.M), np.argmax(ucb_index(self.mu_hat, self.N, t), axis=1)] = 1.0
        return p

    def act(self, t):
        return np.argmax(ucb_index(self.mu_hat, self.N, t), axis=1)


class ThompsonSampling(BanditLearner):
    """Independent Beta(u0, v0) priors; one posterior draw per arm per round."""

    name = "TS"

    def __init__(self, M, K, u0=1.0, v0=1.0):
        super().__init__(M, K)
        self.u0, self.v0 = u0, v0

    @property
    def alpha(self):
        return self.u0 + self.S

    @property
    def beta(self):
        return self.v0 + self.N - self.S

    def posterior_mean(self):
        return self.alpha / (self.alpha + self.beta)

    def act(self, t):
        draws = self.rng.beta(self.alpha, self.beta)    # (M, K) independent draws
        return np.argmax(draws, axis=1)

    def observe(self, t, a, y, forced=False):
        self._update_counts(a, y)
        self.diag["min_param"] = min(self.diag.get("min_param", np.inf),
                                     float(self.alpha.min()), float(self.beta.min()))

    def checkpoint(self):
        return {"post_mean_best": np.argmax(self.posterior_mean(), axis=1)}


class GradientBandit(BanditLearner):
    """Softmax policy gradient ascent with a historical-mean baseline.

    baseline="mean": d = Y_t - b_t with b_{t+1} = b_t + (Y_t - b_t)/t (old b_t used).
    baseline="none": d = Y_t (the scalar subtracted from Y_t is set to zero).
    lam > 0 adds the entropy-regularised term of Part H (lambda may depend on t).
    """

    name = "GB"

    def __init__(self, M, K, alpha, baseline="mean", lam=0.0, lam_schedule=None):
        super().__init__(M, K)
        self.alpha = alpha
        self.baseline = baseline
        self.lam = lam
        self.lam_schedule = lam_schedule
        self.theta = np.zeros((M, K))                   # theta_{K+1} = 0
        self.b = np.zeros(M)                            # b_{K+1} set after round K
        self.running_mean = np.zeros(M)                 # diagnostic only, never used
        self._init_sum = np.zeros(M)
        self._p = None
        self.diag["max_abs_sum_theta"] = 0.0
        self.diag["max_abs_norm_err"] = 0.0

    def lam_t(self, t):
        return self.lam_schedule(t) if self.lam_schedule is not None else self.lam

    def policy(self):
        return softmax_policy(self.theta)

    def act(self, t):
        self._p = self.policy()                         # policy before the update
        self.diag["max_abs_norm_err"] = max(self.diag["max_abs_norm_err"],
                                            float(np.abs(self._p.sum(axis=1) - 1).max()))
        return sample_categorical(self._p, self.rng)

    def observe(self, t, a, y, forced=False):
        """One round in the handout's order: 5 preferences, 6 baseline, 7 diagnostic counts."""
        rows = np.arange(self.M)
        if forced:                                      # no preference update during rounds 1..K
            self._update_counts(a, y)
            self._init_sum += y
            if t == self.K:
                self.b = self._init_sum / self.K        # b_{K+1} = mean of first K rewards
            return
        p = self._p                                     # same policy as in act()
        score = np.zeros((self.M, self.K))
        score[rows, a] = 1.0
        score -= p                                      # e_{A_t} - pi_{theta_t}
        d = (y - self.b) if self.baseline == "mean" else y   # old baseline b_t
        grad = d[:, None] * score
        lam = self.lam_t(t)
        if lam > 0.0:
            logp = log_softmax(self.theta)
            H = -(p * logp).sum(axis=1)
            grad += lam * (-logp[rows, a] - H)[:, None] * score
        self.theta += self.alpha * grad                 # step 5: theta_{t+1}
        if self.baseline == "mean":
            self.b += (y - self.b) / t                  # step 6: b_{t+1}
        self._update_counts(a, y)                       # step 7: diagnostics and empirical means
        self.running_mean += (y - self.running_mean) / t
        self.diag["max_abs_sum_theta"] = max(self.diag["max_abs_sum_theta"],
                                             float(np.abs(self.theta.sum(axis=1)).max()))

    def checkpoint(self):
        p = self.policy()
        return {"theta_best": np.argmax(self.theta, axis=1),
                "pi_star": p[:, int(np.argmax(self._mu_star))] if hasattr(self, "_mu_star") else None,
                "pi": p}


# ---------------------------------------------------------------------------
# Simulator: the only place where the true means are used
# ---------------------------------------------------------------------------
def simulate(learner, U, mu, T, rng, checkpoints=(), shift=0.0):
    """Run T rounds of `learner` on M paired repetitions.

    U: (M, K, T) pre-drawn uniforms of the reward streams; mu: (K,) true means.
    Returns actions, rewards, instantaneous pseudo-regret (all (M, T)), the
    terminal pull counts, and the checkpoint records.
    """
    M, K, _ = U.shape
    mu = np.asarray(mu, dtype=float)
    delta = mu.max() - mu
    a_star = int(np.argmax(mu))
    rows = np.arange(M)
    actions = np.empty((M, T), dtype=np.int64)
    rewards = np.empty((M, T))
    regret = np.empty((M, T))
    learner.rng = rng
    rec = {}
    for t in range(1, T + 1):
        forced = t <= K
        a = np.full(M, t - 1) if forced else learner.act(t)
        n = learner.N[rows, a]                          # pulls so far -> stream index
        y = (U[rows, a, n] <= mu[a]).astype(float) + shift
        learner.observe(t, a, y, forced=forced)
        actions[:, t - 1] = a
        rewards[:, t - 1] = y
        regret[:, t - 1] = delta[a]
        if t in checkpoints:
            r = learner.checkpoint()
            r["emp_best"] = np.argmax(learner.mu_hat, axis=1)
            r["last_action"] = a.copy()
            if "pi" in r:
                r["policy_gap"] = r["pi"] @ delta
            rec[t] = r
    N_T = learner.N.copy()
    checks = {
        "min_count": int(N_T.min()),
        "regret_identity_err": float(np.abs(regret.sum(axis=1) - delta @ N_T.T).max()),
        "sum_counts_ok": bool(np.all(N_T.sum(axis=1) == T)),
    }
    checks.update(learner.diag)
    return {"actions": actions, "rewards": rewards, "regret": regret,
            "N_T": N_T, "checkpoints": rec, "checks": checks, "a_star": a_star,
            "learner": learner}


def stream_seed(seed, key):
    """Integer spawn key for a (possibly string-valued) stream name."""
    import hashlib
    digest = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return np.random.SeedSequence(seed, spawn_key=(int.from_bytes(digest, "big"),))


def make_streams(seed, M, K, T, mu, key):
    """Reward uniforms U[r, a, n] from the environment stream `key`."""
    return np.random.default_rng(stream_seed(seed, key)).random((M, K, T))


def action_rng(seed, key):
    """Separate reproducible stream for a learner's action randomisation."""
    return np.random.default_rng(stream_seed(seed, key))


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def ci_mean(x, z=Z95):
    """Mean, standard error and pointwise normal 95% interval."""
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    return m, se, m - z * se, m + z * se


def wilson(k, n, z=Z95):
    """Wilson score interval for a binomial proportion (centre, low, high)."""
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre, max(0.0, centre - half), min(1.0, centre + half)


def ts_action_probs(alpha, beta):
    """Exact TS action probabilities q(a) = int f_a prod_{j!=a} F_j via quadrature."""
    from scipy import integrate, stats
    K = len(alpha)
    q = np.empty(K)
    for a in range(K):
        others = [j for j in range(K) if j != a]

        def integrand(x):
            return stats.beta.pdf(x, alpha[a], beta[a]) * np.prod(
                [stats.beta.cdf(x, alpha[j], beta[j]) for j in others])

        q[a], _ = integrate.quad(integrand, 0.0, 1.0, limit=200)
    return q


def render_table(header, rows, align=None, caption=None):
    """Format a table as plain text (notebook) and as a LaTeX tabular (report)."""
    ncol = len(header)
    align = align or ["l"] + ["r"] * (ncol - 1)
    cells = [[str(c) for c in row] for row in rows]
    width = [max(len(header[j]), *(len(r[j]) for r in cells)) for j in range(ncol)]
    rules = {"l": str.ljust, "r": str.rjust, "c": str.center}
    text = "  ".join(rules[align[j]](header[j], width[j]) for j in range(ncol)) + "\n"
    text += "  ".join("-" * w for w in width) + "\n"
    for r in cells:
        text += "  ".join(rules[align[j]](r[j], width[j]) for j in range(ncol)) + "\n"
    colspec = "".join(align)
    latex = "\\begin{tabular}{@{}%s@{}}\n\\toprule\n%s \\\\\n\\midrule\n" % (
        colspec, " & ".join(header))
    for r in cells:
        latex += " & ".join(r) + " \\\\\n"
    latex += "\\bottomrule\n\\end{tabular}\n"
    return text, latex
