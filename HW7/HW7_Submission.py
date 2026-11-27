#!/usr/bin/env python
# coding: utf-8

# # SI252 — Homework 7: Stochastic Bandits — One Problem, Four Algorithms
# 
# **Jiangye · Student ID 2026133019**  
# Due: November 29, 2026, 22:59
# 
# ## Reproduction and submission
# 
# This notebook is the complete submission: it contains the full written solutions, the executable
# implementation of the four algorithm families, and the actual outputs of every experiment.
# Code is placed immediately after the question it answers; purely theoretical parts keep their derivations.
# 
# * **Run order.** Restart the kernel and run all cells top to bottom. No local files are imported:
#   the shared library, the experiments, the figures and every table in this document are produced by the cells below.
# * **Seeds.** Master seed `2522026`; every reward and action stream is derived from it through named
#   `SeedSequence` spawn keys, so every number is reproducible bit-for-bit on the same NumPy version.
# * **Dependencies.** `numpy`, `scipy`, `matplotlib`, `jupyter` (versions are printed by the first cell).
# * **Outputs.** The notebook writes eight figures (`HW7_notebook_output/fig/*.png`) and the raw summary tables as both CSV and JSON (`HW7_notebook_output/results/`): per-checkpoint regret / reward / simple regret / error for every configuration, the paired comparisons, the GB ablation, the reward-shift check and the H4 results. The whole notebook runs in about 15 s on one core of a modern CPU.
# * **Conventions.** Probabilities to four decimals, intermediate indices to six; Monte Carlo standard
#   errors accompany every mean; Wilson intervals for error probabilities; paired within-repetition
#   differences for algorithm comparisons. Proved statements, numerical evidence and conjectures are
#   labelled as such in the text.

# In[1]:


from pathlib import Path
import os, sys, json, math, time, platform
import numpy as np
import scipy
from scipy import integrate, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Image

start_dir = Path.cwd()
if start_dir.name == "code" and start_dir.parent.name == "HW7_notebook_output":
    start_dir = start_dir.parent.parent
output_dir = start_dir / "HW7_notebook_output"
for folder in ("fig", "results"):
    (output_dir / folder).mkdir(parents=True, exist_ok=True)
os.chdir(output_dir)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
                     "figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3})
np.set_printoptions(precision=6, linewidth=100)
print("Python", platform.python_version(), "| numpy", np.__version__, "| scipy", scipy.__version__,
      "| matplotlib", matplotlib.__version__)
print(platform.processor() or platform.machine(), "|", platform.machine())
print("Master seed: 2522026")
Z95 = 1.959963984540054          # 97.5% standard-normal quantile (pointwise 95% intervals)
T_START = time.perf_counter()


# # Part A. Objectives and Recommendations

# ## A(a) Pseudo-regret, expected regret, and the three identities
# 
# **Definitions.** For a run with actions $A_1,\dots,A_T$ the per-round pseudo-regret is $\Delta_{A_t}=\mu^\star-\mu_{A_t}$ and $$C_T=\sum_{t=1}^T\Delta_{A_t},\qquad \mathrm{Reg}(T)=\mathrm{E}[C_T].$$ **Proof of the three identities.**
# 
# (i) *Counting identity (pathwise).* Group the terms of $C_T$ by the arm that was pulled: the contribution of each round with $A_t=a$ is $\Delta_a$, and there are exactly $N_T(a)=\sum_{t=1}^T\mathbf{1}\{A_t=a\}$ such rounds. Hence $$C_T=\sum_{t=1}^T\Delta_{A_t}=\sum_{a=1}^K\Delta_a\sum_{t=1}^T\mathbf{1}\{A_t=a\}=\sum_{a=1}^K\Delta_aN_T(a),$$ an identity of random variables that holds on every sample path. Taking expectations and using linearity gives $\mathrm{Reg}(T)=\sum_a\Delta_a\,\mathrm{E}[N_T(a)]$.
# 
# (ii) *Policy-value identity.* Condition on $\mathcal F_{t-1}$. By definition $p_t(a)=\mathbb{P}(A_t=a\mid\mathcal F_{t-1})$, so $$\mathrm{E}[\Delta_{A_t}\mid\mathcal F_{t-1}]=\sum_a p_t(a)\Delta_a=\sum_a p_t(a)(\mu^\star-\mu_a)=\mu^\star-V(p_t),$$ because $\sum_a p_t(a)=1$. By the tower rule $\mathrm{E}[\Delta_{A_t}]=\mathrm{E}[\mu^\star-V(p_t)]$, and summing over $t$ yields $$\mathrm{Reg}(T)=\sum_{t=1}^T\mathrm{E}\big[\mu^\star-V(p_t)\big]=\sum_{t=1}^T\big(\mu^\star-\mathrm{E}[V(p_t)]\big)=T\mu^\star-\sum_{t=1}^T\mathrm{E}[V(p_t)].$$
# 
# (iii) *Reward identity.* Again conditioning on $\mathcal F_{t-1}$ and $A_t$, $\mathrm{E}[Y_t\mid\mathcal F_{t-1},A_t]=\mu_{A_t}$ by the model, so $$\mathrm{E}[Y_t\mid\mathcal F_{t-1}]=\sum_a p_t(a)\mu_a=V(p_t),\qquad \mathrm{E}[Y_t]=\mathrm{E}[V(p_t)].$$ Therefore $\mathrm{E}\big[\sum_tY_t\big]=\sum_t\mathrm{E}[V(p_t)]=T\mu^\star-\mathrm{Reg}(T)$, i.e. $$\mathrm{Reg}(T)=T\mu^\star-\mathrm{E}\Big[\sum_{t=1}^TY_t\Big].$$
# 
# The first equality is a deterministic rearrangement, the second uses only that $p_t$ is the conditional law of $A_t$, and the third uses the mean of the reward stream. None of them needs independence across rounds.
# 
# **Why $C_T$ and $T\mu^\star-\sum_tY_t$ disagree on a single run.** Writing $Y_t=\mu_{A_t}+\varepsilon_t$ with $\mathrm{E}[\varepsilon_t\mid\mathcal F_{t-1},A_t]=0$, $$T\mu^\star-\sum_{t=1}^TY_t=\sum_{t=1}^T(\mu^\star-\mu_{A_t})-\sum_{t=1}^T\varepsilon_t=C_T-\sum_{t=1}^T\varepsilon_t.$$ The noise term $\sum_t\varepsilon_t$ is a random variable with mean zero and variance $\sum_t\mathrm{Var}(\varepsilon_t)\ge0$ (for Bernoulli rewards the *conditional* variance given $\mathcal{F}_{t-1}$ and $A_t$ is $\mathrm{Var}(\varepsilon_t\mid\mathcal{F}_{t-1},A_t)=\mu_{A_t}(1-\mu_{A_t})$), so $T\mu^\star-\sum_tY_t$ may be smaller or larger than $C_T$, and it can even be negative on a lucky run when $C_T<\sum_t\varepsilon_t$. Only their expectations coincide. The pseudo-regret $C_T$ is the quantity a simulator can score exactly from the chosen arms and the gaps; the learner observes $\sum_tY_t$ but *not* $\mu^\star$, so $T\mu^\star-\sum_tY_t$ is not computable by the learner either --- it is an evaluator's statistic that mixes the same expected regret with additional reward noise.
# 
# **Total versus average reward.** For a fixed $T$ the average observed reward is $\bar Y_T=\frac1T\sum_{t\le T}Y_t$, so $\mathrm{E}[\bar Y_T]=\mu^\star-\mathrm{Reg}(T)/T$. Maximizing the expected total reward $\mathrm{E}\big[\sum_tY_t\big]$ is the same as maximizing $\mathrm{E}[\bar Y_T]$ because they differ by the fixed positive factor $T$; both are equivalent to minimizing $\mathrm{Reg}(T)$, and $\mathrm{Reg}(T)/T$ is the average per-round regret. The distinction becomes important when $T$ is not fixed: an algorithm that minimizes average regret for every $T$ must have sub-linear $\mathrm{Reg}(T)$, whereas minimizing total regret for one particular $T$ says nothing about other horizons.

# ## A(b) Simple regret, identification error, fixed-budget versus fixed-confidence
# 
# Let $\hat a_T$ be any recommendation and let $\Delta_{\min}=\min_{a\ne a^\star}\Delta_a>0$ (unique best arm) and $\Delta_{\max}=\max_{a\ne a^\star}\Delta_a$. Since $\mu^\star-\mu_{\hat a_T}=\Delta_{\hat a_T}$ equals $0$ if $\hat a_T=a^\star$ and lies in $[\Delta_{\min},\Delta_{\max}]$ otherwise, $$\Delta_{\min}\mathbf{1}\{\hat a_T\ne a^\star\}\le \mu^\star-\mu_{\hat a_T}\le\Delta_{\max}\mathbf{1}\{\hat a_T\ne a^\star\}.$$ Taking expectations proves $$\Delta_{\min}\,\mathrm{Err}(T)\le \mathrm{SR}(T)\le\Delta_{\max}\,\mathrm{Err}(T).$$ Both bounds are attained (the *lower* one whenever the wrong recommendation is always the second-best arm, the *upper* one whenever it is always the worst arm), and in a two-arm instance $\Delta_{\min}=\Delta_{\max}=\Delta$ so $\mathrm{SR}(T)=\Delta\,\mathrm{Err}(T)$ exactly.
# 
# **Fixed-budget versus fixed-confidence BAI.**
# 
# -   *Fixed-budget BAI.* The horizon $T$ (and hence the sampling budget) is fixed in advance; the output is a recommendation $\hat a_T$ and the quality criteria are $\mathrm{SR}(T)$ and $\mathrm{Err}(T)$ at that $T$. Nothing is promised for any other budget.
# 
# -   *Fixed-confidence BAI.* The learner uses a stopping rule $\tau$ (a stopping time with respect to the observation filtration, so $\{\tau\le t\}$ is determined by the first $t$ observations) that must be *almost surely finite* on every admissible instance, and a recommendation $\hat a_\tau$ satisfying $$\mathbb{P}_{\boldsymbol\mu}(\hat a_\tau\ne a^\star)\le\delta\qquad\text{for every admissible }\boldsymbol\mu\text{ and every }\delta\in(0,1).$$

# ## A(c) A uniformly random past action as the recommendation
# 
# Let $I$ be uniform on $\{1,\dots,T\}$, independent of $\mathcal F_T$ (the recorded history). Then $$\mathrm{E}[\mu^\star-\mu_{A_I}]=\frac1T\sum_{t=1}^T\mathrm{E}[\mu^\star-\mu_{A_t}]=\frac1T\sum_{t=1}^T\mathrm{E}[\Delta_{A_t}]=\frac{\mathrm{Reg}(T)}{T},$$ where the first equality uses independence of $I$ from the history and the second is the definition of $\mathrm{Reg}(T)$. Hence $\mathrm{SR}(T)=\mathrm{Reg}(T)/T$ for this rule.
# 
# For the *last action* $A_T$, the index is $t=T$ with probability one instead of uniform; $\mathrm{E}[\Delta_{A_T}]$ is the final-round regret, which is generally much smaller than $\mathrm{Reg}(T)/T$ (for a consistent algorithm it tends to $0$, whereas $\mathrm{Reg}(T)/T$ is an average over the whole learning phase). For the *empirical-best arm* $\hat a_T=\arg\max_a\hat\mu_t(a)$ the recommendation is a deterministic function of the history, not a sample from the action distribution; its simple regret is governed by estimation error ($\hat\mu_t(a)$ concentrates) and is typically far below $\mathrm{Reg}(T)/T$ (Part B(b) shows it vanishes for $\varepsilon$-greedy although $\mathrm{Reg}(T)/T\to\varepsilon\sum_a\Delta_a/K>0$). For the *final GB policy* $\pi_{\boldsymbol\theta_{T+1}}$ the recommendation is a fresh draw from a distribution that depends on the whole history through $\boldsymbol\theta_{T+1}$, not on the realized actions; its simple regret is $\mathrm{SR}(T)=\mathrm{E}[\mu^\star-J(\boldsymbol\theta_{T+1})]$, an expectation over the random terminal parameter, not of the average past behaviour.

# # Part B. $\varepsilon$-Greedy

# ## B(a) Fixed $\varepsilon$: action distribution and a linear lower bound
# 
# Let $g_t=\arg\max_a\hat\mu_{t-1}(a)$ (smallest index on ties). With probability $1-\varepsilon$ the learner pulls $g_t$; with probability $\varepsilon$ it draws uniformly from all $K$ arms. Therefore $$p_t(a)=\frac{\varepsilon}{K}+(1-\varepsilon)\mathbf{1}\{a=g_t\}.$$ Since $g_t$ is $\mathcal F_{t-1}$-measurable, so is $p_t$, and $$\begin{aligned}
#     \mu^\star-V(p_t)&=\sum_a p_t(a)\Delta_a=\frac{\varepsilon}{K}\sum_{a=1}^K\Delta_a+(1-\varepsilon)\Delta_{g_t}.
# \end{aligned}$$ This is the required decomposition: the first term is the price of uniform exploration and the second is the loss from exploiting a possibly wrong empirical maximizer. Taking expectations and summing over $t=K+1,\dots,T$, $$\mathrm{Reg}(T)\ \ge\ \sum_{t=1}^T\frac{\varepsilon}{K}\sum_a\Delta_a\ =\ \frac{\varepsilon}{K}\Big(\sum_{a=1}^K\Delta_a\Big)\,T,$$ because $(1-\varepsilon)\mathrm{E}[\Delta_{g_t}]\ge0$. The forced initial pulls $1,\dots,K$ contribute $\sum_{a=1}^K\Delta_a$ (each arm once), so the full lower bound, including initialization, is $$\boxed{\ \mathrm{Reg}(T)\ \ge\ \frac{\varepsilon}{K}\sum_{a=1}^K\Delta_a\,(T-K)+\sum_{a=1}^K\Delta_a\ }.$$ (During the first $K$ rounds the policy is deterministic, so the exact regret contribution is $\sum_a\Delta_a$; the formula counts the exploration term only for the $T-K$ rounds in which $\varepsilon$-greedy is applied.) For the separated instance with $\varepsilon=0.10$ this bound on the expectation is $0.0275\,(T-4)+1.1$; the observed Monte Carlo mean $\overline{C_T}/T=155.44/5000=0.0311$ at $T=5000$ (Part G) lies above it. A finite-sample mean can fall below an expected-value lower bound, so the observation is consistent with, not a proof of, the inequality.

# ## B(b) Persistent exploration: linear regret and a consistent recommendation
# 
# **Step 1: every arm is pulled infinitely often almost surely.** Fix $\varepsilon\in(0,1)$ and an arm $a$. In each round $t>K$ the event $\{A_t=a\}$ has conditional probability $p_t(a)=\varepsilon/K+(1-\varepsilon)\mathbf{1}\{a=g_t\}\ge\varepsilon/K$. Let $B_t=\mathbf{1}\{t\text{ is an exploration round and the uniform draw equals }a\}$, so that $\mathbb{P}(B_t=1\mid\mathcal F_{t-1})=\varepsilon/K$ exactly; $B_t$ is a function of the learner's own randomization only. By the conditional (martingale) version of the second Borel--Cantelli lemma, since $\sum_{t}\mathbb{P}(B_t=1\mid\mathcal F_{t-1})=\sum_t\varepsilon/K=\infty$ almost surely, $B_t=1$ infinitely often almost surely. Hence $N_t(a)\ge\sum_{s\le t}B_s\to\infty$ a.s.; in expectation, $$\mathrm{E}[N_T(a)]=\sum_{t=1}^T\mathbb{P}(A_t=a)\ \ge\ \frac{\varepsilon}{K}\,(T-K).$$
# 
# **Step 2: the empirical means converge to the true means.** By the shared model, the rewards of arm $a$ form an i.i.d. Bernoulli$(\mu_a)$ stream $Y_{a,1},Y_{a,2},\dots$ indexed by the pull number, independent of the sampling rule (the rule only decides *which* index is observed next, and it is a function of the past observations and the learner's own randomization). By the strong law of large numbers applied to the whole stream, $\hat\mu_{a,n}=\frac1n\sum_{i\le n}Y_{a,i}\to\mu_a$ almost surely. Since $N_t(a)\to\infty$ a.s., the random subsequence $\hat\mu_t(a)=\hat\mu_{a,N_t(a)}$ converges to the same limit along it: for every $\omega$ in the probability-one event where the full sequence converges, every subsequence also converges. Therefore $$\hat\mu_t(a)\ \xrightarrow[t\to\infty]{\text{a.s.}}\ \mu_a\qquad\text{for every arm }a.$$
# 
# **Limit of the time-averaged regret.** Because $\hat\mu_t(a)\to\mu_a$ for every $a$, the empirical maximizer $g_t$ converges to $a^\star$ (uniqueness of the best arm gives a positive margin $\Delta_{\min}$, so eventually $\hat\mu_t(a^\star)>\hat\mu_t(a)$ for all $a\ne a^\star$). Hence $\Delta_{g_t}\to0$ a.s. and by bounded convergence $$\lim_{T\to\infty}\frac{\mathrm{Reg}(T)}{T}=\lim_{T\to\infty}\frac1T\sum_{t=1}^T\mathrm{E}\big[\mu^\star-V(p_t)\big]=\lim_{T\to\infty}\frac1T\sum_{t=1}^T\Big[\frac{\varepsilon}{K}\sum_a\Delta_a+(1-\varepsilon)\mathrm{E}\Delta_{g_t}\Big]=\frac{\varepsilon}{K}\sum_{a=1}^K\Delta_a,$$ the last step because $\mathrm{E}\Delta_{g_t}\to0$ by dominated convergence ($\Delta_{g_t}\le\Delta_{\max}$). This is exactly the lower bound of B(a), so fixed-$\varepsilon$ greediness has asymptotically *linear* cumulative regret.
# 
# **The empirical-best recommendation is consistent.** For $\hat a_T=\arg\max_a\hat\mu_T(a)$, if $\hat\mu_T(a^\star)>\hat\mu_T(a)$ for every $a\ne a^\star$ then $\hat a_T=a^\star$; therefore $$\{\hat a_T\ne a^\star\}\ \subseteq\ \bigcup_{a\ne a^\star}\Big(\Big\{\hat\mu_T(a^\star)-\mu^\star\le-\frac{\Delta_a}{2}\Big\}\ \cup\ \Big\{\hat\mu_T(a)-\mu_a\ge\frac{\Delta_a}{2}\Big\}\Big).$$ The pull counts $N_T(\cdot)$ are random and dependent on the rewards, so a Hoeffding bound cannot be applied conditionally on $N_T(a)$; consistency is instead obtained directly from Step 2. Since $\hat\mu_T(a)\to\mu_a$ a.s. for every $a$ and the best arm is unique with margin $\Delta_{\min}>0$, eventually $\hat\mu_T(a^\star)-\hat\mu_T(a)>\Delta_{\min}/2>0$ for all $a\ne a^\star$, so $\hat a_T\to a^\star$ a.s. Hence $\mathbf{1}\{\hat a_T\ne a^\star\}\to0$ a.s., and dominated convergence gives $\mathrm{Err}(T)=\mathrm{E}[\mathbf{1}\{\hat a_T\ne a^\star\}]\to0$; by A(b), $\mathrm{SR}(T)\le\Delta_{\max}\mathrm{Err}(T)\to0$ as well.
# 
# **How both conclusions hold simultaneously.** The two statements concern different random variables. Regret is a sum over *all* rounds, and a fixed fraction $\varepsilon$ of them are exploration rounds whose expected loss is $(\varepsilon/K)\sum_a\Delta_a>0$ per round, independent of how much has already been learned; the regret per round does not decrease because exploration is forced forever. The recommendation, in contrast, depends only on the *terminal* empirical means, which are averages over all $N_T(a)\to\infty$ observations; their estimation error vanishes, so the recommendation is correct with probability tending to one. In short: the algorithm keeps *paying* for exploration while its *knowledge* keeps improving.

# ## B(c) Decaying $\varepsilon_t=cK/t$: which term needs more than counting
# 
# With $\varepsilon_t=\min\{1,cK/t\}$ the decomposition of B(a) reads $$\mu^\star-V(p_t)=\frac{\varepsilon_t}{K}\sum_a\Delta_a+(1-\varepsilon_t)\Delta_{g_t}.$$ The first term is controlled by *counting* forced exploration: $\sum_t\varepsilon_t\approx cK\log T$ contributes at most $c\sum_a\Delta_a\log T$ to $\mathrm{Reg}(T)$, a logarithmic amount, without any statistical argument. The second term, $(1-\varepsilon_t)\Delta_{g_t}$, is the one that requires more: one must show that the empirical maximizer is wrong *rarely enough*, i.e. that $\sum_t\mathbb{P}(g_t\ne a^\star)\lesssim\log T$ (or better). That is a statement about the concentration of empirical means along an *adaptively sampled* sequence (the number of pulls of each arm is random and correlated with the rewards seen), and it needs a finer argument than "each arm is pulled $\gtrsim c\log t$ times" --- the count alone gives $\mathbb{P}(\hat\mu_{t}(a)\text{ off by }\Delta_a/2)\lesssim t^{-c\Delta_a^2/2}$-type bounds only after a union bound over the random pull counts, and the exponent depends on the gaps.
# 
# **Why $\sum_t\varepsilon_t=\infty$ alone does not give a logarithmic rate.** The series $\sum_t cK/t=\infty$ only guarantees that every arm is pulled infinitely often a.s. (consistency of the estimates) --- it says nothing about *how fast* the exploration probability decays relative to the concentration rate. Two failure modes illustrate this:
# 
# -   *Divergence does not fix the rate.* Take $\varepsilon_t=t^{-1/2}$; then $\sum_t\varepsilon_t=\infty$, yet the forced exploration alone already costs $\frac1K\sum_a\Delta_a\cdot\sum_{t\le T}t^{-1/2}\approx\frac{2}{K}\sum_a\Delta_a\sqrt T=\Theta(\sqrt T)$, far above the $\log T$ one would want from a "logarithmic" schedule. So a divergent $\sum_t\varepsilon_t$ is compatible with regret anywhere from $\Theta(\sqrt T)$ (slow decay) to nearly linear growth (decay so fast that the empirical maximiser stays wrong --- the second term $(1-\varepsilon_t)\Delta_{g_t}$), and it controls neither term of the decomposition.
# 
# -   *A rate needs both counts and gaps.* The UCB1 analysis (Part C) shows the structure: $8\log T/\Delta_a^2$ is the leading term of the *upper bound* on $\mathrm{E}[N_T(a)]$, so the regret is at most $\sum_{a\ne a^\star}\Delta_a\cdot 8\log T/\Delta_a^2=\sum_a8\log T/\Delta_a$ up to constants. The prescribed schedule $\varepsilon_t=\min\{1,cK/t\}$ delivers an exploration count of order $\log T$ (counting forced exploration); a generic divergent $\sum_t\varepsilon_t$ does not even do that (the previous bullet), and neither supplies the gap-dependent constant $1/\Delta_a^2$ nor controls the exploitation term.
# 
# Hence $\sum_t\varepsilon_t=\infty$ is necessary for consistency of the estimates but not sufficient for a logarithmic regret bound; a complete proof would have to bound $\sum_t\mathbb{P}(g_t\ne a^\star)$ with the gap-dependent constants.

# # Part C. UCB1: Confidence and Finite-Time Regret

# ## C(a) Hoeffding deviations at a deterministic time
# 
# Fix $t\ge2$, $n\ge1$ and an arm $a$, all deterministic. By Hoeffding's inequality for $n$ i.i.d. $[0,1]$-valued random variables, $$\mathbb{P}\big(\hat\mu_{a,n}-\mu_a\ge u\big)\le\exp(-2nu^2),\qquad \mathbb{P}\big(\hat\mu_{a,n}-\mu_a\le-u\big)\le\exp(-2nu^2).$$ Choose $u=c(t,n)=\sqrt{2\log t/n}$, so that $2nu^2=4\log t$. Then $$\mathbb{P}\big(\hat\mu_{a,n}-\mu_a\ge c(t,n)\big)\le e^{-4\log t}=t^{-4},\qquad
#     \mathbb{P}\big(\hat\mu_{a,n}-\mu_a\le-c(t,n)\big)\le t^{-4},$$ which is the claim. Both bounds hold for every deterministic pair $(t,n)$ simultaneously with $n\le t-1$ (an arm can have been pulled at most $t-1$ times before round $t$).
# 
# **Why an adaptive $n$ needs more.** In the algorithm, the number of pulls of arm $a$ before round $t$ is the random variable $N_{t-1}(a)$, which depends on the rewards observed so far --- an arm tends to be pulled more if its early rewards happened to be high. Conditioning on $\{N_{t-1}(a)=n\}$ therefore *selects* the sample mean according to its own value: the conditional law of $\hat\mu_{a,N_{t-1}(a)}$ given $N_{t-1}(a)=n$ is not the law of $\hat\mu_{a,n}$, and Hoeffding's inequality (which requires the number of samples to be fixed) does not apply to it. The remedy is not to condition at all: the event $\{\hat\mu_{a,N_{t-1}(a)}-\mu_a\ge c(t,N_{t-1}(a))\}$ is contained in the union over all deterministic $n$ of $\{\hat\mu_{a,n}-\mu_a\ge c(t,n)\}$, and each member of the union has probability at most $t^{-4}$ by the first part. This is legitimate because it only uses that $N_{t-1}(a)$ takes values in $\{1,\dots,t-1\}$ and that the *unconditional* mean $\hat\mu_{a,n}$ of the first $n$ rewards is a deterministic-sample-size mean, regardless of whether those $n$ rewards were actually observed by the algorithm. The price is a union bound over $t-1$ terms.

# ## C(b) When a suboptimal arm is chosen, an index must be wrong
# 
# Fix a suboptimal arm $a\ne a^\star$, let $\ell_a=\lceil8\log T/\Delta_a^2\rceil$, and fix $K<t\le T$ with $A_t=a$ and $N_{t-1}(a)\ge\ell_a$. Write $n_a=N_{t-1}(a)$ and $n_\star=N_{t-1}(a^\star)$ (both at least $1$ by forced initialization). Since UCB1 maximises the index and breaks ties by the smallest index, the chosen arm's index is at least the index of $a^\star$: $$\hat\mu_{a,n_a}+c(t,n_a)\ \ge\ \hat\mu_{a^\star,n_\star}+c(t,n_\star). \qquad (\ast)$$ This non-strict inequality holds with or without a tie, so nothing below depends on the tie rule. Since $t\le T$ and $n_a\ge\ell_a\ge8\log T/\Delta_a^2$, $$c(t,n_a)=\sqrt{\frac{2\log t}{n_a}}\ \le\ \sqrt{\frac{2\log T}{8\log T/\Delta_a^2}}\ =\ \frac{\Delta_a}{2}. \qquad (\dagger)$$ Suppose both inclusive deviation events are absent, i.e. the strict inequalities $$\hat\mu_{a^\star,n_\star}>\mu^\star-c(t,n_\star)\qquad\text{and}\qquad\hat\mu_{a,n_a}<\mu_a+c(t,n_a)$$ hold. Chaining them with ($\dagger$), $$\hat\mu_{a^\star,n_\star}+c(t,n_\star)\ >\ \mu^\star\ =\ \mu_a+\Delta_a\ \ge\ \mu_a+2c(t,n_a)\ >\ \hat\mu_{a,n_a}+c(t,n_a),$$ which contradicts ($\ast$). Hence at least one of the two *inclusive* deviation events $$\big\{\hat\mu_{a^\star,n_\star}\le\mu^\star-c(t,n_\star)\big\},\qquad
#     \big\{\hat\mu_{a,n_a}\ge\mu_a+c(t,n_a)\big\}$$ occurs. The argument only used that the complements of these inclusive events are the strict inequalities above, so it is robust to ties by construction, as required.

# ## C(c) Union bound and the regret bound
# 
# Fix $a\ne a^\star$ and split its pulls into the first $\ell_a$ and the rest: $$\mathrm{E}[N_T(a)]\ \le\ \ell_a+\sum_{t=K+1}^{T}\mathbb{P}\big(A_t=a,\ N_{t-1}(a)\ge\ell_a\big).$$ By C(b), $\{A_t=a,\ N_{t-1}(a)\ge\ell_a\}$ is contained in the union of the two deviation events. Each deviation event involves a random sample size, so we bound it by a union over *deterministic* sample counts $n\in\{1,\dots,t-1\}$ and apply C(a) to each member: $$\mathbb{P}\big(\hat\mu_{a^\star,N_{t-1}(a^\star)}\le\mu^\star-c(t,N_{t-1}(a^\star))\big)
#     \ \le\ \sum_{n=1}^{t-1}\mathbb{P}\big(\hat\mu_{a^\star,n}\le\mu^\star-c(t,n)\big)\ \le\ \sum_{n=1}^{t-1}t^{-4}\ \le\ t^{-3},$$ and identically for $\{\hat\mu_{a,N_{t-1}(a)}\ge\mu_a+c(t,N_{t-1}(a))\}$. Hence an extra pull beyond the first $\ell_a$ has probability at most $2t^{-3}\le2t^{-2}$, which is the bound the problem allows. Summing, $$\mathrm{E}[N_T(a)]\ \le\ \ell_a+\sum_{t=1}^{\infty}2t^{-2}\ =\ \ell_a+\frac{\pi^2}{3},$$ by $\sum_{t\ge1}t^{-2}=\pi^2/6$. With $\ell_a=\lceil8\log T/\Delta_a^2\rceil\le8\log T/\Delta_a^2+1$, $$\boxed{\ \mathrm{E}[N_T(a)]\ \le\ \frac{8\log T}{\Delta_a^2}+1+\frac{\pi^2}{3}\ }.$$ By Part A, $\mathrm{Reg}(T)=\sum_{a\ne a^\star}\Delta_a\,\mathrm{E}[N_T(a)]$ (the best arm has $\Delta_{a^\star}=0$), so multiplying by $\Delta_a$ and summing, $$\mathrm{Reg}(T)\ \le\ \sum_{a\ne a^\star}\Big(\frac{8\log T}{\Delta_a}+\Big(1+\frac{\pi^2}{3}\Big)\Delta_a\Big),$$ which is the classical UCB1 bound of Auer, Cesa-Bianchi and Fischer \[ACF02\], Theorem 1. For the separated instance the two terms are $\sum_a8\log5000/\Delta_a=762.5$ and $(1+\pi^2/3)\sum_a\Delta_a=4.72$; for the close instance they are $4315$ and $0.77$. The bound is very loose (the observed regrets in Part G are $116$ and $134$) and extremely gap-sensitive.

# ## C(d) Role of the bonus, gap dependence, bound versus prediction, determinism
# 
# **Bonus.** The term $c(t,N_{t-1}(a))=\sqrt{2\log t/N_{t-1}(a)}$ is a confidence radius. By C(a), for a *deterministic* sample size $n$ the interval $[\hat\mu_{a,n}-c(t,n),\hat\mu_{a,n}+c(t,n)]$ covers $\mu_a$ with probability at least $1-2t^{-4}$; for the algorithm's *random* count $N_{t-1}(a)$ the union bound over $n\in\{1,\dots,t-1\}$ used in C(c) gives coverage at least $1-2(t-1)t^{-4}$ for one arm in one round. It shrinks like $n^{-1/2}$ in the number of pulls and grows like $\sqrt{\log t}$ in time, so an arm that has been pulled rarely has a wide interval and is optimistic; the algorithm is thus optimistic in the face of uncertainty. The factor $2$ inside the square root is what makes the deviation probability $t^{-4}$, small enough for the union over arms and sample sizes to sum to a constant.
# 
# **Gap dependence.** The bound is $\sum_a(8\log T/\Delta_a+(1+\pi^2/3)\Delta_a)$: for a suboptimal arm the leading term of the *upper bound on its expected pull count* is $8\log T/\Delta_a^2$, each pull costing $\Delta_a$, so the regret bound contains $8\log T/\Delta_a\to\infty$ as $\Delta_a\to0$. This term is a bound, not a prediction: on the close instance arm 2 has $8\log5000/0.03^2\approx75{,}708$, far above the whole budget of $5{,}000$ rounds, while the experiment gives it $1{,}290$ pulls on average. With $8\log5000=68.1$, the $0.03$-gap arm of the close instance alone contributes $68.1/0.03=2271$ to the bound, versus $454$ for the $0.15$-gap arm of the separated instance (a factor $5$) and $114$ for its $0.60$-gap arm (a factor $20$). Gaps near zero are indistinguishable from zero and the bound degrades gracefully to linear regret; the lower bound of Lattimore and Szepesvári \[LS20\], Chapter 17, shows that the $1/\Delta_a$ dependence is unavoidable for consistent algorithms in the fixed-gap regime.
# 
# **Bound versus prediction.** The theorem is an *upper bound on an expectation*. It does not predict the shape of a single regret curve, the constant of proportionality on a given instance, or the ranking of UCB1 against other algorithms: the observed $\overline{C_T}$ of Part G ($116$ on the separated instance) is $6.5$ times below the bound, and on the close instance UCB1 is the *worst* of the five configurations although its bound is of the same order as on the separated instance. The bonuses are tuned for a worst case over all $[0,1]$-valued distributions; for Bernoulli rewards with means in $(0,1)$ the variance is $\mu(1-\mu)\le1/4$ (equal to $1/4$ for the arm with mean $0.5$ on the close instance), so the intervals are wider than necessary for most arms, which explains why UCB1 over-explores arms with intermediate gaps (arm 2 of the separated instance receives $390$ pulls on average in Part G, while Thompson sampling gives it $75$).
# 
# **Determinism and exploration.** Given $\mathcal{F}_{t-1}$, the UCB1 index is a deterministic function of the history (the counts and sums), and the smallest-index tie rule makes the action a.s. unique; so yes, the standard UCB1 action is deterministic conditional on the history --- UCB1 has no external randomization. This does *not* eliminate exploration: exploration is built into the index through the bonus $\sqrt{2\log t/N_{t-1}(a)}$, which forces the learner to try arms whose estimates are uncertain (rarely pulled) even when their empirical means look poor. The randomness of the *rewards* makes the history, and hence the sequence of deterministic actions, random across runs; in Part G the UCB1 regret curve has a non-zero across-repetition standard error ($1.13$ at $T=5000$), which would be impossible if the whole trajectory were deterministic.

# # Part D. Thompson Sampling: Inference and Decisions

# ## D(a) Likelihood, posterior parameters, mean and variance; why adaptive sampling is harmless
# 
# Let $S_{t-1}(a)=\sum_{s<t}\mathbf{1}\{A_s=a\}Y_s$ and $N_{t-1}(a)$ be the number of successes and pulls of arm $a$ before round $t$. Because the rewards of arm $a$ are i.i.d. Bernoulli$(\mu_a)$ given $\mu_a$, the likelihood of the observed rewards of arm $a$ is $$L_a(\mu)\ =\ \prod_{s:\,A_s=a}\mu^{Y_s}(1-\mu)^{1-Y_s}\ =\ \mu^{S_{t-1}(a)}(1-\mu)^{N_{t-1}(a)-S_{t-1}(a)}.$$ Multiplying by the Beta prior $p(\mu)\propto\mu^{u_{a,0}-1}(1-\mu)^{v_{a,0}-1}$ gives a posterior kernel $\mu^{u_{a,0}+S_{t-1}(a)-1}(1-\mu)^{v_{a,0}+N_{t-1}(a)-S_{t-1}(a)-1}$, i.e. $$\mu_a\mid\mathcal{F}_{t-1}\ \sim\ \mathrm{Beta}(u_{a,t},v_{a,t}),\qquad
#     u_{a,t}=u_{a,0}+S_{t-1}(a),\quad v_{a,t}=v_{a,0}+N_{t-1}(a)-S_{t-1}(a).$$ The posterior is available *before* round $t$ because it uses only rewards observed in rounds $s<t$. Its mean and variance are $$\mathrm{E}[\mu_a\mid\mathcal{F}_{t-1}]=\frac{u_{a,t}}{u_{a,t}+v_{a,t}},\qquad
#     \mathrm{Var}(\mu_a\mid\mathcal{F}_{t-1})=\frac{u_{a,t}v_{a,t}}{(u_{a,t}+v_{a,t})^2(u_{a,t}+v_{a,t}+1)}.$$ The posterior factors across arms because the prior is independent and the likelihood of arm $a$ involves only arm $a$'s rewards.
# 
# **Why adaptive action selection does not change the likelihood.** The likelihood is a statement about the conditional law of the rewards *given* the means and the chosen actions: $\mathbb{P}(Y_s=y\mid A_s=a,\mu_a,\mathcal{F}_{s-1})=\mu_a^y(1-\mu_a)^{1-y}$. This conditional law does not depend on how $A_s$ was chosen. Formally, if the sampling rule is a measurable function of $\mathcal{F}_{s-1}$ and its own randomization $U_s$ (independent of everything else), then by iterated conditioning the action probabilities $p_s(a)=\mathbb{P}(A_s=a\mid\mathcal{F}_{s-1})$ cancel out of the posterior: the joint density of $(A_{1:t-1},Y_{1:t-1})$ given $\boldsymbol\mu$ is $\Big[\prod_{s=1}^{t-1}p_s(A_s)\Big]\cdot\prod_{a=1}^KL_a(\mu_a)$, where $L_a$ is the likelihood of arm $a$'s own rewards defined above and each arm's factor appears exactly once. The action factor does not involve $\boldsymbol\mu$, so it disappears when normalising. Hence the posterior given the observed history is exactly the product of the Beta posteriors above --- the same as if the arms had been sampled non-adaptively. The quality of the posterior as an estimate of a *fixed* $\boldsymbol\mu$ is a different (frequentist) question, addressed in D(e); what is exact here is the Bayesian computation.

# ## D(b) One TS round: pseudocode, means versus rewards, posterior sampling versus greedy
# 
# **Algorithm — one round of Thompson sampling** (round $t$, after the forced pulls $1..K$).
# 
# 1. **Input:** posterior parameters $\{(u_{a,t},v_{a,t})\}_{a=1}^K$ from $\mathcal{F}_{t-1}$.
# 2. **For** $a=1,\dots,K$ **do**  *(independent draws from independent posteriors)*
#    1. $\tilde\mu_{a,t}\leftarrow \mathrm{BetaSample}(u_{a,t},v_{a,t})$.
# 3. $A_t\leftarrow\min\arg\max_a\tilde\mu_{a,t}$  *(smallest index on ties)*.
# 4. Observe $Y_t\in\{0,1\}$ from arm $A_t$.
# 5. **Update only the chosen arm:** $u_{A_t,t+1}\leftarrow u_{A_t,t}+Y_t$, $\quad v_{A_t,t+1}\leftarrow v_{A_t,t}+1-Y_t$.
# 6. **Leave unchanged:** $(u_{a,t+1},v_{a,t+1})\leftarrow(u_{a,t},v_{a,t})$ for $a\ne A_t$.
# 7. **Recommendation at a checkpoint:** $\hat a_t=\min\arg\max_a\, u_{a,t+1}/(u_{a,t+1}+v_{a,t+1})$ (posterior-mean maximiser).
# 
# **Means, not rewards.** The unknown quantity that determines the value of an action is the *mean* $\mu_a$; the next reward is $\mathrm{Bernoulli}(\mu_a)$, a coin flip with the same mean for every arm with that mean. If TS sampled a hypothetical next reward $\tilde Y_a\sim\mathrm{Bernoulli}(\tilde\mu_a)$ instead of $\tilde\mu_a$ itself, the comparison between arms would be between two binary values: with positive probability the suboptimal arm draws $1$ and the optimal arm draws $0$, so the suboptimal arm is chosen even when the posterior puts almost all its mass on the right ordering. The probability of such a swap does not vanish as the posteriors concentrate (it is bounded below by a constant depending on the means), so the algorithm would keep exploring at a fixed rate. Sampling the mean $\tilde\mu_a$ is the probability-matching rule: $\mathbb{P}(A_t=a\mid\mathcal{F}_{t-1})$ equals the posterior probability that $a$ is the best arm (D(c)), and this probability does vanish for suboptimal arms as the posteriors concentrate.
# 
# **Posterior sampling versus posterior-mean greedy.** Selecting the largest posterior mean is a deterministic rule: $\hat a_t=\arg\max_a\mathrm{E}[\mu_a\mid\mathcal{F}_{t-1}]$. It has no randomization, so once the posterior means are ordered the same arm is chosen forever unless the ordering is reversed by new data --- and the data can only arrive from the chosen arm. If the arm with the largest posterior mean is suboptimal, its posterior keeps concentrating around the wrong value and the truly best arm, never pulled, keeps its prior posterior mean; the algorithm is stuck. Posterior sampling instead randomizes in proportion to the posterior uncertainty: an arm whose posterior is wide (little data) has a sizeable chance of producing a large draw, so it is explored; an arm whose posterior is tightly concentrated far below the best one is almost never drawn. In Part G, UCB1-style deterministic optimism and TS both solve this problem, but by different mechanisms (deterministic confidence bounds versus randomization).

# ## D(c) Probability matching: $q_t(a)=\int_0^1f_{a,t}(x)\prod_{j\ne a}F_{j,t}(x)\,\mathrm dx$
# 
# Condition on $\mathcal{F}_{t-1}$. The draws $\tilde\mu_{j,t}$ are independent across arms with densities $f_{j,t}$ and CDFs $F_{j,t}$ (continuous, supported on $[0,1]$). Arm $a$ is selected iff its draw is strictly larger than every other draw; ties have probability zero by continuity. Hence $$q_t(a)=\mathbb{P}\Big(\tilde\mu_{a,t}>\max_{j\ne a}\tilde\mu_{j,t}\,\Big|\,\mathcal{F}_{t-1}\big)
#     =\int_0^1 f_{a,t}(x)\,\mathbb{P}\Big(\tilde\mu_{j,t}<x\ \forall j\ne a\Big)\,\mathrm dx
#     =\int_0^1 f_{a,t}(x)\prod_{j\ne a}F_{j,t}(x)\,\mathrm dx,$$ where the product uses the *conditional* independence of the draws given the history (their distributions depend on $\mathcal{F}_{t-1}$ through the posterior parameters, but given those parameters the draws are independent), and the integral is over the law of $\tilde\mu_{a,t}$. Since the events $\{\tilde\mu_{a,t}>\max_{j\ne a}\tilde\mu_{j,t}\}$, $a=1,\dots,K$, are disjoint and exhaust all but a null set, $\sum_aq_t(a)=1$.
# 
# **Probability matching.** The integrand $f_{a,t}(x)\prod_{j\ne a}F_{j,t}(x)$ is the joint density that $\mu_a=x$ *and* every other mean is below $x$; integrating over $x$ gives the posterior probability that arm $a$ has the largest mean. Thus $q_t(a)=\mathbb{P}(a=\arg\max_j\mu_j\mid\mathcal{F}_{t-1})$: TS plays each arm with exactly its posterior probability of being optimal --- "probability matching" \[RVKOW18\], Chapter 3.
# 
# **Randomized history-dependent policy.** Conditional on $\mathcal{F}_{t-1}$, the action $A_t$ is a deterministic function (argmax) of the random vector $(\tilde\mu_{1,t},\dots,\tilde\mu_{K,t})$; once those draws are generated the maximiser is fixed. But the draws are random --- given the history, the arms' posterior draws are mutually independent, with distributions determined by $\mathcal{F}_{t-1}$ --- so $A_t$ has the non-degenerate conditional law $q_t(\cdot)$: TS is a *randomized* policy. The law $q_t$ depends on the whole history through the posterior parameters, so it is also *history-dependent*. Neither property is lost by the fact that the argmax step is deterministic --- the randomness lives in the sampling step, exactly as in $\varepsilon$-greedy where the exploit/explore coin is random.

# ## D(d) Terminal recommendations: posterior expected simple regret versus posterior error probability
# 
# Let $p_{a,T}=\mathbb{P}(a=\arg\max_j\mu_j\mid\mathcal{F}_T)$ be the posterior optimality probability of arm $a$ (computable by Monte Carlo or, for small $K$, by the integral of D(c) with the terminal posteriors), $m_{a,T}=\mathrm{E}[\mu_a\mid\mathcal{F}_T]$ the posterior mean, and $M_T=\mathrm{E}[\mu^\star\mid\mathcal{F}_T]$ the posterior expected best mean. For a recommendation $\hat a$ the *posterior expected simple regret* is $$\mathrm{E}[\mu^\star-\mu_{\hat a}\mid\mathcal{F}_T]\ =\ M_T-m_{\hat a,T},$$ which is minimised by $\hat a^{\mathrm{SR}}_T=\arg\max_am_{a,T}$, the arm with the largest posterior mean. The *posterior probability of a wrong selection* is $\mathbb{P}(\hat a\ne a^\star\mid\mathcal{F}_T)=1-p_{\hat a,T}$, minimised by $\hat a^{\mathrm{Err}}_T=\arg\max_ap_{a,T}$, the arm with the largest posterior optimality probability.
# 
# **Must they agree?** No, not even for $K=2$. Take independent posteriors $\mu_1\sim\mathrm{Beta}(1,3)$ and $\mu_2\sim\mathrm{Beta}(3,10)$. The posterior means are $m_1=\frac14=0.25$ and $m_2=\frac3{13}\approx0.2308$, so the simple-regret rule recommends arm 1. The optimality probability of arm 1 is $p_1=\mathbb{P}(\mu_1>\mu_2\mid\mathcal{F}_T)$. Conditioning on $\mu_2=y$ and using $F_1(y)=1-(1-y)^3$, $$\begin{aligned}
#     \mathbb{P}(\mu_2>\mu_1)&=\int_0^1f_2(y)\,\mathbb{P}(\mu_1<y)\,\mathrm dy=\int_0^1660\,y^2(1-y)^9\big[1-(1-y)^3\big]\,\mathrm dy\\
#     &=1-660\,B(3,13)=1-660\cdot\frac{2!\,12!}{15!}=1-\frac{44}{91}=\frac{47}{91}\approx0.5165,
# \end{aligned}$$ so $p_1=\frac{44}{91}\approx0.4835<\frac12$ (quadrature gives $0.483516$; a seeded Monte Carlo with $2\times10^6$ draws, seed 20261127, gives $0.48353$ for $p_1$ and $0.51647$ for its complement, each $\pm0.00035$). The error-probability rule recommends arm 2. The mechanism is that arm 1's posterior is wide (variance $\frac{1\cdot3}{4^2\cdot5}=0.0375$) while arm 2's is narrow ($\frac{3\cdot10}{13^2\cdot14}\approx0.0126$): the mean rule compares typical values, the probability rule compares whole distributions, and a wide distribution can be the maximum with probability close to $\frac12$ even when its mean is lower. The handout's prescribed TS recommendation is the posterior-mean maximiser $\hat a^{\mathrm{SR}}_T$; we also report the empirical-best rule for every method as a common diagnostic.

# ## D(e) Three different claims
# 
# (i) *Posterior probability.* $\mathbb{P}(\hat a_T\ne a^\star\mid\mathcal{F}_T)=1-p_{\hat a,T}$ is a statement under the Bayesian model: it averages over the prior, not over repetitions at a fixed $\boldsymbol\mu$. It is a function of the observed history. It is exact *as a Bayesian computation* but says nothing by itself about how often the rule would be wrong if the experiment were repeated at the true $\boldsymbol\mu$.
# 
# (ii) *Empirical error rate.* In Part G we run $M$ independent repetitions at a fixed $\boldsymbol\mu$ and report $\frac1M\sum_r\mathbf{1}\{\hat a_T^{(r)}\ne a^\star\}$ with a Wilson interval. This is a frequentist estimate at that $\boldsymbol\mu$; it is valid for that instance only, and its accuracy is limited by $M$.
# 
# (iii) *Uniform $\delta$-correct BAI.* A fixed-confidence guarantee states $\mathbb{P}_{\boldsymbol\mu}(\hat a_\tau\ne a^\star)\le\delta$ *simultaneously for every admissible $\boldsymbol\mu$*, for a stopping time $\tau$ that is finite a.s. This is a much stronger statement than (ii), which concerns one $\boldsymbol\mu$, and than (i), which concerns none in the frequentist sense.
# 
# **Why a TS run plus a credible-probability threshold does not give (iii).** Suppose one stops at $\tau=\min\{t:\max_ap_{a,t}\ge1-\delta\}$ and recommends $\hat a_\tau=\arg\max_ap_{a,\tau}$. Under the Bayesian model this *is* a valid posterior statement: conditional on the observed history, $\mathbb{P}(\hat a_\tau\ne a^\star\mid\mathcal{F}_\tau)=1-p_{\hat a_\tau,\tau}\le\delta$ --- no optional-stopping correction is needed, because the posterior is a conditional law given the data, including the data that triggered the stop. What it does not give is claim (iii): a bound on $\mathbb{P}_{\boldsymbol\mu}(\hat a_\tau\ne a^\star)$ for each fixed $\boldsymbol\mu$ simultaneously. The posterior averages over the prior, so if the true $\boldsymbol\mu$ lies where the prior puts little mass (e.g. Beta(1,1) priors on a two-arm instance with means $0.01$ and $0.012$), the conditional guarantee can hold on histories that arise with high frequency at that $\boldsymbol\mu$ while the frequentist error is large: the histories on which the posterior is confident are themselves selected by the data, and at an atypical $\boldsymbol\mu$ they may be confident about the wrong arm. Turning the posterior statement into (iii) requires a direct frequentist analysis of the stopping rule (e.g. the time-uniform confidence intervals of Option H2 in Part H); an ordinary TS run supplies neither.

# # Part E. Gradient Bandit with a Predictable Baseline

# ## E(a) Softmax Jacobian, score function, and $\nabla J$
# 
# **Jacobian.** Write $Z=\sum_je^{\theta(j)}$. For fixed $j$, $$\frac{\partial\pi_{\boldsymbol\theta}(a)}{\partial\theta(j)}
#     =\frac{e^{\theta(a)}\mathbf{1}\{a=j\}}{Z}-\frac{e^{\theta(a)}}{Z}\cdot\frac{e^{\theta(j)}}{Z}
#     =\pi_{\boldsymbol\theta}(a)\big(\mathbf{1}\{a=j\}-\pi_{\boldsymbol\theta}(j)\big).$$ The Jacobian $\partial\boldsymbol\pi/\partial\boldsymbol\theta$ is therefore $\mathrm{diag}(\boldsymbol\pi)-\boldsymbol\pi\boldsymbol\pi^{\!\top}$, symmetric, with row and column sums zero (because $\sum_a\mathbf{1}\{a=j\}=1=\sum_a\pi(a)$) --- the softmax is invariant along the direction $\mathbf 1$.
# 
# **Score.** $\log\pi_{\boldsymbol\theta}(a)=\theta(a)-\log Z$, so $\nabla_{\boldsymbol\theta}\log\pi_{\boldsymbol\theta}(a)=\mathbf e_a-\nabla_{\boldsymbol\theta}\log Z=\mathbf e_a-\boldsymbol\pi_{\boldsymbol\theta}$, since $\partial\log Z/\partial\theta(j)=e^{\theta(j)}/Z=\pi_{\boldsymbol\theta}(j)$.
# 
# **Coordinate formula and score representation of $\nabla J$.** By the product rule, $$\frac{\partial J}{\partial\theta(j)}=\sum_a\mu_a\,\pi_{\boldsymbol\theta}(a)\big(\mathbf{1}\{a=j\}-\pi_{\boldsymbol\theta}(j)\big)
#     =\mu_j\pi_{\boldsymbol\theta}(j)-\Big(\sum_a\mu_a\pi_{\boldsymbol\theta}(a)\Big)\pi_{\boldsymbol\theta}(j)
#     =\pi_{\boldsymbol\theta}(j)\big(\mu_j-J(\boldsymbol\theta)\big),$$ i.e. $\nabla J(\boldsymbol\theta)=\mathrm{diag}(\boldsymbol\pi)(\boldsymbol\mu-J\mathbf 1)=\boldsymbol\pi\odot(\boldsymbol\mu-J(\boldsymbol\theta)\mathbf 1)$, a vector whose entries sum to zero. Alternatively, using $\nabla\log\pi_{\boldsymbol\theta}(a)=\mathbf e_a-\boldsymbol\pi_{\boldsymbol\theta}$, $$\nabla J(\boldsymbol\theta)=\sum_a\pi_{\boldsymbol\theta}(a)\,\mu_a\,\nabla_{\boldsymbol\theta}\log\pi_{\boldsymbol\theta}(a)
#     =\mathrm{E}_{A\sim\pi_{\boldsymbol\theta}}\big[\mu_A(\mathbf e_A-\boldsymbol\pi_{\boldsymbol\theta})\big],$$ the score-function (REINFORCE) representation: the expectation of $\mu_A$ times the score of the action.

# ## E(b) Unbiasedness of the observable gradient estimate and the update
# 
# Since $\mu_{A_t}$ is unknown, replace it by the observed $Y_t$ and subtract a baseline. Fix $t>K$ and condition on $\mathcal{F}_{t-1}$. The policy $\boldsymbol\pi_t:=\boldsymbol\pi_{\boldsymbol\theta_t}$ is $\mathcal{F}_{t-1}$-measurable (the update uses only past rewards), and so is any scalar $b_t$ that is $\mathcal{F}_{t-1}$-measurable. Consider $$\hat{\mathbf g}_t=(Y_t-b_t)\big(\mathbf e_{A_t}-\boldsymbol\pi_t\big).$$ By iterated conditional expectation, $\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1}]=\mathrm{E}\big[\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1},A_t]\mid\mathcal{F}_{t-1}\big]$. Given $\mathcal{F}_{t-1}$ and $A_t=a$, $\mathrm{E}[Y_t\mid\mathcal{F}_{t-1},A_t=a]=\mu_a$ by the model, so $$\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1},A_t=a]=(\mu_a-b_t)(\mathbf e_a-\boldsymbol\pi_t).$$ Averaging over $A_t\sim\pi_t$, $$\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1}]=\sum_a\pi_t(a)(\mu_a-b_t)(\mathbf e_a-\boldsymbol\pi_t)
#     =\underbrace{\sum_a\pi_t(a)\mu_a(\mathbf e_a-\boldsymbol\pi_t)}_{=\,\nabla J(\boldsymbol\theta_t)}
#     \ -\ b_t\underbrace{\sum_a\pi_t(a)(\mathbf e_a-\boldsymbol\pi_t)}_{=\,\boldsymbol\pi_t-\boldsymbol\pi_t\,=\,\mathbf 0}
#     =\nabla J(\boldsymbol\theta_t).$$ The baseline term vanishes because the score has mean zero under the policy; hence *any* predictable baseline leaves the estimator unbiased. The update is $$\boxed{\ \boldsymbol\theta_{t+1}=\boldsymbol\theta_t+\alpha_t\,\hat{\mathbf g}_t\ },\qquad \hat{\mathbf g}_t=(Y_t-b_t)(\mathbf e_{A_t}-\boldsymbol\pi_{\boldsymbol\theta_t}),$$ with the historical-mean baseline $b_{t+1}=b_t+(Y_t-b_t)/t$ updated *after* the preference update so that $b_t$ is $\mathcal{F}_{t-1}$-measurable.
# 
# **Where the randomness enters.** Through $A_t$: the direction $\mathbf e_{A_t}-\boldsymbol\pi_t$ is random, with conditional mean $\mathbf 0$; this is the only source of randomness in the score part. Through $Y_t$: given $A_t=a$, $Y_t$ has mean $\mu_a$ and fluctuates around it (Bernoulli noise); this noise enters multiplicatively through $Y_t-b_t$ and is unbiased because $\mathrm{E}[Y_t-b_t\mid\mathcal{F}_{t-1},A_t]=\mu_{A_t}-b_t$. At the level of the *external* random sources the two are independent: the learner's sampler (a uniform or categorical draw) and the arm's reward stream are generated independently of each other. The *realised* variables $A_t$ and $Y_t$, however, are not independent unconditionally --- the conditional law of $Y_t$ depends on which arm $A_t$ turned out to be --- and the iterated-conditional-expectation argument above uses exactly that dependence: first $\mathrm{E}[\cdot\mid\mathcal{F}_{t-1},A_t]$ (reward noise averaged over the chosen arm's distribution), then the average over $A_t\sim\pi_t$.
# 
# **Why stochastic gradient *ascent*.** $\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1}]=\nabla J(\boldsymbol\theta_t)$, so the expected increment $\alpha_t\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1}]=\alpha_t\nabla J(\boldsymbol\theta_t)$ points *uphill* for $J$; the single-step direction $\hat{\mathbf g}_t$ is a noisy, unbiased estimate of the gradient (it is not the gradient itself, which needs $\boldsymbol\mu$). It is ascent (not descent) because $J$ is a reward to be maximised.

# ## E(c) Updating the baseline first: a biased estimator
# 
# Suppose the programmer first updates $b_t^+=b_t+\rho_t(Y_t-b_t)$ with $\rho_t$ predictable and scalar, and then uses $Y_t-b_t^+$ in the preference update: $$\tilde{\mathbf g}_t=(Y_t-b_t^+)(\mathbf e_{A_t}-\boldsymbol\pi_t),\qquad Y_t-b_t^+=(1-\rho_t)(Y_t-b_t).$$ Conditioning exactly as in E(b), $$\mathrm{E}[\tilde{\mathbf g}_t\mid\mathcal{F}_{t-1}]=(1-\rho_t)\sum_a\pi_t(a)(\mu_a-b_t)(\mathbf e_a-\boldsymbol\pi_t)=(1-\rho_t)\,\nabla J(\boldsymbol\theta_t).$$ So the estimator is biased by the factor $(1-\rho_t)$: $\mathrm{E}[\tilde{\mathbf g}_t\mid\mathcal{F}_{t-1}]=(1-\rho_t)\nabla J(\boldsymbol\theta_t)$, i.e. the effective step size changes from $\alpha_t$ to $\alpha_t(1-\rho_t)$. For $0<\rho_t<1$ this shrinks the magnitude but keeps the direction (ascent). For $\rho_t>1$ the factor is negative and the update points *against* the gradient --- a sign flip, not a rescaling. For $\rho_t=1$ the step vanishes. The prescribed $\rho_t=1/t$ satisfies $0<\rho_t\le1$ for all $t\ge1$: for large $t$ the effective step is $\alpha_t\frac{t-1}{t}$, asymptotically indistinguishable from $\alpha_t$; for $t=1$ (without forced initialization) $\rho_1=1$ gives $1-\rho_1=0$, so the first update is completely cancelled, $\tilde{\mathbf g}_1=\mathbf 0$ --- the programmer's variant skips the first gradient step entirely. Because $b_t^+$ is a scalar, the factor $(1-\rho_t)$ multiplies the whole vector: this is a multiplicative change of step size (possibly a sign flip if $\rho_t>1$), not an arbitrary change of direction. An arbitrary change of direction would require the baseline to depend on $A_t$ (e.g. $b^+(A_t)$), which would re-weight the arms differently and is not what happens here.

# ## E(d) What is fixed and what changes; one-step regret and cumulative regret
# 
# **Fixed.** The mean vector $\boldsymbol\mu$, the function $J(\cdot)$, and the mapping $\boldsymbol\theta\mapsto\boldsymbol\pi_{\boldsymbol\theta}$ are fixed properties of the instance. **Changes.** The preference vector $\boldsymbol\theta_t$ (hence the policy $\boldsymbol\pi_t$), the baseline $b_t$, and the information in $\mathcal{F}_{t-1}$ change with $t$ as rewards are observed. GB is therefore a sequence of policies $\boldsymbol\pi_1,\boldsymbol\pi_2,\dots$ generated while learning, not a single fixed policy optimised offline.
# 
# **One-step regret.** By Part A, the expected one-step regret of GB at round $t$ is $\mu^\star-V(\boldsymbol\pi_t)=\mu^\star-J(\boldsymbol\theta_t)$, because $\boldsymbol\pi_t$ is the action distribution at round $t$. For the forced rounds $t\le K$ the policy is deterministic on arm $t$, with regret $\Delta_t$.
# 
# **Cumulative regret.** Summing, $$\mathrm{Reg}(T)=\sum_{t=1}^K\Delta_t+\sum_{t=K+1}^T\mathrm{E}\big[\mu^\star-J(\boldsymbol\theta_t)\big],$$ where $\boldsymbol\theta_{K+1}=\mathbf 0$ so $J(\boldsymbol\theta_{K+1})=\bar\mu$ (the uniform policy), and the later gaps depend on the random $\boldsymbol\theta_t$. The sequence $\mu^\star-J(\boldsymbol\theta_t)$ is the per-round price of the current policy; the cumulative regret is its sum (plus the forced pulls), not the terminal gap.
# 
# **Does unbiasedness imply a logarithmic regret bound?** No. Unbiasedness says $\mathrm{E}[\hat{\mathbf g}_t\mid\mathcal{F}_{t-1}]=\nabla J(\boldsymbol\theta_t)$; it does not control (i) the *variance* of $\hat{\mathbf g}_t$, which at a fixed policy $\mathbf p$ contains the reward-noise term $\sum_ap(a)\mathrm{Var}(Y\mid A=a)\,\|\mathbf e_a-\mathbf p\|^2$ plus a term from the random direction and does not shrink automatically; (ii) the step sizes $\alpha_t$: with a constant $\alpha$ the iterate keeps jittering and the terminal policy is random with a non-zero gap, and the convergence of the iterate under a decreasing schedule is itself a theorem that must be proved for this objective and noise model (it is not required here); or (iii) the geometry: every entry of $\nabla J$ is $\pi_t(a)(\mu_a-J(\boldsymbol\theta_t))$, so as $\boldsymbol\pi_t$ concentrates on any arm (right or wrong) the gradient becomes tiny in every coordinate and the dynamics slow down --- the same flatness that makes $J$ approach $\mu^\star$ only at infinity (E(e)). A logarithmic regret bound for GB requires a convergence theorem for stochastic gradient ascent with a specific step-size schedule, and even then the constant depends on the gaps. Part G illustrates (i)--(iii) rather than any rate: with $\alpha=0.10$ on the separated instance the mean regret grows by $70.6$ over rounds $1$--$2500$ and by only $5.9$ over rounds $2501$--$5000$, and the terminal policy gap is non-zero ($0.0017$) --- a slowing but not provably logarithmic curve.

# ## E(e) Shift invariance, the zero-sum invariant, and why no finite $\boldsymbol\theta$ is optimal
# 
# **Shift invariance.** For any constant $c$, $\pi_{\boldsymbol\theta+c\mathbf 1}(a)=e^{\theta(a)+c}/\sum_je^{\theta(j)+c}=e^{\theta(a)}/\sum_je^{\theta(j)}=\pi_{\boldsymbol\theta}(a)$. Hence $J$ depends on $\boldsymbol\theta$ only through preference differences.
# 
# **The sum of preferences is preserved.** Every update is $\boldsymbol\theta_{t+1}=\boldsymbol\theta_t+\alpha_t(Y_t-b_t)(\mathbf e_{A_t}-\boldsymbol\pi_t)$, and $\mathbf 1^{\!\top}(\mathbf e_{A_t}-\boldsymbol\pi_t)=1-\sum_a\pi_t(a)=0$. Therefore $\sum_a\theta_{t+1}(a)=\sum_a\theta_t(a)$ for every $t$, and since $\boldsymbol\theta_{K+1}=\mathbf 0$ the sum is zero forever (Part G verifies this to machine precision). Together with shift invariance this means the dynamics live on the $(K-1)$-dimensional subspace $\{\sum_a\theta(a)=0\}$ without loss of generality.
# 
# **No finite maximiser.** Since every $\pi_{\boldsymbol\theta}(a)>0$ for finite $\boldsymbol\theta$ and the best arm is unique, $$\mu^\star-J(\boldsymbol\theta)=\sum_a\pi_{\boldsymbol\theta}(a)\Delta_a\ \ge\ \pi_{\boldsymbol\theta}(a)\Delta_a>0\quad\text{for any suboptimal }a,$$ so $J(\boldsymbol\theta)<\mu^\star$ for every finite $\boldsymbol\theta$: the supremum $\mu^\star$ is approached only as $\theta(a^\star)-\theta(a)\to\infty$ for all $a\ne a^\star$. The limiting object is the deterministic best-arm policy; the *preference differences* are what carry the learning, and their scale diverges along the path to the optimum.
# 
# **Positivity is not exploration.** For finite $\boldsymbol\theta$, $\pi_{\boldsymbol\theta}(a)>0$ for every arm --- but a probability of $10^{-30}$ is positive and useless. Exploration requires the probability of suboptimal arms to be large enough, for long enough, to collect information; GB's probability of a suboptimal arm is governed by $\theta(a^\star)-\theta(a)$, which can grow very large (premature concentration, Part G(c)) and never come back at a useful rate. Neither positivity nor unbiasedness proves that the algorithm visits arms enough to learn the right ordering, nor that $\boldsymbol\theta_t$ converges to the right face; that requires a separate analysis.

# ## E(f) The variance-minimising baseline
# 
# Fix the policy $\mathbf p=\boldsymbol\pi_{\boldsymbol\theta}$, let $\mathbf s=\mathbf e_A-\mathbf p$ for $A\sim\mathbf p$, and consider $\mathbf X_b=(Y-b)\mathbf s$. Its mean is $\nabla J(\boldsymbol\theta)$ for every $b$ (E(b)), so minimising the trace of the covariance is the same as minimising $\mathrm{E}\|\mathbf X_b\|^2$. Write $\mathrm{E}\|s\|^2=\mathrm{E}\|\mathbf e_A-\mathbf p\|^2=1-\|\mathbf p\|^2$ (since $\mathrm{E}\mathbf e_A=\mathbf p$ and $\|\mathbf e_A\|^2=1$), and let $W=\|\mathbf s\|^2$. Then $$\mathrm{E}\|\mathbf X_b\|^2=\mathrm{E}\big[(Y-b)^2W\big]=\mathrm{E}[Y^2W]-2b\,\mathrm{E}[YW]+b^2\,\mathrm{E}[W].$$ This is a convex quadratic in $b$ with minimiser $$\boxed{\ b^\ast=\frac{\mathrm{E}[Y\,W]}{\mathrm{E}[W]}=\frac{\mathrm{E}\big[Y\,\|\mathbf e_A-\mathbf p\|^2\big]}{\mathrm{E}\|\mathbf e_A-\mathbf p\|^2}\ }.$$ Since $W=1+\|\mathbf p\|^2-2p(A)$ depends on $A$ only, $$\mathrm{E}[Y\,W]=\sum_ap(a)\,\mu_a\big(1+\|\mathbf p\|^2-2p(a)\big)=J(\boldsymbol\theta)\big(1+\|\mathbf p\|^2\big)-2\sum_ap(a)^2\mu_a,$$ and $\mathrm{E}[W]=1-\|\mathbf p\|^2$, so $b^\ast$ is *not* $J(\boldsymbol\theta)$ in general: it is a weighted average of the arm means with weights $p(a)(1+\|\mathbf p\|^2-2p(a))$, which down-weights arms with large $p(a)$ (for the arm with $p(a)\approx1$ the weight is $\approx p(a)(1-p(a))^2\approx0$). The exact condition for $b^\ast=J(\boldsymbol\theta)$ is $\mathrm{Cov}\big(Y,\|\mathbf e_A-\mathbf p\|^2\big)=0$, i.e. $\sum_ap(a)\mu_aW(a)=J\sum_ap(a)W(a)$; the uniform policy satisfies it ($W$ constant), and so does any policy on an instance whose arm means are all equal, but a generic non-uniform policy does not.
# 
# **"Any baseline reduces variance".** False. Taking $b=0$ (no baseline) gives $\mathrm{E}\|X_0\|^2=\mathrm{E}[Y^2W]$; taking $b=b^\ast$ reduces it to $\mathrm{E}\|X_{b^\ast}\|^2=\mathrm{E}\|X_0\|^2-\mathrm{E}[W]\,(b^\ast)^2$. But an arbitrary baseline can *increase* the variance: $\mathrm{E}\|X_b\|^2=\mathrm{E}\|X_{b^\ast}\|^2+\mathrm{E}[W]\,(b-b^\ast)^2$, so any $b$ with $|b-b^\ast|>|b^\ast|$ is worse than no baseline at all. The historical-mean baseline $b_t$ (the running average of all past rewards) is a proxy for $J(\boldsymbol\theta_t)$ (which coincides with $b^\ast$ only when $\mathrm{Cov}(Y,\|\mathbf e_A-\mathbf p\|^2)=0$, e.g. for a uniform policy), so it reduces variance relative to $b=0$ in typical regimes but is not variance-optimal in the sense of E(f). Part G(c) measures the baseline's *effect on mean regret*, not the variance itself: with $\alpha=1.0$ the baseline reduces the mean regret from $176$ to $91$; with $\alpha=0.01$ the paired difference is $-0.18\pm1.27$, indistinguishable from zero.

# # Part F. A Common Numerical Checkpoint

# ## F(a) $\varepsilon$-greedy probabilities and UCB1 indices
# 
# **$\varepsilon$-greedy.** The empirical maximiser is $g_{15}=1$ (ties between arms 2 and 3 are irrelevant). With $\varepsilon=0.15$ the exploration probability per arm is $\varepsilon/K=0.05$, so $$p_{15}=(0.90,\ 0.05,\ 0.05).$$ **UCB1.** With $t=15$, $\sqrt{2\log15}=2.327252$, so the bonus is $c(15,n)=2.327252/\sqrt n$:
# 
# <div class="center">
# 
# | arm $a$                       |     1      |     2      |          3          |
# |:------------------------------|:----------:|:----------:|:-------------------:|
# | $N_{14}(a)$                   |     8      |     4      |          2          |
# | $c(15,N_{14}(a))$             | $0.822808$ | $1.163626$ |     $1.645615$      |
# | $U_{15}(a)=\hat\mu_{14}(a)+c$ | $1.447808$ | $1.663626$ | $\mathbf{2.145615}$ |
# 
# </div>
# 
# The UCB1 action is $A_{15}=3$. **Why an index above one is permissible.** The index is not a probability or a prediction of the reward; it is the empirical mean plus a *confidence radius*, an upper confidence bound on the mean. Since the radius $c(15,2)=1.646$ exceeds $1-\hat\mu_{14}(3)=0.5$, the bound exceeds the range $[0,1]$ of the mean itself. This is harmless because the index is only compared with other indices, never used as a reward: a loose bound on a rarely sampled arm is exactly the optimism that makes UCB1 explore arm 3 despite its low empirical mean.

# **Shared implementation (used by Parts F, G and H).** Numerical primitives, the four learners, the simulator, the seeded stream helpers and the statistics helpers are defined once here. The learners see only $(A_t,Y_t)$; the true means live only inside `simulate`.

# In[2]:


def softmax_policy(theta):
    """Row-wise numerically stable softmax; theta: (..., K) -> probabilities."""
    z = theta - theta.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# In[3]:


def log_softmax(theta):
    """Row-wise log softmax computed without forming exp of large numbers."""
    z = theta - theta.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


# In[4]:


def ucb_index(mu_hat, n, t):
    """UCB1 index mu_hat + sqrt(2 log t / n); t is the current 1-based round."""
    return mu_hat + np.sqrt(2.0 * math.log(t) / n)


# In[5]:


def beta_posterior(s, n, u0=1.0, v0=1.0):
    """Beta(u0 + s, v0 + n - s): posterior after s successes in n pulls."""
    return u0 + s, v0 + n - s


# In[6]:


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


# In[7]:


def ci_mean(x, z=Z95):
    """Mean, standard error and pointwise normal 95% interval."""
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    return m, se, m - z * se, m + z * se


# In[8]:


def wilson(k, n, z=Z95):
    """Wilson score interval for a binomial proportion (centre, low, high)."""
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre, max(0.0, centre - half), min(1.0, centre + half)


# In[9]:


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


# In[10]:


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


# In[11]:


class UCB1(BanditLearner):
    """Deterministic maximiser of mu_hat + sqrt(2 log t / N); smallest index on ties."""

    name = "UCB1"

    def action_probs(self, t):
        p = np.zeros((self.M, self.K))
        p[np.arange(self.M), np.argmax(ucb_index(self.mu_hat, self.N, t), axis=1)] = 1.0
        return p

    def act(self, t):
        return np.argmax(ucb_index(self.mu_hat, self.N, t), axis=1)


# In[12]:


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


# In[13]:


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


# In[14]:


def sample_categorical(p, rng):
    """One draw per row of p (M, K) from Categorical(p) using one uniform per row."""
    c = rng.random(p.shape[0])
    return np.minimum((c[:, None] > np.cumsum(p, axis=1)).sum(axis=1), p.shape[1] - 1)


# In[15]:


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


# In[16]:


def stream_seed(seed, key):
    """Integer spawn key for a (possibly string-valued) stream name."""
    import hashlib
    digest = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return np.random.SeedSequence(seed, spawn_key=(int.from_bytes(digest, "big"),))


# In[17]:


def make_streams(seed, M, K, T, mu, key):
    """Reward uniforms U[r, a, n] from the environment stream `key`."""
    return np.random.default_rng(stream_seed(seed, key)).random((M, K, T))


# In[18]:


def action_rng(seed, key):
    """Separate reproducible stream for a learner's action randomisation."""
    return np.random.default_rng(stream_seed(seed, key))


# In[19]:


# F(a): empirical means, eps-greedy probabilities, UCB1 indices
N14 = np.array([8, 4, 2]); S14 = np.array([5, 2, 1]); t_ck, eps_ck = 15, 0.15
mu_hat14 = S14 / N14
bonus = np.sqrt(2 * np.log(t_ck) / N14)
ucb15 = mu_hat14 + bonus
g15 = int(np.argmax(mu_hat14))
p_eps15 = np.full(3, eps_ck / 3); p_eps15[g15] += 1 - eps_ck
print("empirical means      :", np.round(mu_hat14, 6))
print("sqrt(2 log 15)       :", f"{math.sqrt(2*math.log(15)):.6f}")
print("UCB bonuses c(15,n)  :", np.round(bonus, 6))
print("UCB1 indices         :", np.round(ucb15, 6), "-> action", int(np.argmax(ucb15)) + 1)
print("eps-greedy p_15      :", np.round(p_eps15, 4))


# ## F(b) Thompson-sampling posteriors and action probabilities
# 
# With Beta$(1,1)$ priors the posteriors are $\mathrm{Beta}(u_a,v_a)=\mathrm{Beta}(S_{14}(a)+1,\ N_{14}(a)-S_{14}(a)+1)$:
# 
# <div class="center">
# 
# | arm $a$                              |          1           |          2           |          3           |
# |:-------------------------------------|:--------------------:|:--------------------:|:--------------------:|
# | posterior                            | $\mathrm{Beta}(6,4)$ | $\mathrm{Beta}(3,3)$ | $\mathrm{Beta}(2,2)$ |
# | mean $u/(u+v)$                       |      $0.600000$      |      $0.500000$      |      $0.500000$      |
# | variance $uv/((u{+}v)^2(u{+}v{+}1))$ |      $0.021818$      |      $0.035714$      |      $0.050000$      |
# | $q_{15}(a)$ (quadrature)             |      $0.464007$      |      $0.246709$      |      $0.289284$      |
# | $q_{15}(a)$ (MC, $2\times10^5$)      |      $0.463365$      |      $0.246905$      |      $0.289730$      |
# | MC standard error                    |      $0.001115$      |      $0.000964$      |      $0.001014$      |
# | $z$-score (MC $-$ quadrature)/SE     |       $-0.58$        |       $+0.20$        |       $+0.44$        |
# 
# </div>
# 
# The posterior-mean maximiser is arm 1 ($0.600$ vs $0.500$); ties between arms 2 and 3 are broken towards arm 2. **Action probabilities.** By D(c), $q_{15}(a)=\int_0^1f_{a,15}(x)\prod_{j\ne a}F_{j,15}(x)\,\mathrm dx$ with $f$, $F$ the Beta densities and CDFs above. Adaptive quadrature on $[0,1]$ gives the values in the table; they sum to $1.000000$ ($|{\sum_aq_{15}(a)-1}|<10^{-15}$). The Monte Carlo check draws $\tilde\mu_{a}\sim\mathrm{Beta}(u_a,v_a)$ independently for the three arms in each of $2\times10^5$ repetitions and records the argmax; all three $z$-scores lie in $[-0.6,0.6]$, so the quadrature and Monte Carlo agree well within the standard error. **The posterior means are not the action probabilities.** The posterior means $(0.6,0.5,0.5)$ would predict arm 1 with "probability" $0.6$ if misused, and give no normalised distribution at all; the true TS probabilities are $(0.464,0.247,0.289)$, which sum to one and are strictly positive for every arm. Note that arm 3, with the *same* posterior mean as arm 2, has a *higher* TS probability ($0.289$ vs $0.247$) because its posterior is wider (variance $0.05$ vs $0.036$): TS favours uncertain arms, posterior-mean greedy would not.

# In[20]:


# F(b): TS posteriors, means, variances, action probabilities (quadrature) and MC check
al15, be15 = S14 + 1, N14 - S14 + 1
post_mean = al15 / (al15 + be15)
post_var = al15 * be15 / ((al15 + be15) ** 2 * (al15 + be15 + 1))
q15 = ts_action_probs(al15, be15)
for a in range(3):
    print(f"arm {a+1}: Beta({al15[a]:.0f},{be15[a]:.0f})  mean {post_mean[a]:.6f}  var {post_var[a]:.6f}  q(a) {q15[a]:.6f}")
print("posterior-mean maximiser:", int(np.argmax(post_mean)) + 1)
print("sum q:", f"{q15.sum():.15f}")
rng = np.random.default_rng(2026); n_mc = 200_000
draws = rng.beta(al15, be15, size=(n_mc, 3))
am = np.argmax(draws, axis=1)
mc = np.bincount(am, minlength=3) / n_mc
se = np.sqrt(mc * (1 - mc) / n_mc)
print("MC estimates (seed 2026, n=200000):", np.round(mc, 6))
print("MC standard errors              :", np.round(se, 6))
print("z-scores (MC - quadrature)/SE    :", np.round((mc - q15) / se, 2))
assert np.all(np.abs(mc - q15) < 3 * se) and abs(q15.sum() - 1) < 1e-12


# ## F(c) Gradient-bandit update diagnostic
# 
# **Policy.** With $\boldsymbol\theta_{15}=(\log2,0,-\log2)$, $e^{\theta}=(2,1,\tfrac12)$ and $Z=3.5$, so $$\pi_{\boldsymbol\theta_{15}}=\Big(\tfrac47,\ \tfrac27,\ \tfrac17\Big)=(0.571429,\ 0.285714,\ 0.142857).$$ **Stipulated observation** $A_{15}=2$, $Y_{15}=1$. The baseline is $b_{15}=4/7$ and the advantage $d=Y_{15}-b_{15}=3/7$. The score of arm 2 is $\mathbf e_2-\boldsymbol\pi_{15}=(-4/7,\ 5/7,\ -1/7)$, hence $$\hat{\mathbf g}_{15}=\frac37\Big(-\frac47,\ \frac57,\ -\frac17\Big)=\Big(-\frac{12}{49},\ \frac{15}{49},\ -\frac3{49}\Big)=(-0.244898,\ 0.306122,\ -0.061224).$$ With $\alpha=0.2$, $$\begin{aligned}
#     \boldsymbol\theta_{16}&=\boldsymbol\theta_{15}+0.2\,\hat{\mathbf g}_{15}
#     =(0.693147-0.048980,\ 0+0.061224,\ -0.693147-0.012245)\\
#     &=(0.644168,\ 0.061224,\ -0.705392).
# \end{aligned}$$ The new policy (stable softmax, $m=\max_a\theta_{16}(a)=0.644168$): $e^{\theta-m}=(1,\ e^{-0.582943},e^{-1.349560})=(1,0.558253,0.259354)$, $Z'=1.817607$, $$\pi_{\boldsymbol\theta_{16}}=(0.550174,\ 0.307136,\ 0.142690),\qquad \sum_a\theta_{16}(a)=0\ \text{(to machine precision, }1.1\times10^{-16}\text{)}.$$ The baseline is then updated: $b_{16}=b_{15}+(Y_{15}-b_{15})/15=\frac47+\frac{3/7}{15}=\frac47+\frac1{35}=\frac{20}{35}+\frac1{35}=\frac{21}{35}=\frac35=\boxed{0.600000}$.
# 
# **Signs of the increments.** $\Delta\theta(2)=\alpha\,d\,(1-\pi_2)=+0.2\cdot\frac37\cdot\frac57>0$: the chosen arm had a reward above the baseline, so its preference increases. For $a\ne2$, $\Delta\theta(a)=\alpha\,d\,(0-\pi_a)<0$: every other arm's preference decreases by an amount proportional to its current probability ($|\Delta\theta(1)|:|\Delta\theta(3)|=\pi_1:\pi_3=4:1$). Since $\mathbf 1^{\!\top}\hat{\mathbf g}_{15}=\tfrac37(1-\sum_a\pi_a)=0$, the increments sum to zero and the preference sum stays at its initial value $0$ (E(e)). Had the reward been below the baseline ($Y=0$, $d=-4/7$), all signs would reverse.
# 
# **Other statistics after the same observation.** Arm 2 now has $N_{15}(2)=5$, $S_{15}(2)=3$, so $\hat\mu_{15}=(0.625,\ 0.600,\ 0.500)$ and the TS posteriors become $\mathrm{Beta}(6,4)$, $\mathrm{Beta}(4,3)$, $\mathrm{Beta}(2,2)$ with means $(0.600,\ 0.571,\ 0.500)$. The empirical maximiser and the posterior-mean maximiser are still arm 1.

# In[21]:


# F(c): GB stipulated update with b_15 = 4/7, A_15 = 2, Y_15 = 1, alpha = 0.2
theta15 = np.array([math.log(2), 0.0, -math.log(2)]); b15 = 4 / 7; alpha_ck = 0.2
pi15 = softmax_policy(theta15)
A_ck, Y_ck = 1, 1.0                        # zero-based arm 2
d15 = Y_ck - b15
ghat15 = d15 * (np.eye(3)[A_ck] - pi15)
theta16 = theta15 + alpha_ck * ghat15
pi16 = softmax_policy(theta16)
b16 = b15 + (Y_ck - b15) / 15
print("pi_15     :", np.round(pi15, 6), "= 4/7, 2/7, 1/7")
print("d = Y - b :", f"{d15:.6f}", "= 3/7")
print("g_hat_15  :", np.round(ghat15, 6))
print("exact     :", np.round(np.array([-12, 15, -3]) / 49, 6), "= (-12/49, 15/49, -3/49)")
print("theta_16  :", np.round(theta16, 6), " sum =", f"{theta16.sum():.2e}")
print("pi_16     :", np.round(pi16, 6))
print("b_16      :", f"{b16:.6f}")
assert np.allclose(ghat15, np.array([-12, 15, -3]) / 49) and abs(b16 - 0.6) < 1e-15
# the same observation fed through the library's GB learner reproduces theta_16 exactly
L = GradientBandit(1, 3, alpha_ck); L.theta[:] = theta15; L.b[:] = b15
L.N[:] = N14; L.S[:] = S14
L.rng = np.random.default_rng(0); L._p = pi15
L.observe(15, np.array([A_ck]), np.array([Y_ck]))
assert np.allclose(L.theta[0], theta16) and np.allclose(L.b[0], b16)
print("library GB update matches the hand computation.")
# other statistics after the same observation
N15 = N14 + np.eye(3)[A_ck].astype(int); S15 = S14 + Y_ck * np.eye(3)[A_ck]
print("empirical means after :", np.round(S15 / N15, 6))
print("TS posteriors after   :", [f"Beta({int(s+1)},{int(n-s+1)})" for s, n in zip(S15, N15)],
      "\n                       means", np.round((S15 + 1) / (N15 + 2), 6))


# ## F(d) Conditional expected reward and one-step regret at the checkpoint
# 
# For evaluation only, $\boldsymbol\mu=(0.7,0.5,0.4)$, $\mu^\star=0.7$. Using the *actual* action distributions of each method at $t=15$:
# 
# <div class="center">
# 
# | method               |   action distribution at $t=15$    | $V(p_{15})=p_{15}^{\!\top}\boldsymbol\mu$ | one-step regret $\mu^\star-V$ |     |
# |:---------------------|:----------------------------------:|:-----------------------------------------:|:-----------------------------:|:---:|
# | $\varepsilon$-greedy |       $(0.90,\ 0.05,\ 0.05)$       |        $0.630+0.025+0.020=0.6750$         |           $0.0250$            |     |
# | UCB1                 |   $(0,\ 0,\ 1)$ (deterministic)    |                 $0.4000$                  |           $0.3000$            |     |
# | Thompson sampling    | $(0.464007,\ 0.246709,\ 0.289284)$ |                 $0.5639$                  |           $0.1361$            |     |
# | Gradient bandit      | $(0.571429,\ 0.285714,\ 0.142857)$ |        $0.400+0.143+0.057=0.6000$         |           $0.1000$            |     |
# 
# </div>
# 
# UCB1 has the largest one-step regret because it deterministically pulls the under-sampled arm 3; $\varepsilon$-greedy the smallest because it exploits arm 1, the best arm here. **These four numbers do not establish a finite-horizon ranking.** They are the expected regret of a *single* round, evaluated at a history that was not generated by these algorithms, with a $\boldsymbol\mu$ chosen for evaluation. The cumulative regret $\mathrm{Reg}(T)=\sum_t\mathrm{E}[\mu^\star-V(p_t)]$ depends on how each rule's action distribution evolves over the whole horizon, i.e. on what it learns from the rewards it actually observes: UCB1's high one-step regret at $t=15$ is the price of information about arm 3 that may pay off later, while $\varepsilon$-greedy's low regret here reflects that arm 1 happens to be best and says nothing about its linear long-run regret (Part B). A ranking requires running the algorithms (Part G).

# In[22]:


# F(d): conditional expected reward and one-step regret at the checkpoint (evaluation only)
mu_F = np.array([0.7, 0.5, 0.4])
rows = []
for name, p in [("eps-greedy", p_eps15), ("UCB1", np.eye(3)[int(np.argmax(ucb15))]),
                ("Thompson sampling", q15), ("Gradient bandit", pi15)]:
    v = float(p @ mu_F)
    rows.append((name, np.round(p, 4), v, mu_F.max() - v))
    print(f"{name:18s} p={np.round(p, 4)}  V(p)={v:.4f}  one-step regret={mu_F.max()-v:.4f}")


# ## F(e) Two-arm Gaussian diagnostic: allocation, error, and the two objectives
# 
# Let $Y\mid A=a\sim\mathcal N(\mu_a,1)$ with $\boldsymbol\mu=(0.6,0.4)$, $T=200$, and fixed allocations followed by the empirical-best recommendation $\hat a=\arg\max_a\bar Y_a$. Since $\bar Y_1-\bar Y_2\sim\mathcal N(0.2,\ 1/n_1+1/n_2)$, the exact error probability is $$\mathrm{Err}=\mathbb{P}(\bar Y_2\ge\bar Y_1)=\Phi\Big(-\frac{0.2}{\sqrt{1/n_1+1/n_2}}\Big),$$ and the expected cumulative pseudo-regret of a fixed allocation is $\sum_a\Delta_an_a=0.2\,n_2$ (arm 1 has zero gap), with expected simple regret $0.2\,\mathrm{Err}$ (A(b), two arms).
# 
# <div class="center">
# 
# | allocation $(n_1,n_2)$                     | $(100,100)$ | $(190,10)$ |
# |:-------------------------------------------|:-----------:|:----------:|
# | $1/n_1+1/n_2$                              | $0.020000$  | $0.105263$ |
# | $0.2/\sqrt{1/n_1+1/n_2}$                   | $1.414214$  | $0.616441$ |
# | $\mathrm{Err}=\Phi(-\cdot)$                | $0.078650$  | $0.268802$ |
# | expected cumulative regret $0.2\,n_2$      |   $20.0$    |   $2.0$    |
# | expected simple regret $0.2\,\mathrm{Err}$ | $0.015730$  | $0.053760$ |
# 
# </div>
# 
# **The trade-off.** The balanced allocation spends half of its budget on the inferior arm and therefore incurs ten times the cumulative regret of the skewed one ($20$ vs $2$), but it identifies the best arm far more reliably ($7.9\%$ vs $26.9\%$ error, and $3.4$ times lower expected simple regret). The skewed allocation enjoys low regret *because* it rarely samples arm 2, which is exactly why its estimate of $\mu_2$ is noisy and its recommendation unreliable. Cumulative regret rewards exploitation; simple regret and identification error reward information about *all* arms. The allocations are supplied for comparison; a learner does not know in advance which arm is best, so it cannot simply choose $(190,10)$ --- it must discover that arm 1 is best, which requires exploring arm 2.

# In[23]:


# F(e): two-arm Gaussian diagnostic, exact error probabilities with the standard normal CDF
Phi = stats.norm.cdf
for (n1, n2) in [(100, 100), (190, 10)]:
    var = 1 / n1 + 1 / n2
    z = 0.2 / math.sqrt(var)
    err = float(Phi(-z))
    print(f"(n1,n2)=({n1},{n2}): 1/n1+1/n2={var:.6f}  0.2/sqrt(.)={z:.6f}  Err=Phi(-.)={err:.6f}")
    print(f"{'':17s} E[C_T]=0.2*n2={0.2*n2:.1f}  E[SR]=0.2*Err={0.2*err:.6f}")


# # Part G. Simulation Experiments and Results Analysis

# ## G.1 Protocol, implementation and checks (G(a))
# 
# **Instances and horizon.** Two Bernoulli instances with $K=4$: separated means $\boldsymbol\mu=(0.80,0.65,0.45,0.20)$ (gaps $0.15,0.35,0.60$; $\Delta_{\min}=0.15$) and close means $\boldsymbol\mu=(0.55,0.52,0.50,0.45)$ (gaps $0.03,0.05,0.10$; $\Delta_{\min}=0.03$). Each of the five configurations is run for $M=200$ independent repetitions of $T=5000$ rounds ($10^7$ action rounds in total), with the shared forced initialization (arms $1,2,3,4$ in rounds $1$--$4$, counted in the horizon and the regret) and the smallest-index tie rule.
# 
# **Configurations.** (i) fixed $\varepsilon$-greedy, $\varepsilon=0.10$; (ii) decaying $\varepsilon$-greedy, $\varepsilon_t=\min\{1,K/t\}$; (iii) UCB1, $\hat\mu_{t-1}(a)+\sqrt{2\log t/N_{t-1}(a)}$; (iv) Thompson sampling with independent Beta$(1,1)$ priors; (v) gradient bandit with $\alpha=0.10$ (constant), the historical-mean baseline $b_{t+1}=b_t+(Y_t-b_t)/t$ updated *after* the preference update, stable softmax, $\boldsymbol\theta_{K+1}=\mathbf0$, $b_{K+1}=\frac1K\sum_{s\le K}Y_s$, and no gradient step during the forced pulls.
# 
# **Random streams and pairing.** For repetition $r$, arm $a$ and pull index $n$, the environment stream provides $U_{r,a,n}\sim\mathrm{Unif}[0,1]$ and the reward is $Y_{r,a,n}=\mathbf{1}\{U_{r,a,n}\le\mu_a\}$; every algorithm receives the *same* reward on its $n$-th pull of arm $a$ in repetition $r$, so that within-repetition differences are paired. Each configuration has its own reproducible stream for action randomization, independent of the reward stream. All streams are derived from the master seed $2522026$ through named `SeedSequence` spawn keys; repetitions are independent by construction (independent rows of the uniform array).
# 
# **Information isolation.** The learners are objects whose only inputs are the observed pair $(A_t,Y_t)$ through the method `observe`$(t,a,y)$; the action method `act`$(t)$ sees only the learner's own state (counts, sums, preferences, posterior parameters) and its own random generator. The true $\boldsymbol\mu$, $a^\star$ and the gaps live only inside the simulator `simulate()`, which uses $\boldsymbol\mu$ to turn uniforms into rewards (indexing the *pre-drawn* stream by the pull count, so no future reward is ever generated or visible before the action) and to score pseudo-regret $\Delta_{A_t}$ after the action. Part F's checkpoint is reproduced by the notebook with the same functions and agrees to $10^{-6}$.
# 
# **Checks (all passed on every run).** (1) *Positive counts after initialization:* $\min_{r,a}N_T(a)\ge1$; the minimum over all runs was $1$ (decaying $\varepsilon$-greedy on the close instance, arm 2) --- a legitimate outcome of $\varepsilon_t=K/t$, not a bug. (2) *Normalized probabilities:* $\max_{r,t}|\sum_a\pi_{\boldsymbol\theta_t}(a)-1|\le4.5\times10^{-16}$ for GB. (3) *Valid posteriors:* $\min u_{a,t},\min v_{a,t}\ge1$ for TS. (4) *Preference-sum invariant:* $\max_{r,t}|\sum_a\theta_t(a)|\le5.3\times10^{-14}$ (the sum starts at $0$ and is preserved to floating-point precision). (5) *Regret identity:* $|C_T-\sum_a\Delta_aN_T(a)|\le3.5\times10^{-13}$ on every run of every configuration (summation order only).
# 
# **Reporting conventions.** For a per-run statistic $Z_r$ we report $\bar Z=M^{-1}\sum_rZ_r$ with standard error $s_Z/\sqrt M$; intervals for means are normal ($\bar Z\pm1.96\,s_Z/\sqrt M$), justified because $M=200$ and the statistics are averages of bounded or approximately symmetric per-run quantities; intervals for error probabilities are Wilson score intervals. When no error is observed we report the Wilson upper limit ($1.9\%$ for $0/200$) instead of claiming a zero error probability. Independent repetitions, not rounds, are the replication units. The pointwise bands on the regret curves are not simultaneous.

# In[24]:


# G(a): implementation checks on a short run of every configuration (positive counts,
# normalised probabilities, valid posteriors, preference-sum invariant, regret identity)
K, T_chk, M_chk = 4, 2000, 50
mu_chk = np.array([0.55, 0.52, 0.50, 0.45])
U_chk = make_streams(2522026, M_chk, K, T_chk, mu_chk, key=("env", "close"))
makers = {"eps-fixed": lambda: EpsilonGreedy(M_chk, K, 0.10),
          "eps-decay": lambda: EpsilonGreedy(M_chk, K, lambda t: min(1.0, K / t)),
          "ucb1": lambda: UCB1(M_chk, K),
          "ts": lambda: ThompsonSampling(M_chk, K),
          "gb": lambda: GradientBandit(M_chk, K, 0.10, baseline="mean")}
for name, make in makers.items():
    out = simulate(make(), U_chk, mu_chk, T_chk, action_rng(2522026, ("act-chk", name)))
    c = out["checks"]
    extra = "  ".join(f"{k}={v:.1e}" for k, v in c.items() if isinstance(v, float) and k != "regret_identity_err")
    print(f"{name:10s} min_count={c['min_count']}  sum_ok={c['sum_counts_ok']}  |C_T-sum Delta N|={c['regret_identity_err']:.1e}")
    if extra: print(f"{'':10s} {extra}")
    assert c["min_count"] >= 1 and c["sum_counts_ok"] and c["regret_identity_err"] < 1e-9
    if name == "ts":
        L = out["learner"]; assert L.alpha.min() >= 1 and L.beta.min() >= 1
    if name == "gb":
        L = out["learner"]
        print(f"{'':10s} max |sum_a theta(a)| = {np.abs(L.theta.sum(axis=1)).max():.1e}, "
              f"max |sum_a pi(a) - 1| = {np.abs(L.policy().sum(axis=1) - 1).max():.1e}")

# independent scalar hand-loop cross-check of the GB update on one repetition
mu_h = np.array([0.7, 0.5, 0.4, 0.2]); U_h = make_streams(2522026, 1, K, 60, mu_h, key=("env", "hand"))
L = GradientBandit(1, K, 0.2); o2 = simulate(L, U_h, mu_h, 60, np.random.default_rng(11))
rng2 = np.random.default_rng(11); theta_h = np.zeros(K); b_h = 0.0; Ns = np.zeros(K, int); acts_h = []
U0 = U_h[0]
for t in range(1, 61):
    if t <= K:
        a = t - 1
    else:
        p = np.exp(theta_h - theta_h.max()); p /= p.sum()
        a = min(int(np.sum(rng2.random() > np.cumsum(p))), K - 1)
        y = float(U0[a, Ns[a]] <= mu_h[a]); g = (y - b_h) * (np.eye(K)[a] - p)
        theta_h = theta_h + 0.2 * g; b_h = b_h + (y - b_h) / t; acts_h.append(a)
    Ns[a] += 1
    if t == K: b_h = sum(float(U0[j, 0] <= mu_h[j]) for j in range(K)) / K
same_theta = np.allclose(theta_h, L.theta[0], atol=1e-12)
same_b = abs(b_h - L.b[0]) < 1e-12
same_acts = acts_h == [int(x) for x in o2["actions"][0, K:]]
print(f"hand-loop GB vs library: theta equal={same_theta}, baseline equal={same_b}, actions equal={same_acts}")
assert same_theta and same_b and same_acts


# ## G(b) Core figures and tables
# 
# **Common empirical-best rule with Wilson intervals.** Estimated $\mathrm{Err}(t)$ when *every* method recommends $\arg\max_a\hat\mu_t(a)$; brackets are Wilson 95% intervals (an upper limit of $0.019$ for $0/200$ is a bound, not a zero error probability).

# **Executed experiment.** The cells below run the full core study, then print every terminal / checkpoint / paired table and draw the four core figures. The numbers are produced here, from master seed 2522026, and are the ones quoted in the analysis of G(e).

# In[25]:


# G(b): core study - 2 instances x 5 configurations x M=200 repetitions x T=5000, paired reward streams
SEED, T_CORE, M_CORE = 2522026, 5000, 200
CHECKPOINTS = (100, 500, 1000, 5000)
INSTANCES = {"separated": [0.80, 0.65, 0.45, 0.20], "close": [0.55, 0.52, 0.50, 0.45]}
CONFIGS = {
    "eps-fixed": lambda M, K: EpsilonGreedy(M, K, 0.10),
    "eps-decay": lambda M, K: EpsilonGreedy(M, K, lambda t: min(1.0, K / t)),
    "ucb1": lambda M, K: UCB1(M, K),
    "ts": lambda M, K: ThompsonSampling(M, K),
    "gb": lambda M, K: GradientBandit(M, K, 0.10, baseline="mean")}
LABELS = {"eps-fixed": r"$\varepsilon$-greedy ($\varepsilon=0.10$)",
          "eps-decay": r"$\varepsilon$-greedy ($\varepsilon_t=\min\{1,K/t\}$)",
          "ucb1": "UCB1", "ts": "Thompson sampling", "gb": r"Gradient bandit ($\alpha=0.10$)"}
COLORS = {"eps-fixed": "#8c564b", "eps-decay": "#e6a23c", "ucb1": "#1f77b4", "ts": "#2ca02c", "gb": "#d62728"}


def counts_upto(actions, K, t):
    return np.stack([(actions[:, :t] == a).sum(axis=1) for a in range(K)], axis=1)


def curve_stats(x, window=None):
    if window:
        cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
        idx = np.arange(1, x.shape[1] + 1); lo = np.maximum(idx - window, 0)
        x = (cs[:, idx] - cs[:, lo]) / (idx - lo)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / math.sqrt(x.shape[0])


def err_record(e):
    k, n = int(e.sum()), len(e); _, lo, hi = wilson(k, n)
    return dict(mean=float(e.mean()), k=k, n=n, lo=lo, hi=hi)


core, curves, runs_T, wall = {}, {}, {}, {}
t0 = time.perf_counter()
for iname, mu in INSTANCES.items():
    mu = np.array(mu); K = len(mu); delta = mu.max() - mu; a_star = int(np.argmax(mu))
    for cname, make in CONFIGS.items():
        U = make_streams(SEED, M_CORE, K, T_CORE, mu, key=("env", iname))
        out = simulate(make(M_CORE, K), U, mu, T_CORE, action_rng(SEED, key=("act", iname, cname)),
                       checkpoints=CHECKPOINTS)
        A, R, G = out["actions"], out["rewards"], out["regret"]
        core[(iname, cname)] = {"checks": out["checks"], "cp": {}}
        for t in CHECKPOINTS:
            cp = out["checkpoints"][t]
            best = cp["emp_best"]
            if "theta_best" in cp:
                presc = cp["theta_best"]
            elif "post_mean_best" in cp:
                presc = cp["post_mean_best"]
            else:
                presc = best
            core[(iname, cname)]["cp"][t] = dict(
                C=ci_mean(G[:, :t].sum(axis=1)), avg=ci_mean(R[:, :t].mean(axis=1)),
                SR=ci_mean(delta[presc]), SR_emp=ci_mean(delta[best]),
                err=err_record((presc != a_star).astype(float)),
                err_emp=err_record((best != a_star).astype(float)),
                N=counts_upto(A, K, t).mean(axis=0),
                gap=ci_mean(cp["policy_gap"]) if "policy_gap" in cp else None,
                pi_star=ci_mean(cp["pi"][:, a_star]) if "pi" in cp else None)
        runs_T[(iname, cname)] = dict(C=G.sum(axis=1), err=(A[:, -1] != a_star).astype(float))
        cs = np.cumsum(G, axis=1)
        curves[(iname, cname)] = dict(
            cum=curve_stats(cs), frac=curve_stats((A == a_star).astype(float), window=101),
            N=counts_upto(A, K, T_CORE).mean(axis=0), N_se=counts_upto(A, K, T_CORE).std(axis=0, ddof=1) / math.sqrt(M_CORE))
        print(f"{iname:9s} {cname:10s} Reg(T)={G.sum(axis=1).mean():8.3f}+-{G.sum(axis=1).std(ddof=1)/math.sqrt(M_CORE):.3f}"
              f"  Err(T)={core[(iname, cname)]['cp'][T_CORE]['err']['mean']:.3f}"
              f"  |C_T-sum Delta N|={out['checks']['regret_identity_err']:.1e}", flush=True)
WALL_CORE = time.perf_counter() - t0
print(f"core study: {len(core) * M_CORE * T_CORE:.1e} action rounds in {WALL_CORE:.2f} s")


# In[26]:


# G(b): terminal tables (performance and allocation) for both instances
NAME = {"eps-fixed": "eps-fixed", "eps-decay": "eps-decay", "ucb1": "ucb1", "ts": "TS", "gb": "GB"}
def ci(c, nd=2):
    return f"{c[0]:.{nd}f} ({c[1]:.{nd}f})"

for iname in INSTANCES:
    print(f"=== {iname} means: terminal performance at T={T_CORE} (M={M_CORE}) ===")
    print(f"{'config':9s} {'C_T (SE)':>14s} {'reward (SE)':>14s} {'SR (SE)':>16s} {'errors':>15s} {'Wilson 95%':>16s}")
    for c in CONFIGS:
        x = core[(iname, c)]["cp"][T_CORE]; e = x["err"]
        print(f"{NAME[c]:9s} {ci(x['C'],1):>14s} {ci(x['avg'],4):>14s} {ci(x['SR'],4):>16s} "
              f"{e['k']:>3d}/{e['n']} [{e['lo']:.3f}, {e['hi']:.3f}]")
    print(f"--- allocation: mean N_T(a) per arm; GB policy gap and pi(a*) ---")
    for c in CONFIGS:
        x = core[(iname, c)]["cp"][T_CORE]
        extra = (f"  gap {x['gap'][0]:.4f} ({x['gap'][1]:.0e})  pi* {x['pi_star'][0]:.3f} ({x['pi_star'][1]:.3f})"
                 if x["gap"] is not None else "")
        print(f"{NAME[c]:10s} " + " ".join(f"{v:5.0f}" for v in x["N"]) + extra)
print("\n=== checkpoints: SR prescribed (empirical-best) ===")
for iname in INSTANCES:
    print(f"--- {iname} ---")
    for c in CONFIGS:
        x = core[(iname, c)]["cp"]
        print(f"{NAME[c]:10s} " + "  ".join(f"{x[t]['SR'][0]:.4f} ({x[t]['SR_emp'][0]:.4f})" for t in CHECKPOINTS))
print("=== checkpoints: Err prescribed (empirical-best) ===")
for iname in INSTANCES:
    print(f"--- {iname} ---")
    for c in CONFIGS:
        x = core[(iname, c)]["cp"]
        print(f"{NAME[c]:10s} " + "  ".join(f"{x[t]['err']['mean']:.3f} ({x[t]['err_emp']['mean']:.3f})" for t in CHECKPOINTS))
print("=== checkpoints: Err under the common empirical-best rule [Wilson 95%] ===")
for iname in INSTANCES:
    print(f"--- {iname} ---")
    for c in CONFIGS:
        x = core[(iname, c)]["cp"]
        for t_pair in (CHECKPOINTS[:2], CHECKPOINTS[2:]):
            print(f"{NAME[c]:9s} " + "  ".join(f"{x[t]['err_emp']['mean']:.3f} [{x[t]['err_emp']['lo']:.3f}, {x[t]['err_emp']['hi']:.3f}]" for t in t_pair))
print("\n=== paired within-repetition differences of C_T (normal 95% CI) ===")
for x, y in [("ts", "ucb1"), ("ts", "gb"), ("ucb1", "gb"), ("eps-decay", "ucb1"),
             ("eps-fixed", "eps-decay"), ("eps-fixed", "ts")]:
    for iname in INSTANCES:
        d = runs_T[(iname, x)]["C"] - runs_T[(iname, y)]["C"]
        m, se, lo, hi = ci_mean(d)
        print(f"{x:10s} - {y:10s} {iname:9s} {m:+8.2f} SE {se:5.2f} [{lo:+.2f}, {hi:+.2f}]  ({abs(m/se):4.1f} SE)")


# In[27]:


# G(b): core figures - regret, fraction of best arm, allocation, checkpoint diagnostics
def fig_regret():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, inst in zip(axes, INSTANCES):
        for c in CONFIGS:
            m, s = curves[(inst, c)]["cum"]; x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=COLORS[c], label=LABELS[c], lw=1.3)
            ax.fill_between(x, m - Z95 * s, m + Z95 * s, color=COLORS[c], alpha=0.15, lw=0)
        ax.set_xlabel("round $t$"); ax.set_ylabel("mean cumulative pseudo-regret $\\bar C_t$")
        ax.set_title(f"{inst} means " + ("$\\mu=(0.80,0.65,0.45,0.20)$" if inst == "separated" else "$\\mu=(0.55,0.52,0.50,0.45)$"))
        ax.set_xlim(0, T_CORE); ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    fig.suptitle("Mean cumulative pseudo-regret (M=200, T=5000); bands: pointwise normal 95% CI", y=1.02, fontsize=9)
    fig.tight_layout(); fig.savefig("fig/g_regret.png"); plt.close(fig); display(Image("fig/g_regret.png"))

def fig_frac():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, inst in zip(axes, INSTANCES):
        for c in CONFIGS:
            m, s = curves[(inst, c)]["frac"]; x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=COLORS[c], label=LABELS[c], lw=1.3)
            ax.fill_between(x, m - Z95 * s, m + Z95 * s, color=COLORS[c], alpha=0.15, lw=0)
        ax.set_xlabel("round $t$"); ax.set_ylabel("fraction of runs pulling the best arm")
        ax.set_title(f"{inst} means"); ax.set_xlim(0, T_CORE); ax.set_ylim(0, 1.02)
    axes[0].legend(loc="lower right")
    fig.suptitle("Fraction of runs selecting $a^\\star$ (M=200); causal 101-round moving average, pointwise 95% CI", y=1.02, fontsize=9)
    fig.tight_layout(); fig.savefig("fig/g_fracbest.png"); plt.close(fig); display(Image("fig/g_fracbest.png"))

def fig_alloc():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4)); w = 0.18
    for ax, inst in zip(axes, INSTANCES):
        for i, c in enumerate(CONFIGS):
            N, se = curves[(inst, c)]["N"], curves[(inst, c)]["N_se"]
            ax.bar(np.arange(4) + (i - 2) * w, N, w, yerr=Z95 * se, capsize=2, color=COLORS[c], label=LABELS[c], error_kw={"lw": 0.8})
        ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"arm {a+1}" for a in range(4)])
        ax.set_ylabel("mean pulls $\\overline{{N_T(a)}}$"); ax.set_title(f"{inst} means")
    axes[0].legend(loc="upper right")
    fig.suptitle("Mean allocation at $T=5000$ (M=200); error bars: normal 95% CI", y=1.02, fontsize=9)
    fig.tight_layout(); fig.savefig("fig/g_alloc.png"); plt.close(fig); display(Image("fig/g_alloc.png"))

def fig_checkpoints():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2)); ts = np.array(CHECKPOINTS)
    for col, inst in enumerate(INSTANCES):
        ax = axes[0, col]
        for c in CONFIGS:
            x = core[(inst, c)]["cp"]
            m = np.array([x[t]["SR"][0] for t in ts]); se = np.array([x[t]["SR"][1] for t in ts])
            me = np.array([x[t]["SR_emp"][0] for t in ts])
            ax.errorbar(ts, m, yerr=Z95 * se, color=COLORS[c], marker="o", ms=3, lw=1.2, label=LABELS[c], capsize=2)
            ax.plot(ts, me, color=COLORS[c], ls=":", lw=1.0)
            if c == "gb":
                gp = np.array([x[t]["gap"][0] for t in ts]); gs = np.array([x[t]["gap"][1] for t in ts])
                ax.errorbar(ts, gp, yerr=Z95 * gs, color=COLORS[c], marker="s", ms=3, lw=0.8, ls="--", capsize=2,
                            label="GB: stochastic-policy gap $\\mu^\\star-J(\\theta_{t+1})$")
        ax.set_xscale("log"); ax.set_xlabel("checkpoint $t$"); ax.set_ylabel("estimated SR($t$)")
        ax.set_title(f"{inst}: simple regret (solid prescribed, dotted empirical-best)"); ax.legend(fontsize=6.5, loc="upper right")
        ax = axes[1, col]
        for c in CONFIGS:
            x = core[(inst, c)]["cp"]
            lo = np.array([x[t]["err"]["lo"] for t in ts]); hi = np.array([x[t]["err"]["hi"] for t in ts])
            m = np.array([x[t]["err"]["mean"] for t in ts]); nz = m > 0
            ax.errorbar(ts[nz], m[nz], yerr=[(m - lo)[nz], (hi - m)[nz]], color=COLORS[c], marker="o", ms=3, lw=1.2, capsize=2, label=LABELS[c])
            if (~nz).any():
                ax.plot(ts[~nz], hi[~nz], marker="^", ls="none", color=COLORS[c], ms=6, mfc="none", mew=1.2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(5e-3, 1.5)
        ax.set_xlabel("checkpoint $t$"); ax.set_ylabel("estimated Err($t$)")
        ax.set_title(f"{inst}: identification error, Wilson 95% (triangle = 0/200, upper limit)")
    fig.suptitle("Checkpoint diagnostics (M=200)", y=1.0, fontsize=9)
    fig.tight_layout(); fig.savefig("fig/g_checkpoints.png"); plt.close(fig); display(Image("fig/g_checkpoints.png"))

fig_regret(); fig_frac(); fig_alloc(); fig_checkpoints()


# ## G(c) Gradient-bandit ablations (close means, $M=100$, $T=5000$)
# 
# **Variability.** The across-repetition standard deviation of $C_T$ grows with $\alpha$: SE $0.8$--$1.4$ at $\alpha=0.01$, $3.7$--$5.8$ at $\alpha=0.1$, $10.2$--$14.2$ at $\alpha=1.0$. The trajectories (the figure below) show why: with a large step the policy is driven by single rewards and the outcome depends on a few early observations. **Premature concentration.** At $\alpha=1.0$ the policy becomes essentially deterministic within a few hundred rounds (entropy $0.028$ with the baseline, $0.016$ without) and, once concentrated, the gradient $\pi_t(a)(\mu_a-J)$ is too small to escape: with the baseline $41\%$ of runs end on a wrong arm, without it $68\%$ do. At the other extreme $\alpha=0.01$ is too slow: the policy barely moves (entropy $1.29$, $\pi(a^\star)=0.41$) and the regret is $188$ for both baselines, indistinguishable (paired difference $-0.18\pm1.27$). **Effect of the baseline.** It is clearly beneficial at both $\alpha=0.10$ ($-19.1\pm5.1$, i.e. a 95% interval of $[-29.1,-9.2]$) and $\alpha=1.0$ ($-85.3\pm15.4$, interval $[-115.3,-55.2]$), and indistinguishable from zero at $\alpha=0.01$; the benefit grows with the step size because a large step amplifies the noise that an uncentred reward (advantage $Y_t\approx0.5$ on average instead of $Y_t-b_t\approx0$) injects into every update. **Sensitivity to the step size.** With the baseline the mean regret is non-monotone in $\alpha$ ($188\to75\to91$): too small never learns, too large locks in; the best configuration is $\alpha=0.10$ with the baseline ($75.2$, $7\%$ error). The terminal error, however, is monotone in $\alpha$ ($5\%\to7\%\to41\%$ with the baseline, $14\%\to24\%\to68\%$ without): the smallest step has the *lowest* error but the *highest* regret, because its near-uniform policy keeps exploring (so it identifies the best arm by its preferences) while paying for it throughout. Regret and identification therefore rank the step sizes differently, as F(e) predicts. No step size was tuned on these data; the three prescribed values are reported.

# In[28]:


# G(c): GB ablations on the close-means instance, M=100, T=5000, alpha in {0.01, 0.10, 1.00} x baseline in {mean, none}
T_ABL, M_ABL = 5000, 100
MU_ABL = np.array([0.55, 0.52, 0.50, 0.45]); A_STAR = 0
U_ABL = make_streams(SEED, M_ABL, 4, T_ABL, MU_ABL, key=("env", "close"))
def entropy_of(p):
    return -(p * np.log(np.clip(p, 1e-300, None))).sum(axis=-1)
abl, store = {}, {}
for alpha in (0.01, 0.10, 1.00):
    for base in ("mean", "none"):
        L = GradientBandit(M_ABL, 4, alpha, baseline=base)
        out = simulate(L, U_ABL, MU_ABL, T_ABL, action_rng(SEED, ("act-gb-abl", alpha, base)), checkpoints=(T_ABL,))
        pi = L.policy(); best = np.argmax(L.theta, axis=1)
        r = dict(C=out["regret"].sum(axis=1), err=err_record((best != A_STAR).astype(float)),
                 pi_star=ci_mean(pi[:, A_STAR]), H=ci_mean(entropy_of(pi)), N=out["N_T"].mean(axis=0), checks=out["checks"])
        abl[(alpha, base)] = r; store[(alpha, base)] = out
        print(f"alpha={alpha:4.2f} {base:4s}  C_T={r['C'].mean():7.2f} ({r['C'].std(ddof=1)/math.sqrt(M_ABL):.2f})  "
              f"Err={r['err']['k']}/{r['err']['n']} [{r['err']['lo']:.3f},{r['err']['hi']:.3f}]")
        print(f"{'':16s}  pi*={r['pi_star'][0]:.3f} ({r['pi_star'][1]:.3f})  H={r['H'][0]:.3f}  N_T={np.round(r['N']).astype(int)}")
print("\npaired effect of the baseline (mean - none), same reward streams:")
for alpha in (0.01, 0.10, 1.00):
    m, se, lo, hi = ci_mean(store[(alpha, "mean")]["regret"].sum(axis=1) - store[(alpha, "none")]["regret"].sum(axis=1))
    print(f"alpha={alpha:4.2f}  {m:+7.2f}  SE {se:5.2f}  [{lo:+.2f}, {hi:+.2f}]")


# In[29]:


# G(c): ablation figure and individual policy trajectories (six unselected runs)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4)); xp = np.arange(3)
for i, (base, col) in enumerate((("mean", "#1f77b4"), ("none", "#d62728"))):
    m = [abl[(a, base)]["C"].mean() for a in (0.01, 0.10, 1.00)]
    se = [abl[(a, base)]["C"].std(ddof=1) / math.sqrt(M_ABL) for a in (0.01, 0.10, 1.00)]
    axes[0].bar(xp + (i - 0.5) * 0.36, m, 0.36, yerr=Z95 * np.array(se), capsize=2, color=col,
                label={"mean": "historical-mean baseline", "none": "no baseline"}[base])
    e = [abl[(a, base)]["err"] for a in (0.01, 0.10, 1.00)]
    axes[1].bar(xp + (i - 0.5) * 0.36, [x["mean"] for x in e], 0.36,
                yerr=[np.clip([x["mean"] - x["lo"] for x in e], 0, None), np.clip([x["hi"] - x["mean"] for x in e], 0, None)],
                capsize=2, color=col, label={"mean": "historical-mean baseline", "none": "no baseline"}[base])
axes[0].set_xticks(xp); axes[0].set_xticklabels([f"$\\alpha$={a}" for a in (0.01, 0.10, 1.00)]); axes[0].set_ylabel("mean $C_T$"); axes[0].legend(); axes[0].set_title("mean regret (95% CI)")
axes[1].set_xticks(xp); axes[1].set_xticklabels([f"$\\alpha$={a}" for a in (0.01, 0.10, 1.00)]); axes[1].set_ylabel("terminal Err($T$)"); axes[1].set_ylim(0, 1); axes[1].set_title("terminal error (Wilson 95%)")
bp = axes[2].boxplot([store[(a, b)]["checkpoints"][T_ABL]["pi"][:, 0]
                      for a in (0.01, 0.10, 1.00) for b in ("mean", "none")],
                     positions=np.arange(6), widths=0.6, patch_artist=True, showfliers=False, medianprops={"color": "black"})
for j, patch in enumerate(bp["boxes"]):
    patch.set_facecolor("#1f77b4" if j % 2 == 0 else "#d62728"); patch.set_alpha(0.7)
axes[2].set_xticks(np.arange(6)); axes[2].set_xticklabels([f"$\\alpha$={a}\n{b}" for a in (0.01, 0.10, 1.00) for b in ("mean", "none")], fontsize=7)
axes[2].set_ylabel(r"$\pi_{\theta_{T+1}}(a^\star)$"); axes[2].set_title("terminal probability of the best arm")
fig.suptitle("GB ablations, close means (M=100, T=5000)", y=1.02, fontsize=9); fig.tight_layout()
fig.savefig("fig/g_gb_ablation.png"); plt.close(fig); display(Image("fig/g_gb_ablation.png"))
# trajectories: pi_{theta_{t+1}}(a*) (policy after the round-t update) every 10 rounds, first six repetitions
fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharey=True)
for i, a in enumerate((0.01, 0.10, 1.00)):
    for j, b in enumerate(("mean", "none")):
        L = GradientBandit(6, 4, a, baseline=b)
        o = simulate(L, U_ABL[:6], MU_ABL, T_ABL, action_rng(SEED, ("act-gb-abl", a, b)), checkpoints=tuple(range(5, T_ABL + 1, 10)))
        ts_ = sorted(o["checkpoints"]); tr = np.array([o["checkpoints"][t]["pi"][:, 0] for t in ts_])
        for r in range(tr.shape[1]):
            axes[j, i].plot(ts_, tr[:, r], lw=0.9)
        axes[j, i].set_title(f"$\\alpha$={a}, {'historical-mean baseline' if b == 'mean' else 'no baseline'}"); axes[j, i].set_ylim(0, 1); axes[j, i].set_xlabel("round $t$")
        if i == 0: axes[j, i].set_ylabel(r"$\pi_{\theta_{t+1}}(a^\star)$")
fig.suptitle("Individual GB trajectories of the policy after the round-$t$ update, $\\pi_{\\theta_{t+1}}(a^\\star)$, six runs (close means)", y=1.0, fontsize=9); fig.tight_layout()
fig.savefig("fig/g_gb_traj.png"); plt.close(fig); display(Image("fig/g_gb_traj.png"))


# ## G(d) Exact reward-shift check
# 
# For GB only, every potential reward is replaced by $Y'_{r,a,n}=Y_{r,a,n}+5$ and $b'_{K+1}=b_{K+1}+5$, with the same initial preferences and the same action uniforms. **Prediction.** With the historical-mean baseline, $Y'_t-b'_t=Y_t+5-(b_t+5)=Y_t-b_t$ for all $t$ (by induction: $b'_{t+1}=b'_t+(Y'_t-b'_t)/t=b_t+5+(Y_t-b_t)/t=b_{t+1}+5$), so every preference update is identical, $\boldsymbol\theta'_t=\boldsymbol\theta_t$, the policies agree, the actions coincide given the same uniforms, and the pseudo-regret (computed from actions and gaps, not from rewards) is unchanged. Without the baseline, $Y'_t=Y_t+5$ changes the advantage to $Y_t+5$, i.e. every step is scaled up and shifted by a constant times $(\mathbf e_{A_t}-\boldsymbol\pi_t)$; the actions should diverge.
# 
# **Result.** With the baseline the prediction holds exactly: $100/100$ runs have identical action sequences, $\|\boldsymbol\theta_{T+1}-\boldsymbol\theta'_{T+1}\|_\infty\le8.8\times10^{-14}$, $b'_T=b_T+5$ to $3.5\times10^{-14}$, identical regret. Without the baseline the actions diverge in $100/100$ runs, the first divergence occurring at round $6$--$21$ (median $9$), and the shifted run has more than double the regret ($201$ vs $92$). The mechanism is *not* a drift in the conditional mean: the extra term in the no-baseline update is $5\alpha(\mathbf e_{A_t}-\boldsymbol\pi_t)$, whose conditional mean given $\mathcal{F}_{t-1}$ is $5\alpha(\boldsymbol\pi_t-\boldsymbol\pi_t)=\mathbf0$. It is a zero-mean but large perturbation of every update: the advantage $Y_t+5$ has magnitude $\approx5$ instead of $\approx1$, so each step is roughly five times noisier in the direction $(\mathbf e_{A_t}-\boldsymbol\pi_t)$, the iterate jitter is amplified, the realised action sequence changes (the first divergence occurs within $6$--$21$ rounds), and from then on the two runs are different sample paths --- the regret difference is an outcome of that changed path, not of a shifted gradient. **What this is not.** The transformation shifts the *reward values*; it is not the same as assigning Bernoulli parameter $\mu_a+5$, which is invalid (a Bernoulli mean must lie in $[0,1]$). The check establishes the algebraic invariance of the baseline to a common reward shift --- a property of the estimator, not of its variance (E(f)): it leaves unproved whether the baseline is variance-optimal, whether it improves the regret, and anything about unbounded reward distributions.

# In[30]:


# G(d): exact reward-shift check for GB, alpha = 0.10, same initial preferences and action uniforms
print(f"{'baseline':10s} {'same':>6s} {'diverging':>10s} {'max|dtheta|':>11s} {'C_T':>8s} {'C_T shift':>10s} {'b_T':>8s} {'b_T shift':>10s}")
shift_rec = {}
for base in ("mean", "none"):
    r0 = simulate(GradientBandit(M_ABL, 4, 0.10, baseline=base), U_ABL, MU_ABL, T_ABL, action_rng(SEED, ("act-gb-shift", base)))
    r5 = simulate(GradientBandit(M_ABL, 4, 0.10, baseline=base), U_ABL, MU_ABL, T_ABL, action_rng(SEED, ("act-gb-shift", base)), shift=5.0)
    diff = r0["actions"] != r5["actions"]
    first = [int(np.argmax(row)) + 1 if row.any() else None for row in diff]
    fd = [x for x in first if x]
    rec = dict(same=bool(not diff.any()), ndiv=int(diff.any(axis=1).sum()),
               dtheta=float(np.abs(r0["learner"].theta - r5["learner"].theta).max()),
               db=float(np.abs(r0["learner"].b - (r5["learner"].b - 5.0)).max()),
               C0=float(r0["regret"].sum(axis=1).mean()), C5=float(r5["regret"].sum(axis=1).mean()),
               b0=float(r0["learner"].b.mean()), b5=float(r5["learner"].b.mean()),
               first_min=min(fd) if fd else None, first_med=float(np.median(fd)) if fd else None, first_max=max(fd) if fd else None)
    shift_rec[base] = rec
    print(f"{base:10s} {str(rec['same']):>6s} {rec['ndiv']:>7d}/100 {rec['dtheta']:11.1e} {rec['C0']:8.2f} {rec['C5']:10.2f} {rec['b0']:8.4f} {rec['b5']:10.4f}")
    print(f"{'':10s} max|b_T-(b'_T-5)|={rec['db']:.1e}; first divergent round min/med/max = "
          f"{rec['first_min']}/{rec['first_med']}/{rec['first_max']}")
assert shift_rec["mean"]["same"] and shift_rec["mean"]["dtheta"] < 1e-10 and not shift_rec["none"]["same"]


# ## G(e) Results analysis
# 
# **Allocation and performance across instances.** On the separated instance four of the five configurations identify arm 1 in every run by $T=5000$ ($0/200$ errors for TS, UCB1, GB and fixed $\varepsilon$) and $\varepsilon$-decaying in $179/200$ ($21$ errors), but they differ in how much they spend on the other arms: TS gives arms 2--4 only $75,17,8$ pulls, GB $150,72,48$, UCB1 $390,97,40$, $\varepsilon$-decaying $609,33,8$, and $\varepsilon$-fixed $224,131,127$. The regret ordering (TS $21.8$ $<$ GB $76.6$ $<$ $\varepsilon$-decaying $107.9$ $<$ UCB1 $116.3$ $<$ $\varepsilon$-fixed $155.4$) is the ordering of the gap-weighted suboptimal allocation $\sum_a\Delta_aN_T(a)$; e.g. UCB1's $390$ pulls of arm 2 cost $390\times0.15=59$ of its $116$. On the close instance the three suboptimal gaps shrink by factors of $5$, $7$ and $6$ ($0.15,0.35,0.60\to0.03,0.05,0.10$) and the Bernoulli variances $\mu_a(1-\mu_a)$ rise to $0.247$--$0.250$ (from $0.16$--$0.25$): the signal-to-noise ratio per pull drops, every method needs more samples to separate the arms, and the ranking changes --- TS ($67.0$), GB ($74.9$) and $\varepsilon$-fixed ($78.1$) are within a factor $1.2$ of each other while UCB1 ($134.1$) and $\varepsilon$-decaying ($116.0$) are now the *worst* two. The UCB1 upper bound $\sum_a8\log T/\Delta_a$ grows from $762$ to $4315$ between the instances (a factor $5.7$) while the observed UCB1 regret grows only from $116$ to $134$; a larger upper bound does not imply a larger realised regret, and here it merely signals that the close instance is the harder one for a gap-driven rule. Attribution to a single gap is not possible: the close instance changes *all* gaps and all variances simultaneously, the regret depends on $\sum_a\Delta_a\mathrm{E}[N_T(a)]$ with each $\mathrm{E}[N_T(a)]$ depending on *all* gaps through the exploration of the other arms, and the Monte Carlo SEs on the close instance ($1.1$--$8.6$) and on the separated one ($0.8$--$17.9$, the large value being $\varepsilon$-decaying) reflect how differently runs behave. **Distinguishable comparisons.** By the paired 95% intervals (values below are mean $\pm$ half-width $=\pm1.96$ SE; the SE column of the paired table gives the standard error itself), TS has significantly lower regret than UCB1 and GB on both instances ($-94.5\pm2.3$ and $-54.8\pm1.5$ separated, $82$ and $71$ standard errors; $-67.1\pm4.3$ and $-7.8\pm2.9$ close, $30$ and $5.3$ standard errors), and UCB1 vs. GB is significant on both ($+39.7\pm2.2$, $+59.2\pm4.8$; $36$ and $24$ standard errors). The $\varepsilon$-decaying vs. UCB1 comparison is *not* distinguishable on the separated instance ($-8.5\pm34.9$, $0.5$ standard errors) because the decaying variant's regret is dominated by rare runs that lock onto arm 2 early (SE $17.9$); on the close instance it is $-18.1\pm16.6$, only $2.1$ standard errors, so it is borderline. Fixed vs. decaying $\varepsilon$ is significant on both with opposite signs ($+47.6\pm31.6$ separated, $3.0$ standard errors; $-38.0\pm13.3$ close, $5.6$ standard errors), and fixed $\varepsilon$ vs. TS on the close instance is $+11.0\pm6.9$, $3.1$ standard errors.
# 
# **Cumulative regret versus simple regret / identification error.** At $T=5000$ on the separated instance four configurations have $0/200$ errors while their regrets differ by a factor of seven ($21.8$ for TS to $155.4$ for $\varepsilon$-fixed): once identification is solved, the ranking is decided by the cost of exploration, and the error rate cannot distinguish them. On the close instance the two rankings disagree more openly: UCB1 has the *lowest* error ($4.5\%$, Wilson $[2.4\%,8.3\%]$) but the *highest* regret ($134$); TS has $6.5\%$ error with half that regret; $\varepsilon$-fixed has $20.5\%$ error with the lowest regret among the $\varepsilon$ variants and $\varepsilon$-decaying has $52\%$ error with the second-highest regret. Low regret and low error are different objectives (F(e)): aggressive exploration (UCB1 on close means, $1290$ pulls of arm 2) pays in regret but identifies well, while decaying $\varepsilon$ stops exploring before the arms are separated. **Changing only the recommendation rule.** For $\varepsilon$-greedy and UCB1 the prescribed rule *is* empirical-best (identical numbers); for TS the two rules give *different* recommendations in at most $3/200$ runs at any checkpoint (separated, $t=100$; $1/200$ on the close instance at $t=100$; $0$ elsewhere), so their error rates differ by at most $0.5$ percentage points. For GB the rule matters: on the close instance the error under the prescribed largest-preference rule is $9.0\%$ at $T=5000$ versus $10.5\%$ under empirical-best, but at $t=500$ it is $45.5\%$ versus $42.5\%$ --- early on the empirical means are a less noisy summary than the preferences, later the preferences benefit from the baseline-centred dynamics. The stochastic-policy gap of GB ($0.0054$ close, $0.0017$ separated) is a third quantity: it exceeds the simple regret of GB's own recommendation ($0.0027$, $0.0000$) because the policy is still stochastic ($\pi(a^\star)=0.854$ on the close instance).
# 
# **Fixed $\varepsilon$-greedy: accurate recommendation, linear regret.** On the separated instance fixed $\varepsilon$ recommends the best arm in $200/200$ runs (Wilson upper limit $1.9\%$) while its regret is $155.4\pm2.8$ at $T=5000$, i.e. $\overline{C_T}/T=0.0311$. Part B(a) predicts $\mathrm{Reg}(T)/T\ge\frac{\varepsilon}{K}\sum_a\Delta_a=\frac{0.1}{4}\cdot1.1=0.0275$ and B(b) predicts equality in the limit. The data support the limit more directly through the *incremental* slope of $\bar C_t$, which removes the early-transient contribution: the slope is $0.053$ per round over rounds $1$--$500$, $0.030$ over $1001$--$2000$, and $0.0274$ over $4001$--$5000$ --- within $0.4\%$ of the predicted $0.0275$, which is the pure exploration cost $(\varepsilon/K)\sum_a\Delta_a$. The cumulative ratio $\bar C_t/t$ approaches the same limit from above ($0.087$ at $t=100$, $0.044$ at $t=1000$, $0.031$ at $t=5000$) because it still averages in the exploitation term $(1-\varepsilon)\mathrm{E}\Delta_{g_t}$, which decays to zero as the empirical maximiser settles on arm 1. The allocation confirms the mechanism: arms 2--4 receive $224,131,127$ pulls in total, i.e. $482$ of $5000$ rounds ($9.6\%$) go to suboptimal arms, close to the forced exploration share $\varepsilon(T-K)/K\approx125$ pulls per arm plus early exploitation of arm 2 ($224$). On the close instance the same algorithm has $41/200=20.5\%$ error: arms 1 and 2 differ by $0.03$, and with $\approx1186$ pulls of arm 2 the standard error of $\hat\mu(2)$ is $\sqrt{0.25/1186}=0.0145$, so a $2\sigma$ fluctuation inverts the ranking --- the recommendation is consistent (B(b)) but converges slowly when $\Delta_{\min}$ is small.
# 
# **GB baseline and the reward-shift check.** The ablation measures regret and terminal identification, not gradient variance: the running-mean baseline lowered the mean regret at $\alpha=0.1$ ($-19.1\pm5.1$) and $\alpha=1.0$ ($-85.3\pm15.4$) but not at $\alpha=0.01$ ($-0.2\pm1.3$). This does *not* establish that the running mean is variance-optimal: (i) the comparison is against $b=0$ only, not against the optimal baseline $b^\ast=\mathrm{E}[Y\|s\|^2]/\mathrm{E}\|s\|^2$ of E(f), which differs from $J(\boldsymbol\theta)$ --- and hence from the running mean --- whenever $\mathrm{Cov}(Y,\|\mathbf e_A-\mathbf p\|^2)\ne0$, i.e. for a generic non-uniform policy; (ii) a lower mean regret is the result of the whole trajectory (step size, concentration, gap), not a measurement of $\mathrm{tr}\mathrm{Cov}(\hat{\mathbf g}_t)$; (iii) the size of the effect depends on the reward scale: here $Y_t\in\{0,1\}$ with $\mu\approx0.5$, so the no-baseline advantage $Y_t$ has mean $\approx0.5$ and the baseline removes a large common drift. Even with $\mathrm{E}[Y]=0$ the weighted mean $\mathrm{E}[Y\|\mathbf e_A-\mathbf p\|^2]$ need not vanish, so the historical-mean baseline can still change individual updates. The reward-shift check establishes an *algebraic* fact: the historical-mean baseline makes the preference update invariant to adding a common constant to every reward (prediction and observation agree to $10^{-13}$), whereas the no-baseline variant is not invariant and its actions diverge immediately. It leaves unproved any statement about variance, regret, or convergence.
# 
# **What the UCB1 bound does and does not predict; short experiments and guarantees.** The bound $\mathrm{Reg}(T)\le\sum_a(8\log T/\Delta_a+(1+\pi^2/3)\Delta_a)$ is an upper bound on the expected regret that (a) holds for every $[0,1]$-valued reward distribution, (b) is logarithmic in $T$ and inversely proportional to the gaps, and (c) is proved by union bounds over sample sizes. The bound grows by a factor $5.7$ between the instances ($767$ vs $4315$) while the observed regret grows only from $116$ to $134$; it says nothing about the magnitude on either instance, about the ranking against TS or GB (both beat UCB1 on the separated instance although the bound concerns only UCB1), or about the shape of the curve (the figure below: UCB1's regret slope on the separated instance falls from $0.087$ per round in rounds $1$--$500$ to $0.008$ in rounds $4001$--$5000$). The exploration of arm 2 (gap $0.15$) is governed by the bonus $\sqrt{2\log t/n}$: it stays above the gap until $n\approx2\log t/0.15^2=757$ at $t=5000$, and the proof's sufficient condition $2c(t,n)\le\Delta_a$ needs $n\approx8\log t/0.15^2=3028$; the observed $390$ pulls lie below both thresholds, so the arm is still being explored at $T=5000$ --- consistent with UCB1's regret not having flattened. A finite experiment cannot certify an asymptotic rate: the observed $\overline{C_T}/\log T$ at $T=5000$ is $2.6$ for TS, $9.0$ for GB and $13.7$ for UCB1 (separated), but whether $\overline{C_T}\asymp\log T$ requires the limit $T\to\infty$, and a curve that looks sub-linear over $[10^2,5\times10^3]$ is equally consistent with $C_T\asymp T^{0.3}$. Nor can it certify a $\delta$-correct stopping guarantee: that is a uniform statement over instances for a stopping rule (Part H Option H2), and an empirical error of $0/200$ at a fixed $\boldsymbol\mu$ and fixed $T$ only gives the Wilson upper limit $1.9\%$ at *that* instance.
# 
# **Hardware and runtime.** One node with two AMD EPYC 9684X processors (192 physical cores, 384 hardware threads; 503 GB RAM), Linux 6.8; the code is single-threaded NumPy vectorised across repetitions, so one core is used per run. The core study ($10^7$ rounds) took $2.5$ s of wall time, the GB ablation ($3\times10^6$ rounds) $4.4$ s, Part H ($1.5\times10^6$ rounds) $2.3$ s. Software: Python 3.13, NumPy 2.5, SciPy 1.18 (versions recorded by the notebook).
# 
# **Summary table (required by the handout).** Action selection, exploration mechanism, statistical assumptions and the claims supported by this work, per algorithm family.
# 
# | family | action selection | exploration mechanism | statistical assumptions | claims supported by this work |
# |-------------:|:------------------|:--------------------|:--------------------|:--------------------------|
# | $\varepsilon$-greedy | empirical maximiser with prob. $1-\varepsilon_t$; uniform otherwise | forced: a fixed or decaying random fraction $\varepsilon_t/K$ per arm | i.i.d. rewards; strong law (B(b)) | **proved:** $\Reg(T)/T\to\varepsilon\sum_a\Delta_a/K$ (fixed $\varepsilon$), consistent recommendation; **observed:** linear regret, $20.5\%$ error on close means |
# | UCB1 | deterministic argmax of $\hat\mu+\sqrt{2\log t/N}$ | optimism: confidence bonus shrinks as $n^{-1/2}$ | rewards in $[0,1]$, i.i.d., independent streams; Hoeffding | **proved:** $\Reg(T)\le\sum_a(8\log T/\Delta_a+(1+\pi^2/3)\Delta_a)$; **observed:** $116$/$134$, worst on close means |
# | Thompson sampling | argmax of independent posterior draws | randomization: probability matching, $q_t(a)=\PP(a=\star\mid\F_{t-1})$ | Bayesian model (Beta priors, exact posterior for Bernoulli); evaluated here at fixed $\boldsymbol\mu$ | **proved:** posterior update, probability matching, recommendation rules; **observed:** lowest regret on both instances ($21.8$/$67.0$); *no* regret theorem or $\delta$-correct guarantee claimed |
# | Gradient bandit | sample from softmax $\pi_{\boldsymbol\theta_t}$ | the policy itself: $\pi_t(a)>0$ for all $a$, controlled by preference differences | i.i.d. rewards; predictable baseline | **proved:** $\E[\hat{\mathbf g}_t\mid\F_{t-1}]=\nabla J$, shift invariance, zero-sum invariant, optimal baseline formula; **observed:** regret $76.6$/$74.9$, premature concentration at $\alpha=1$, baseline benefit $-19$ at $\alpha=0.1$; *no* convergence or rate claimed |

# # Part H. Research Extension, Option H4: Entropy-Regularised Gradient Bandit

# ## H.1 Question and hypothesis
# 
# **Question.** Plain gradient bandit (GB) concentrates its softmax policy as the preferences separate, and Part G(c) showed that premature concentration (large $\alpha$) or insufficient exploration (small gaps) can leave the policy on a wrong arm. Does adding an entropy bonus $J_\lambda(\boldsymbol\theta)=J(\boldsymbol\theta)+\lambda H(\pi_{\boldsymbol\theta})$, $H(\mathbf p)=-\sum_ap(a)\log p(a)$, $\lambda>0$, improve the *unregularised* regret on the close-means instance by counteracting premature concentration --- or does the price of the bonus, a non-zero unregularised policy gap, dominate?
# 
# **Hypothesis (stated before running).** (H1) a small $\lambda\in(0,0.05]$ reduces cumulative regret relative to $\lambda=0$ because the extra exploration term keeps every arm's probability bounded away from zero for longer; (H2) alternatively, regret increases with $\lambda$ because the regularised objective has a fixed point with a strictly positive unregularised gap that grows with $\lambda$. The derivation below shows that the fixed point of H2 exists for every $\lambda>0$; the experiment decides which effect dominates at $T=5000$ with the prescribed step size $\alpha=0.10$.

# ## H.2 Derivation
# 
# **Unbiased stochastic gradient.** Differentiate $J_\lambda$ using the softmax Jacobian from E(a). For the entropy term, $$\frac{\partial H(\pi_{\boldsymbol\theta})}{\partial\theta(j)}
#     =-\sum_a\Big[\frac{\partial\pi(a)}{\partial\theta(j)}\log\pi(a)+\frac{\partial\pi(a)}{\partial\theta(j)}\Big]
#     =-\sum_a\pi(a)\big(\mathbf{1}\{a=j\}-\pi(j)\big)\big(\log\pi(a)+1\big),$$ and since $\sum_a\pi(a)(\mathbf{1}\{a=j\}-\pi(j))=0$ the "$+1$" vanishes, leaving $$\nabla_{\boldsymbol\theta}H=-\pi(j)\big(\log\pi(j)+H\big)\ \text{coordinate-wise},\qquad
#     \nabla_{\boldsymbol\theta}J_\lambda(\boldsymbol\theta)=\boldsymbol\pi\odot\big(\boldsymbol\mu-J(\boldsymbol\theta)\mathbf 1-\lambda(\log\boldsymbol\pi+H\mathbf 1)\big).$$ Equivalently, by the score representation, $\nabla J_\lambda=\mathrm{E}_{A\sim\pi}\big[(\mu_A-\lambda\log\pi(A)-\lambda H)(\mathbf e_A-\boldsymbol\pi)\big]$ because $\mathrm{E}_{A\sim\pi}[\mathbf e_A-\boldsymbol\pi]=\mathbf0$ allows subtracting any constant. The observable single-sample estimator with a predictable baseline $b_t$ is therefore $$\hat{\mathbf g}^{\lambda}_t=\big(Y_t-b_t-\lambda\log\pi_{\boldsymbol\theta_t}(A_t)-\lambda H(\pi_{\boldsymbol\theta_t})\big)\big(\mathbf e_{A_t}-\boldsymbol\pi_t\big),$$ whose conditional mean given $\mathcal{F}_{t-1}$ is $\nabla J_\lambda(\boldsymbol\theta_t)$ by the same computation as E(b): the reward part is unbiased for $\nabla J$, the entropy part has mean $\lambda\nabla H$ by construction, and $b_t$ drops out because the score has zero mean. (The notebook verifies this against finite differences of $J_\lambda$: $\max|\mathrm{E}[\hat{\mathbf g}^{\lambda}_t\mid\mathcal{F}_{t-1}]-\nabla J_\lambda|<10^{-10}$.) The implementation uses exactly the GB update with the additional term $-\lambda(\log\pi(A_t)+H)\cdot(\mathbf e_{A_t}-\boldsymbol\pi_t)$; the preference sum remains invariant because the new term is also proportional to $(\mathbf e_{A_t}-\boldsymbol\pi_t)$.
# 
# **Optimiser over the simplex.** Maximise $\mathcal L(\mathbf p)=\sum_ap(a)\mu_a-\lambda\sum_ap(a)\log p(a)$ subject to $p(a)\ge0$, $\sum_ap(a)=1$. The Lagrangian $\mathcal L(\mathbf p)+\nu(1-\sum_ap(a))$ has stationarity $\mu_a-\lambda(\log p_a+1)-\nu=0$, i.e. $\log p_a=(\mu_a-\nu)/\lambda-1$, so $$\boxed{\ \pi^\ast_\lambda(a)=\frac{\exp(\mu_a/\lambda)}{\sum_j\exp(\mu_j/\lambda)}\ },$$ which is interior and unique because $\mathcal L$ is strictly concave on the simplex ($-\lambda\sum p\log p$ is strictly concave). It is the Boltzmann distribution of the means at temperature $\lambda$; as $\lambda\to0$ it converges to the deterministic best-arm policy, as $\lambda\to\infty$ to the uniform policy. **How it differs from the best-arm policy.** For every $\lambda>0$ the optimiser puts positive mass on every arm, so it is stochastic, has entropy $H(\pi^\ast_\lambda)>0$, and its unregularised value is below $\mu^\star$. In the parameterisation $\boldsymbol\theta=\boldsymbol\mu/\lambda+c\mathbf1$, $\pi_{\boldsymbol\theta}=\pi^\ast_\lambda$, and this is a fixed point of the expected update: there $\lambda\log\pi_a=\mu_a+\lambda c-\lambda\log Z$ and $\lambda H=-J+\lambda\log Z-\lambda c$, so the coordinate bracket of $\nabla J_\lambda$ is $\mu_a-J-\lambda(\log\pi_a+H)=\mu_a-J-(\mu_a+\lambda c-\lambda\log Z)-(-J+\lambda\log Z-\lambda c)=0$ for every $a$, hence $\nabla J_\lambda(\boldsymbol\mu/\lambda+c\mathbf1)=\mathbf0$. The preference differences *at this fixed point* are $(\mu_a-\mu_b)/\lambda$; along the stochastic iterates the preferences fluctuate around it and are not pathwise bounded by that quantity.
# 
# **Non-zero unregularised gap at the optimiser.** For a unique best arm and every $\lambda>0$, $$\mu^\star-J(\pi^\ast_\lambda)=\sum_a\pi^\ast_\lambda(a)\,\Delta_a\ \ge\ \pi^\ast_\lambda(a)\,\Delta_a>0\quad\text{for any suboptimal }a,$$ because $\pi^\ast_\lambda(a)>0$. The gap is strictly positive whenever the means differ and it decreases to $0$ as $\lambda\downarrow0$: for small $\lambda$, $\pi^\ast_\lambda(a^\star)\approx1-\sum_{a\ne a^\star}e^{-\Delta_a/\lambda}$, so the gap is $\approx\sum_{a\ne a^\star}\Delta_a e^{-\Delta_a/\lambda}$ --- exponentially small but non-zero. On the close instance the exact values are:
# 
# So a fixed $\lambda>0$ always leaves a non-zero unregularised gap; the question is whether, at the finite horizon, the better exploration it induces outweighs this floor.

# ## H.3 Experiment
# 
# **Design.** Close-means instance, $\alpha=0.10$, $M=100$, $T=5000$, $\lambda\in\{0,0.01,0.05\}$, historical-mean baseline, same reward stream for all three values (paired), separate action streams per $\lambda$, master seed $2522026$. Metrics: unregularised cumulative regret $C_T$ (normal 95% intervals, paired differences vs. $\lambda=0$), policy entropy $H(\pi_{\boldsymbol\theta_{t+1}})$, terminal recommendation error under the prescribed rule (Wilson intervals), $\pi_{\boldsymbol\theta_{T+1}}(a^\star)$, and the stochastic-policy gap $\mu^\star-J(\boldsymbol\theta_{T+1})$.
# 
# **Paired differences against $\lambda=0$** (same streams):

# In[31]:


# H.3: entropy-regularised GB, close means, alpha=0.10, M=100, T=5000, lambda in {0, 0.01, 0.05}
LAMS = (0.0, 0.01, 0.05)
# the entropy term is implemented inside GradientBandit (lam argument); verify its unbiasedness against
# finite differences of J_lambda on a fixed policy before running the experiment
theta_c = np.random.default_rng(0).normal(size=4); lam_c, b_c = 0.05, 0.4; mu_c = MU_ABL
def J_lam(th):
    p = softmax_policy(th); lp = np.log(p); return p @ mu_c + lam_c * (-(p * lp).sum())
eps_ = 1e-6; fd = np.zeros(4)
for j in range(4):
    e = np.zeros(4); e[j] = eps_; fd[j] = (J_lam(theta_c + e) - J_lam(theta_c - e)) / (2 * eps_)
p = softmax_policy(theta_c); lp = np.log(p); H = -(p * lp).sum()
Exp = sum(p[a] * ((mu_c[a] - b_c) + lam_c * (-lp[a] - H)) * (np.eye(4)[a] - p) for a in range(4))
print("max |E[g_hat^lambda] - grad J_lambda| =", f"{np.abs(Exp - fd).max():.1e}")
assert np.abs(Exp - fd).max() < 1e-8
h4, h4_store = {}, {}
for lam in LAMS:
    L = GradientBandit(M_ABL, 4, 0.10, baseline="mean", lam=lam)
    out = simulate(L, U_ABL, MU_ABL, T_ABL, action_rng(SEED, ("act-h4", lam)), checkpoints=CHECKPOINTS)
    pi = L.policy(); best = np.argmax(L.theta, axis=1); delta = MU_ABL.max() - MU_ABL
    rec = dict(C=ci_mean(out["regret"].sum(axis=1)), err=err_record((best != A_STAR).astype(float)),
               H=ci_mean(entropy_of(pi)), pi_star=ci_mean(pi[:, 0]), gap=ci_mean(pi @ delta), pi_mean=pi.mean(axis=0), cp={})
    for t in CHECKPOINTS:
        c = out["checkpoints"][t]
        rec["cp"][t] = dict(C=ci_mean(out["regret"][:, :t].sum(axis=1)), H=ci_mean(entropy_of(c["pi"])),
                            gap=ci_mean(c["policy_gap"]), err=err_record((c["theta_best"] != A_STAR).astype(float)))
    h4[lam] = rec; h4_store[lam] = out
    print(f"lambda={lam:4.2f}  C_T={rec['C'][0]:7.2f} ({rec['C'][1]:.2f})  Err={rec['err']['k']}/100 [{rec['err']['lo']:.3f},{rec['err']['hi']:.3f}]")
    print(f"{'':12s} H={rec['H'][0]:.3f}  pi*={rec['pi_star'][0]:.3f}  gap={rec['gap'][0]:.4f} ({rec['gap'][1]:.4f})")
    print(f"{'':12s} mean terminal policy = {np.round(rec['pi_mean'], 3).tolist()}")
print("\npaired differences vs lambda = 0:")
for lam in LAMS[1:]:
    m, se, lo, hi = ci_mean(h4_store[lam]["regret"].sum(axis=1) - h4_store[0.0]["regret"].sum(axis=1))
    g = ci_mean(h4_store[lam]["checkpoints"][T_ABL]["policy_gap"] - h4_store[0.0]["checkpoints"][T_ABL]["policy_gap"])
    print(f"lambda={lam:4.2f}  dC_T={m:+7.2f} (SE {se:.2f}) [{lo:+.2f}, {hi:+.2f}]   d gap={g[0]:+.4f} (SE {g[1]:.4f})")
print("\ntheoretical optimiser pi*_lambda ∝ exp(mu/lambda) on the close instance:")
for lam in (0.01, 0.02, 0.05, 0.1, 0.5):
    pz = softmax_policy(MU_ABL / lam); print(f"  lambda={lam:4.2f}  pi*={np.round(pz, 3)}  H={-(pz*np.log(pz)).sum():.3f}  gap={pz @ (MU_ABL.max()-MU_ABL):.4f}")


# In[32]:


# H.3: figure - regret, entropy, terminal error; and individual trajectories
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3)); cols = ["#444444", "#1f77b4", "#d62728"]; ts = np.array(CHECKPOINTS)
for lam, col in zip(LAMS, cols):
    r = h4[lam]
    axes[0].errorbar(ts, [r["cp"][t]["C"][0] for t in ts], yerr=Z95 * np.array([r["cp"][t]["C"][1] for t in ts]), marker="o", color=col, capsize=2, label=f"$\\lambda$={lam}")
    axes[1].errorbar(ts, [r["cp"][t]["H"][0] for t in ts], yerr=Z95 * np.array([r["cp"][t]["H"][1] for t in ts]), marker="o", color=col, capsize=2, label=f"$\\lambda$={lam}")
    e = r["err"]
    axes[2].bar(str(lam), e["mean"], yerr=[[max(e["mean"] - e["lo"], 0)], [max(e["hi"] - e["mean"], 0)]], color=col, capsize=3, label=f"$\\lambda$={lam}")
axes[0].set_xscale("log"); axes[0].set_xlabel("checkpoint $t$"); axes[0].set_ylabel("mean $C_t$"); axes[0].set_title("unregularised cumulative regret"); axes[0].legend()
axes[1].set_xscale("log"); axes[1].set_xlabel("checkpoint $t$"); axes[1].set_ylabel("mean entropy"); axes[1].set_title("policy entropy"); axes[1].legend()
axes[2].set_xlabel("$\\lambda$"); axes[2].set_ylabel("terminal Err($T$)"); axes[2].set_ylim(0, 0.5); axes[2].set_title("terminal error (Wilson 95%)")
fig.suptitle("H4: entropy-regularised GB, close means, alpha=0.10, M=100, T=5000", y=1.03, fontsize=9); fig.tight_layout()
fig.savefig("fig/h4_main.png"); plt.close(fig); display(Image("fig/h4_main.png"))
fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for ax, lam, col in zip(axes, LAMS, cols):
    L = GradientBandit(6, 4, 0.10, baseline="mean", lam=lam)
    o = simulate(L, U_ABL[:6], MU_ABL, T_ABL, action_rng(SEED, ("act-h4", lam)), checkpoints=tuple(range(5, T_ABL + 1, 10)))
    ts_ = sorted(o["checkpoints"]); tr = np.array([o["checkpoints"][t]["pi"][:, 0] for t in ts_])
    for r in range(tr.shape[1]): ax.plot(ts_, tr[:, r], lw=0.9)
    ax.set_title(f"$\\lambda$={lam}"); ax.set_xlabel("round $t$"); ax.set_ylim(0, 1)
axes[0].set_ylabel(r"$\pi_{\theta_{t+1}}(a^\star)$")
fig.suptitle("H4: six individual trajectories of the policy after the round-$t$ update", y=1.03, fontsize=9); fig.tight_layout(); fig.savefig("fig/h4_traj.png"); plt.close(fig); display(Image("fig/h4_traj.png"))


# ## H.4 Interpretation and limitations
# 
# **Result: H2 holds, H1 is rejected.** Regret increases monotonically with $\lambda$: $77.0\pm3.7$ ($\lambda=0$), $85.1\pm3.2$ ($0.01$), $135.6\pm1.6$ ($0.05$); the paired increases are $+8.1\pm1.5$ and $+58.6\pm3.1$, both significant. The entropy bonus does not help at this horizon and step size. The mechanism is visible in the trajectories and the entropy panel: with $\lambda=0.05$ the policy stays random ($H=1.10$ at $T=5000$, vs $0.31$ for $\lambda=0$) and never concentrates on arm 1 ($\pi(a^\star)=0.48$), so the learner keeps paying the suboptimal arms' gaps; with $\lambda=0.01$ the extra entropy ($H=0.47$) is not enough to rescue the runs that lock onto a wrong arm, and it slows the concentration of the successful ones.
# 
# **The regularised objective is being optimised.** The mean terminal policy for $\lambda=0.05$, $(0.484,0.261,0.187,0.068)$, matches the theoretical optimiser $\pi^\ast_{0.05}=(0.487,0.267,0.179,0.066)$ to within $0.008$ per arm, and the measured terminal gap $0.0240\pm0.0008$ matches the theoretical gap $\mu^\star-J(\pi^\ast_{0.05})=0.0236$. For $\lambda=0.01$ the measured gap $0.0070\pm0.0007$ is above the theoretical $0.0017$ because with such a small $\lambda$ the preference differences $\mu_a/\lambda$ are large and the fixed $\alpha=0.10$ has not converged in $5000$ rounds (the entropy $0.47$ is still well above the theoretical $0.23$). The data therefore support the statement that for $\lambda=0.05$ the *mean* terminal policy is close to the theoretical optimiser of $J_\lambda$ (they do not show pathwise convergence: the individual trajectories in the figure below still fluctuate through round $5000$). This is the central distinction: optimising the regularised objective $J_\lambda$ drives the policy towards $\pi^\ast_\lambda$, but the quantity the bandit cares about is the *unregularised* $J$, whose gap at that point is $\sum_a\pi^\ast_\lambda(a)\Delta_a>0$. The best $\lambda$ for the regularised objective is not the best $\lambda$ for the reward.
# 
# **What would falsify the conclusion.** The claim is specific: on this instance, with $\alpha=0.10$, $T=5000$ and $M=100$, both tested $\lambda>0$ increase unregularised regret relative to $\lambda=0$. A direct falsification keeps instance, $\alpha$, $T$ and $\lambda$ fixed and repeats the experiment with fresh seeds: if the paired difference $\overline{C_T}(\lambda)-\overline{C_T}(0)$ had a 95% interval entirely below zero for either $\lambda\in\{0.01,0.05\}$, the corresponding claim would be refuted. Weaker, regime-changing evidence (not falsifications of the stated claim) would be: (i) a decaying schedule $\lambda_t=\lambda_0/\sqrt t$, or a horizon of $5\times10^4$, under which a positive $\lambda$ lowers regret --- H1 in that regime; (ii) a larger $\alpha$, where premature concentration dominates (Part G(c)), reversing the ordering; (iii) an instance with more arms or a much smaller $\Delta_{\min}$ in which the unregularised GB locks onto wrong arms more often and the extra exploration pays for itself.
# 
# **Limitations.** The result is for one instance, one step size, one horizon and $M=100$; the paired differences are precise (SE $1.5$--$3.1$) but the conclusion "H2" is a statement about this configuration, not a theorem. No convergence claim is made for the entropy-regularised stochastic ascent: the fixed point $\boldsymbol\theta=\boldsymbol\mu/\lambda+c\mathbf1$ of the *expected* update is a deterministic-approximation statement, and with a constant step the iterate fluctuates around it (the trajectories in the figure below show persistent noise for $\lambda=0.05$). The derivation of the estimator's unbiasedness and of the simplex optimiser is exact; the regret comparison is numerical evidence.
# 
# **Contribution and sources.** Entropy-regularised policy optimisation and its Boltzmann-type optimiser are standard: the regularised objective, the soft-max form of the optimiser and the corresponding consistent action-value transforms for MDPs are developed by Geist, Scherrer and Pietquin \[GSP19\]; the bandit special case and the softmax fixed point are derived from scratch in H.2 above. The contribution of this section is the controlled paired comparison on the prescribed instance, the quantitative match between the measured terminal policy and the theoretical optimiser, and the negative result that the bonus does not improve unregularised regret at this horizon.

# ## Raw summary tables (CSV and JSON)
# 
# The handout asks for the raw summary tables to be included. The cell below writes every table printed
# above to `HW7_notebook_output/results/` in both CSV (one file per table) and a single JSON file, so
# that the numbers quoted in the text can be checked without re-reading the printed output.

# In[33]:


# Export every summary table to CSV and JSON (written to HW7_notebook_output/results/).
import csv
RES = Path("results"); RES.mkdir(exist_ok=True)
summary = {"seed": SEED, "T": T_CORE, "M": M_CORE, "instances": INSTANCES, "core": {}, "paired": [],
           "gb_ablation": {}, "gb_shift": shift_rec, "h4": {}, "h4_paired": [], "h4_theory": {}}
# --- core: one CSV row per (instance, configuration, checkpoint)
with (RES / "core_checkpoints.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "config", "t", "C_t_mean", "C_t_se", "avg_reward_mean", "avg_reward_se",
                "SR_presc_mean", "SR_presc_se", "SR_emp_mean", "SR_emp_se",
                "err_presc_mean", "err_presc_k", "err_presc_wilson_lo", "err_presc_wilson_hi",
                "err_emp_mean", "err_emp_k", "err_emp_wilson_lo", "err_emp_wilson_hi",
                "N1", "N2", "N3", "N4", "gb_policy_gap_mean", "gb_policy_gap_se", "gb_pi_star_mean", "gb_pi_star_se"])
    for (inst, c), d in core.items():
        for t, x in d["cp"].items():
            gap = x["gap"] or (float("nan"),) * 4; pis = x["pi_star"] or (float("nan"),) * 4
            w.writerow([inst, c, t, x["C"][0], x["C"][1], x["avg"][0], x["avg"][1],
                        x["SR"][0], x["SR"][1], x["SR_emp"][0], x["SR_emp"][1],
                        x["err"]["mean"], x["err"]["k"], x["err"]["lo"], x["err"]["hi"],
                        x["err_emp"]["mean"], x["err_emp"]["k"], x["err_emp"]["lo"], x["err_emp"]["hi"],
                        *x["N"], gap[0], gap[1], pis[0], pis[1]])
            summary["core"][f"{inst}/{c}/{t}"] = {k: v for k, v in x.items() if k != "N"} | {"N": list(map(float, x["N"]))}
# --- paired comparisons
with (RES / "paired_comparisons.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["config_a", "config_b", "instance", "diff_mean", "diff_se", "ci_lo", "ci_hi"])
    for x, y in [("ts", "ucb1"), ("ts", "gb"), ("ucb1", "gb"), ("eps-decay", "ucb1"), ("eps-fixed", "eps-decay"), ("eps-fixed", "ts")]:
        for inst in INSTANCES:
            m, se, lo, hi = ci_mean(runs_T[(inst, x)]["C"] - runs_T[(inst, y)]["C"])
            w.writerow([x, y, inst, m, se, lo, hi]); summary["paired"].append(dict(a=x, b=y, instance=inst, mean=m, se=se, lo=lo, hi=hi))
# --- GB ablation and paired baseline effect
with (RES / "gb_ablation.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["alpha", "baseline", "C_T_mean", "C_T_se", "err_k", "err_n", "err_wilson_lo", "err_wilson_hi",
                                    "pi_star_mean", "pi_star_se", "entropy_mean", "entropy_se", "N1", "N2", "N3", "N4"])
    for (a, b), r in abl.items():
        w.writerow([a, b, r["C"].mean(), r["C"].std(ddof=1) / math.sqrt(M_ABL), r["err"]["k"], r["err"]["n"], r["err"]["lo"], r["err"]["hi"],
                    r["pi_star"][0], r["pi_star"][1], r["H"][0], r["H"][1], *r["N"]])
        summary["gb_ablation"][f"alpha={a}/{b}"] = dict(C_T_mean=float(r["C"].mean()), err=r["err"], pi_star=r["pi_star"][0], entropy=r["H"][0])
with (RES / "gb_baseline_paired.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["alpha", "diff_mean", "diff_se", "ci_lo", "ci_hi"])
    for a in (0.01, 0.10, 1.00):
        m, se, lo, hi = ci_mean(store[(a, "mean")]["regret"].sum(axis=1) - store[(a, "none")]["regret"].sum(axis=1))
        w.writerow([a, m, se, lo, hi])
# --- H4
with (RES / "h4_entropy.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["lambda", "C_T_mean", "C_T_se", "err_k", "err_n", "err_wilson_lo", "err_wilson_hi",
                                    "entropy_mean", "entropy_se", "pi_star_mean", "pi_star_se", "policy_gap_mean", "policy_gap_se",
                                    "pi1", "pi2", "pi3", "pi4"])
    for lam, r in h4.items():
        w.writerow([lam, r["C"][0], r["C"][1], r["err"]["k"], r["err"]["n"], r["err"]["lo"], r["err"]["hi"],
                    r["H"][0], r["H"][1], r["pi_star"][0], r["pi_star"][1], r["gap"][0], r["gap"][1], *r["pi_mean"]])
        summary["h4"][str(lam)] = dict(C_T=r["C"][:2], err=r["err"], entropy=r["H"][0], policy_gap=r["gap"][0])
with (RES / "h4_checkpoints.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["lambda", "t", "C_t_mean", "C_t_se", "entropy_mean", "entropy_se", "gap_mean", "gap_se", "err_mean", "err_k"])
    for lam, r in h4.items():
        for t, c in r["cp"].items():
            w.writerow([lam, t, c["C"][0], c["C"][1], c["H"][0], c["H"][1], c["gap"][0], c["gap"][1], c["err"]["mean"], c["err"]["k"]])
with (RES / "h4_paired_vs_lambda0.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["lambda", "dC_T_mean", "dC_T_se", "dC_T_lo", "dC_T_hi", "dgap_mean", "dgap_se"])
    for lam in LAMS[1:]:
        m, se, lo, hi = ci_mean(h4_store[lam]["regret"].sum(axis=1) - h4_store[0.0]["regret"].sum(axis=1))
        g = ci_mean(h4_store[lam]["checkpoints"][T_ABL]["policy_gap"] - h4_store[0.0]["checkpoints"][T_ABL]["policy_gap"])
        w.writerow([lam, m, se, lo, hi, g[0], g[1]]); summary["h4_paired"].append(dict(lam=lam, dC_T=[m, se, lo, hi], dgap=g[:2]))
for lam in (0.01, 0.02, 0.05, 0.1, 0.5):
    pz = softmax_policy(MU_ABL / lam); summary["h4_theory"][str(lam)] = dict(pi=pz.tolist(), gap=float(pz @ (MU_ABL.max() - MU_ABL)))
(RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print("CSV/JSON written to results/:"); [print("  ", p.name) for p in sorted(RES.iterdir())]


# ## Final checks and reproduction notes
# 
# * Every number printed above is produced by the cells in this notebook from master seed `2522026`;
#   the raw tables are in `HW7_notebook_output/results/` (CSV and JSON).
# * The LaTeX report (`HW-Template.pdf`) quotes the same numbers; its tables were generated from the same
#   results by `code/make_tables.py`, which is bundled with the source directory but not needed to run this notebook.
# * **To reproduce from the PDF alone:** extract the attachment `HW7_Submission.ipynb` from the PDF, open it in
#   Jupyter, and use *Restart Kernel and Run All*. No other files are required; the notebook is self-contained.
# * Dependencies: `numpy`, `scipy`, `matplotlib`, `jupyter` (versions printed by the first cell).
# 
# ## References
# 
# - **[ACF02]** P. Auer, N. Cesa-Bianchi, P. Fischer. Finite-time analysis of the multiarmed bandit problem. *Machine Learning* 47:235–256, 2002.
# - **[SB18]** R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018. Ch. 2.
# - **[RVKOW18]** D. J. Russo, B. Van Roy, A. Kazerouni, I. Osband, Z. Wen. A tutorial on Thompson sampling. *Foundations and Trends in ML* 11(1):1–96, 2018.
# - **[LS20]** T. Lattimore, C. Szepesvári. *Bandit Algorithms*. Cambridge University Press, 2020.
# - **[BMS09]** S. Bubeck, R. Munos, G. Stoltz. Pure exploration in multi-armed bandits problems. *ALT*, LNCS 5809:23–37, 2009.
# - **[GK16]** A. Garivier, E. Kaufmann. Optimal best arm identification with fixed confidence. *COLT*, PMLR 49:998–1027, 2016.
# - **[GSP19]** M. Geist, B. Scherrer, O. Pietquin. A theory of regularized Markov decision processes. *ICML*, PMLR 97:2160–2169, 2019.

# In[34]:


print(f"Total notebook runtime: {time.perf_counter() - T_START:.1f} s")
for label, folder in (("Figures", "fig"), ("Tables ", "results")):
    names = sorted(p.name for p in Path(folder).iterdir())
    for i in range(0, len(names), 3):
        print(f"{label if i == 0 else '       '} written:", ", ".join(names[i:i+3]))

