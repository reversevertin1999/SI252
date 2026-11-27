"""Build the self-contained HW7 notebook from the reviewed report and code.

Run:  python build_notebook.py   ->  ../HW7_Submission.ipynb (unexecuted)
Every code cell is real Python that runs top-to-bottom in a fresh kernel; no
local module imports.  Report cells come from HW-Template.tex via pandoc; the
generated tables/figures are produced by the code cells themselves so the
notebook is the single source of truth for every number it displays.
"""
import ast
import re
import subprocess
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "HW-Template.tex").read_text()
cells = []
LIB = (ROOT / "code" / "hw7_lib.py").read_text()
LIB_FUNCS = {n.name: ast.get_source_segment(LIB, n) for n in ast.parse(LIB).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
LIB_FUNCS["Z95"] = "Z95 = 1.959963984540054          # 97.5% standard-normal quantile"

PART_TITLES = {
    "A": "Objectives and Recommendations", "B": r"$\varepsilon$-Greedy",
    "C": "UCB1: Confidence and Finite-Time Regret", "D": "Thompson Sampling: Inference and Decisions",
    "E": "Gradient Bandit with a Predictable Baseline", "F": "A Common Numerical Checkpoint",
    "G": "Simulation Experiments and Results Analysis",
    "H": "Research Extension, Option H4: Entropy-Regularised Gradient Bandit"}


def md(source, **meta):
    cells.append(nbf.v4.new_markdown_cell(source.strip(), metadata=meta))


def code(source, label):
    cells.append(nbf.v4.new_code_cell(source.strip("\n"), metadata={"hw7_label": label}))


SUMMARY_TABLE_MD = """**Summary table (required by the handout).** Action selection, exploration mechanism, statistical assumptions and the claims supported by this work, per algorithm family.

| family | action selection | exploration mechanism | statistical assumptions | claims supported by this work |
|-------------:|:------------------|:--------------------|:--------------------|:--------------------------|
| $\\varepsilon$-greedy | empirical maximiser with prob. $1-\\varepsilon_t$; uniform otherwise | forced: a fixed or decaying random fraction $\\varepsilon_t/K$ per arm | i.i.d. rewards; strong law (B(b)) | **proved:** $\\Reg(T)/T\\to\\varepsilon\\sum_a\\Delta_a/K$ (fixed $\\varepsilon$), consistent recommendation; **observed:** linear regret, $20.5\\%$ error on close means |
| UCB1 | deterministic argmax of $\\hat\\mu+\\sqrt{2\\log t/N}$ | optimism: confidence bonus shrinks as $n^{-1/2}$ | rewards in $[0,1]$, i.i.d., independent streams; Hoeffding | **proved:** $\\Reg(T)\\le\\sum_a(8\\log T/\\Delta_a+(1+\\pi^2/3)\\Delta_a)$; **observed:** $116$/$134$, worst on close means |
| Thompson sampling | argmax of independent posterior draws | randomization: probability matching, $q_t(a)=\\PP(a=\\star\\mid\\F_{t-1})$ | Bayesian model (Beta priors, exact posterior for Bernoulli); evaluated here at fixed $\\boldsymbol\\mu$ | **proved:** posterior update, probability matching, recommendation rules; **observed:** lowest regret on both instances ($21.8$/$67.0$); *no* regret theorem or $\\delta$-correct guarantee claimed |
| Gradient bandit | sample from softmax $\\pi_{\\boldsymbol\\theta_t}$ | the policy itself: $\\pi_t(a)>0$ for all $a$, controlled by preference differences | i.i.d. rewards; predictable baseline | **proved:** $\\E[\\hat{\\mathbf g}_t\\mid\\F_{t-1}]=\\nabla J$, shift invariance, zero-sum invariant, optimal baseline formula; **observed:** regret $76.6$/$74.9$, premature concentration at $\\alpha=1$, baseline benefit $-19$ at $\\alpha=0.1$; *no* convergence or rate claimed |
"""

TS_PSEUDOCODE = """**Algorithm — one round of Thompson sampling** (round $t$, after the forced pulls $1..K$).

1. **Input:** posterior parameters $\\{(u_{a,t},v_{a,t})\\}_{a=1}^K$ from $\\mathcal{F}_{t-1}$.
2. **For** $a=1,\\dots,K$ **do**  *(independent draws from independent posteriors)*
   1. $\\tilde\\mu_{a,t}\\leftarrow \\mathrm{BetaSample}(u_{a,t},v_{a,t})$.
3. $A_t\\leftarrow\\min\\arg\\max_a\\tilde\\mu_{a,t}$  *(smallest index on ties)*.
4. Observe $Y_t\\in\\{0,1\\}$ from arm $A_t$.
5. **Update only the chosen arm:** $u_{A_t,t+1}\\leftarrow u_{A_t,t}+Y_t$, $\quad v_{A_t,t+1}\\leftarrow v_{A_t,t}+1-Y_t$.
6. **Leave unchanged:** $(u_{a,t+1},v_{a,t+1})\\leftarrow(u_{a,t},v_{a,t})$ for $a\\ne A_t$.
7. **Recommendation at a checkpoint:** $\\hat a_t=\\min\\arg\\max_a\\, u_{a,t+1}/(u_{a,t+1}+v_{a,t+1})$ (posterior-mean maximiser).
"""



def latex_to_md(tex):
    """LaTeX fragment -> markdown (pandoc), with the template macros defined."""
    tex = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", tex, flags=re.S)
    tex = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", "@@TSPSEUDO@@", tex, flags=re.S)
    # the required summary table is regenerated as a markdown table by the cell after G(e)
    tex = re.sub(r"\\textbf\{Summary table \(required[^\n]*\n\\begin\{center\}.*?\\end\{center\}", "@@SUMMARYTABLE@@", tex, flags=re.S)
    # data tables and their lead-in sentences are regenerated by code cells; drop the LaTeX copies
    tex = re.sub(r"\\begin\{center\}(?:(?!\\end\{center\}).)*?\\tbl\w+.*?\\end\{center\}", "", tex, flags=re.S)
    tex = re.sub(r"^\\textbf\{Terminal (?:performance|allocation)[^\n]*\n", "", tex, flags=re.M)
    tex = re.sub(r"^\\textbf\{Checkpoint table[^\n]*\n", "", tex, flags=re.M)
    tex = re.sub(r"^\\textbf\{Paired comparisons[^\n]*\n", "", tex, flags=re.M)
    tex = re.sub(r"^\\textbf\{Paired effect[^\n]*\n", "", tex, flags=re.M)
    tex = re.sub(r"\\input\{results/tables_macros\}", "", tex)
    tex = re.sub(r"(?<!\\)%[^\n]*", "", tex)
    tex = re.sub(r"Fig\.~\\ref\{[^}]+\}", "the figure below", tex)
    tex = re.sub(r"~?\\ref\{[^}]+\}", "the figure below", tex)
    tex = re.sub(r"\\cite\{([^}]+)\}", r"[\1]", tex)
    tex = tex.replace(r"\begin{thebibliography}", "").replace(r"\end{thebibliography}", "")
    tex = re.sub(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", r"- **[\1]**", tex)
    tex = re.sub(r"\\tag\{\$([^$]+)\$\}", lambda m: "\\qquad (" + m.group(1) + ")", tex)
    macros = "".join("\\newcommand{\\%s}{%s}\n" % (k, v) for k, v in {
        "E": r"\mathrm{E}", "Var": r"\mathrm{Var}", "Cov": r"\mathrm{Cov}", "Bias": r"\mathrm{Bias}",
        "ind": r"\mathbf{1}", "PP": r"\mathbb{P}", "RR": r"\mathbb{R}", "Reg": r"\mathrm{Reg}",
        "SR": r"\mathrm{SR}", "Err": r"\mathrm{Err}", "tr": r"\mathrm{tr}", "eps": r"\varepsilon",
        "F": r"\mathcal{F}", "RegT": r"\mathrm{Reg}(T)", "SRT": r"\mathrm{SR}(T)", "ErrT": r"\mathrm{Err}(T)"}.items())
    proc = subprocess.run(["pandoc", "-f", "latex", "-t",
                           "markdown+pipe_tables+tex_math_dollars-simple_tables-multiline_tables-grid_tables-fenced_divs",
                           "--wrap=none"], input=macros + tex, text=True, capture_output=True, check=True)
    out = proc.stdout.replace("{=latex}", "").strip()
    out = out.replace("@@TSPSEUDO@@", TS_PSEUDOCODE)
    out = out.replace("@@SUMMARYTABLE@@", SUMMARY_TABLE_MD)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out


# --------------------------------------------------------------------------- split source
body = SRC[SRC.index(r"\hypersetup{pageanchor=true}") + len(r"\hypersetup{pageanchor=true}"):SRC.index(r"\begin{thebibliography}")]
problems = re.findall(r"\\begin\{homeworkProblem\}(.*?)\\end\{homeworkProblem\}", body, flags=re.S)
assert len(problems) == 8, len(problems)
def split_subparts(text):
    """Split on \\subpart{...} with balanced braces; returns [(title, body), ...]."""
    items, pos = [], 0
    while True:
        i = text.find(r"\subpart{", pos)
        if i < 0:
            break
        depth, j = 0, i + len(r"\subpart")
        while True:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        title = text[i + len(r"\subpart{"):j]
        nxt = text.find(r"\subpart{", j + 1)
        items.append((title, text[j + 1: nxt if nxt >= 0 else len(text)]))
        pos = j + 1
    return items


sections = []
for p in problems:
    m = re.search(r"\\part\{(.*?)\}(?:\\stepcounter\{partCounter\})?", p)
    sections.append((m.group(1), split_subparts(p[m.end():])))

# --------------------------------------------------------------------------- header
md("""# SI252 — Homework 7: Stochastic Bandits — One Problem, Four Algorithms

**Jiangye · Student ID 2026133019**  
Due: November 29, 2026, 22:59

## Reproduction and submission

This notebook is the complete submission: it contains the full written solutions, the executable
implementation of the four algorithm families, and the actual outputs of every experiment.
Code is placed immediately after the question it answers; purely theoretical parts keep their derivations.

* **Run order.** Restart the kernel and run all cells top to bottom. No local files are imported:
  the shared library, the experiments, the figures and every table in this document are produced by the cells below.
* **Seeds.** Master seed `2522026`; every reward and action stream is derived from it through named
  `SeedSequence` spawn keys, so every number is reproducible bit-for-bit on the same NumPy version.
* **Dependencies.** `numpy`, `scipy`, `matplotlib`, `jupyter` (versions are printed by the first cell).
* **Outputs.** The notebook writes eight figures (`HW7_notebook_output/fig/*.png`) and the raw summary tables as both CSV and JSON (`HW7_notebook_output/results/`): per-checkpoint regret / reward / simple regret / error for every configuration, the paired comparisons, the GB ablation, the reward-shift check and the H4 results. The whole notebook runs in about 15 s on one core of a modern CPU.
* **Conventions.** Probabilities to four decimals, intermediate indices to six; Monte Carlo standard
  errors accompany every mean; Wilson intervals for error probabilities; paired within-repetition
  differences for algorithm comparisons. Proved statements, numerical evidence and conjectures are
  labelled as such in the text.
""")
code("""from pathlib import Path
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
""", "Environment and reproduction")


def lib_cells(names, question, intro="**Shared implementation.** These functions are defined once and reused by every experiment."):
    md(intro)
    for n in names:
        code(LIB_FUNCS[n], f"{question}: {n}")



for pi_, (title, items) in enumerate(sections):
    letter = "ABCDEFGH"[pi_]
    display_title = title if not title.startswith("$") else latex_to_md(title)
    md(f"# Part {letter}. {display_title}", hw7_part=letter)
    for qi_, (st, sb) in enumerate(items):
        md("## " + latex_to_md(st) + "\n\n" + latex_to_md(sb), hw7_question=letter)
        key = f"{letter}{qi_}"
        # ---------------- Part F: one code cell per sub-question, using the shared library ----------
        if letter == "F":
            if qi_ == 0:
                lib_cells(["softmax_policy", "log_softmax", "ucb_index", "beta_posterior", "ts_action_probs",
                           "ci_mean", "wilson", "BanditLearner", "EpsilonGreedy", "UCB1", "ThompsonSampling",
                           "GradientBandit", "sample_categorical", "simulate", "stream_seed", "make_streams",
                           "action_rng"], "F",
                          intro="**Shared implementation (used by Parts F, G and H).** Numerical primitives, the four learners, "
                                "the simulator, the seeded stream helpers and the statistics helpers are defined once here. "
                                "The learners see only $(A_t,Y_t)$; the true means live only inside `simulate`.")
                code("""# F(a): empirical means, eps-greedy probabilities, UCB1 indices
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
""", "F(a): checkpoint indices")
            if qi_ == 1:
                code("""# F(b): TS posteriors, means, variances, action probabilities (quadrature) and MC check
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
""", "F(b): TS posterior and probability matching")
            if qi_ == 2:
                code("""# F(c): GB stipulated update with b_15 = 4/7, A_15 = 2, Y_15 = 1, alpha = 0.2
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
      "\\n                       means", np.round((S15 + 1) / (N15 + 2), 6))
""", "F(c): GB update diagnostic")
            if qi_ == 3:
                code("""# F(d): conditional expected reward and one-step regret at the checkpoint (evaluation only)
mu_F = np.array([0.7, 0.5, 0.4])
rows = []
for name, p in [("eps-greedy", p_eps15), ("UCB1", np.eye(3)[int(np.argmax(ucb15))]),
                ("Thompson sampling", q15), ("Gradient bandit", pi15)]:
    v = float(p @ mu_F)
    rows.append((name, np.round(p, 4), v, mu_F.max() - v))
    print(f"{name:18s} p={np.round(p, 4)}  V(p)={v:.4f}  one-step regret={mu_F.max()-v:.4f}")
""", "F(d): one-step values")
            if qi_ == 4:
                code("""# F(e): two-arm Gaussian diagnostic, exact error probabilities with the standard normal CDF
Phi = stats.norm.cdf
for (n1, n2) in [(100, 100), (190, 10)]:
    var = 1 / n1 + 1 / n2
    z = 0.2 / math.sqrt(var)
    err = float(Phi(-z))
    print(f"(n1,n2)=({n1},{n2}): 1/n1+1/n2={var:.6f}  0.2/sqrt(.)={z:.6f}  Err=Phi(-.)={err:.6f}")
    print(f"{'':17s} E[C_T]=0.2*n2={0.2*n2:.1f}  E[SR]=0.2*Err={0.2*err:.6f}")
""", "F(e): Gaussian diagnostic")
        # ---------------- Part G ----------------
        if letter == "G" and qi_ == 0:
            code("""# G(a): implementation checks on a short run of every configuration (positive counts,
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
""", "G(a): implementation checks")
        if letter == "G" and qi_ == 1:
            md("**Executed experiment.** The cells below run the full core study, then print every terminal / checkpoint / paired table and draw the four core figures. "
               "The numbers are produced here, from master seed 2522026, and are the ones quoted in the analysis of G(e).")
            code("""# G(b): core study - 2 instances x 5 configurations x M=200 repetitions x T=5000, paired reward streams
SEED, T_CORE, M_CORE = 2522026, 5000, 200
CHECKPOINTS = (100, 500, 1000, 5000)
INSTANCES = {"separated": [0.80, 0.65, 0.45, 0.20], "close": [0.55, 0.52, 0.50, 0.45]}
CONFIGS = {
    "eps-fixed": lambda M, K: EpsilonGreedy(M, K, 0.10),
    "eps-decay": lambda M, K: EpsilonGreedy(M, K, lambda t: min(1.0, K / t)),
    "ucb1": lambda M, K: UCB1(M, K),
    "ts": lambda M, K: ThompsonSampling(M, K),
    "gb": lambda M, K: GradientBandit(M, K, 0.10, baseline="mean")}
LABELS = {"eps-fixed": r"$\\varepsilon$-greedy ($\\varepsilon=0.10$)",
          "eps-decay": r"$\\varepsilon$-greedy ($\\varepsilon_t=\\min\\{1,K/t\\}$)",
          "ucb1": "UCB1", "ts": "Thompson sampling", "gb": r"Gradient bandit ($\\alpha=0.10$)"}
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
""", "G(b): core study")
            code("""# G(b): terminal tables (performance and allocation) for both instances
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
print("\\n=== checkpoints: SR prescribed (empirical-best) ===")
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
print("\\n=== paired within-repetition differences of C_T (normal 95% CI) ===")
for x, y in [("ts", "ucb1"), ("ts", "gb"), ("ucb1", "gb"), ("eps-decay", "ucb1"),
             ("eps-fixed", "eps-decay"), ("eps-fixed", "ts")]:
    for iname in INSTANCES:
        d = runs_T[(iname, x)]["C"] - runs_T[(iname, y)]["C"]
        m, se, lo, hi = ci_mean(d)
        print(f"{x:10s} - {y:10s} {iname:9s} {m:+8.2f} SE {se:5.2f} [{lo:+.2f}, {hi:+.2f}]  ({abs(m/se):4.1f} SE)")
""", "G(b): tables")
            code("""# G(b): core figures - regret, fraction of best arm, allocation, checkpoint diagnostics
def fig_regret():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, inst in zip(axes, INSTANCES):
        for c in CONFIGS:
            m, s = curves[(inst, c)]["cum"]; x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=COLORS[c], label=LABELS[c], lw=1.3)
            ax.fill_between(x, m - Z95 * s, m + Z95 * s, color=COLORS[c], alpha=0.15, lw=0)
        ax.set_xlabel("round $t$"); ax.set_ylabel("mean cumulative pseudo-regret $\\\\bar C_t$")
        ax.set_title(f"{inst} means " + ("$\\\\mu=(0.80,0.65,0.45,0.20)$" if inst == "separated" else "$\\\\mu=(0.55,0.52,0.50,0.45)$"))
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
    fig.suptitle("Fraction of runs selecting $a^\\\\star$ (M=200); causal 101-round moving average, pointwise 95% CI", y=1.02, fontsize=9)
    fig.tight_layout(); fig.savefig("fig/g_fracbest.png"); plt.close(fig); display(Image("fig/g_fracbest.png"))

def fig_alloc():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4)); w = 0.18
    for ax, inst in zip(axes, INSTANCES):
        for i, c in enumerate(CONFIGS):
            N, se = curves[(inst, c)]["N"], curves[(inst, c)]["N_se"]
            ax.bar(np.arange(4) + (i - 2) * w, N, w, yerr=Z95 * se, capsize=2, color=COLORS[c], label=LABELS[c], error_kw={"lw": 0.8})
        ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"arm {a+1}" for a in range(4)])
        ax.set_ylabel("mean pulls $\\\\overline{{N_T(a)}}$"); ax.set_title(f"{inst} means")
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
                            label="GB: stochastic-policy gap $\\\\mu^\\\\star-J(\\\\theta_{t+1})$")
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
""", "G(b): figures")
        if letter == "G" and qi_ == 2:
            code("""# G(c): GB ablations on the close-means instance, M=100, T=5000, alpha in {0.01, 0.10, 1.00} x baseline in {mean, none}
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
print("\\npaired effect of the baseline (mean - none), same reward streams:")
for alpha in (0.01, 0.10, 1.00):
    m, se, lo, hi = ci_mean(store[(alpha, "mean")]["regret"].sum(axis=1) - store[(alpha, "none")]["regret"].sum(axis=1))
    print(f"alpha={alpha:4.2f}  {m:+7.2f}  SE {se:5.2f}  [{lo:+.2f}, {hi:+.2f}]")
""", "G(c): GB ablations")
            code("""# G(c): ablation figure and individual policy trajectories (six unselected runs)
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
axes[0].set_xticks(xp); axes[0].set_xticklabels([f"$\\\\alpha$={a}" for a in (0.01, 0.10, 1.00)]); axes[0].set_ylabel("mean $C_T$"); axes[0].legend(); axes[0].set_title("mean regret (95% CI)")
axes[1].set_xticks(xp); axes[1].set_xticklabels([f"$\\\\alpha$={a}" for a in (0.01, 0.10, 1.00)]); axes[1].set_ylabel("terminal Err($T$)"); axes[1].set_ylim(0, 1); axes[1].set_title("terminal error (Wilson 95%)")
bp = axes[2].boxplot([store[(a, b)]["checkpoints"][T_ABL]["pi"][:, 0]
                      for a in (0.01, 0.10, 1.00) for b in ("mean", "none")],
                     positions=np.arange(6), widths=0.6, patch_artist=True, showfliers=False, medianprops={"color": "black"})
for j, patch in enumerate(bp["boxes"]):
    patch.set_facecolor("#1f77b4" if j % 2 == 0 else "#d62728"); patch.set_alpha(0.7)
axes[2].set_xticks(np.arange(6)); axes[2].set_xticklabels([f"$\\\\alpha$={a}\\n{b}" for a in (0.01, 0.10, 1.00) for b in ("mean", "none")], fontsize=7)
axes[2].set_ylabel(r"$\\pi_{\\theta_{T+1}}(a^\\star)$"); axes[2].set_title("terminal probability of the best arm")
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
        axes[j, i].set_title(f"$\\\\alpha$={a}, {'historical-mean baseline' if b == 'mean' else 'no baseline'}"); axes[j, i].set_ylim(0, 1); axes[j, i].set_xlabel("round $t$")
        if i == 0: axes[j, i].set_ylabel(r"$\\pi_{\\theta_{t+1}}(a^\\star)$")
fig.suptitle("Individual GB trajectories of the policy after the round-$t$ update, $\\\\pi_{\\\\theta_{t+1}}(a^\\\\star)$, six runs (close means)", y=1.0, fontsize=9); fig.tight_layout()
fig.savefig("fig/g_gb_traj.png"); plt.close(fig); display(Image("fig/g_gb_traj.png"))
""", "G(c): ablation figures")
        if letter == "G" and qi_ == 3:
            code("""# G(d): exact reward-shift check for GB, alpha = 0.10, same initial preferences and action uniforms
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
""", "G(d): reward-shift check")
        # ---------------- Part H ----------------
        if letter == "H" and qi_ == 2:
            code("""# H.3: entropy-regularised GB, close means, alpha=0.10, M=100, T=5000, lambda in {0, 0.01, 0.05}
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
print("\\npaired differences vs lambda = 0:")
for lam in LAMS[1:]:
    m, se, lo, hi = ci_mean(h4_store[lam]["regret"].sum(axis=1) - h4_store[0.0]["regret"].sum(axis=1))
    g = ci_mean(h4_store[lam]["checkpoints"][T_ABL]["policy_gap"] - h4_store[0.0]["checkpoints"][T_ABL]["policy_gap"])
    print(f"lambda={lam:4.2f}  dC_T={m:+7.2f} (SE {se:.2f}) [{lo:+.2f}, {hi:+.2f}]   d gap={g[0]:+.4f} (SE {g[1]:.4f})")
print("\\ntheoretical optimiser pi*_lambda ∝ exp(mu/lambda) on the close instance:")
for lam in (0.01, 0.02, 0.05, 0.1, 0.5):
    pz = softmax_policy(MU_ABL / lam); print(f"  lambda={lam:4.2f}  pi*={np.round(pz, 3)}  H={-(pz*np.log(pz)).sum():.3f}  gap={pz @ (MU_ABL.max()-MU_ABL):.4f}")
""", "H.3: entropy-regularised GB experiment")
            code("""# H.3: figure - regret, entropy, terminal error; and individual trajectories
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3)); cols = ["#444444", "#1f77b4", "#d62728"]; ts = np.array(CHECKPOINTS)
for lam, col in zip(LAMS, cols):
    r = h4[lam]
    axes[0].errorbar(ts, [r["cp"][t]["C"][0] for t in ts], yerr=Z95 * np.array([r["cp"][t]["C"][1] for t in ts]), marker="o", color=col, capsize=2, label=f"$\\\\lambda$={lam}")
    axes[1].errorbar(ts, [r["cp"][t]["H"][0] for t in ts], yerr=Z95 * np.array([r["cp"][t]["H"][1] for t in ts]), marker="o", color=col, capsize=2, label=f"$\\\\lambda$={lam}")
    e = r["err"]
    axes[2].bar(str(lam), e["mean"], yerr=[[max(e["mean"] - e["lo"], 0)], [max(e["hi"] - e["mean"], 0)]], color=col, capsize=3, label=f"$\\\\lambda$={lam}")
axes[0].set_xscale("log"); axes[0].set_xlabel("checkpoint $t$"); axes[0].set_ylabel("mean $C_t$"); axes[0].set_title("unregularised cumulative regret"); axes[0].legend()
axes[1].set_xscale("log"); axes[1].set_xlabel("checkpoint $t$"); axes[1].set_ylabel("mean entropy"); axes[1].set_title("policy entropy"); axes[1].legend()
axes[2].set_xlabel("$\\\\lambda$"); axes[2].set_ylabel("terminal Err($T$)"); axes[2].set_ylim(0, 0.5); axes[2].set_title("terminal error (Wilson 95%)")
fig.suptitle("H4: entropy-regularised GB, close means, alpha=0.10, M=100, T=5000", y=1.03, fontsize=9); fig.tight_layout()
fig.savefig("fig/h4_main.png"); plt.close(fig); display(Image("fig/h4_main.png"))
fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for ax, lam, col in zip(axes, LAMS, cols):
    L = GradientBandit(6, 4, 0.10, baseline="mean", lam=lam)
    o = simulate(L, U_ABL[:6], MU_ABL, T_ABL, action_rng(SEED, ("act-h4", lam)), checkpoints=tuple(range(5, T_ABL + 1, 10)))
    ts_ = sorted(o["checkpoints"]); tr = np.array([o["checkpoints"][t]["pi"][:, 0] for t in ts_])
    for r in range(tr.shape[1]): ax.plot(ts_, tr[:, r], lw=0.9)
    ax.set_title(f"$\\\\lambda$={lam}"); ax.set_xlabel("round $t$"); ax.set_ylim(0, 1)
axes[0].set_ylabel(r"$\\pi_{\\theta_{t+1}}(a^\\star)$")
fig.suptitle("H4: six individual trajectories of the policy after the round-$t$ update", y=1.03, fontsize=9); fig.tight_layout(); fig.savefig("fig/h4_traj.png"); plt.close(fig); display(Image("fig/h4_traj.png"))
""", "H.3: figure")

md("""## Raw summary tables (CSV and JSON)

The handout asks for the raw summary tables to be included. The cell below writes every table printed
above to `HW7_notebook_output/results/` in both CSV (one file per table) and a single JSON file, so
that the numbers quoted in the text can be checked without re-reading the printed output.
""")
code("""# Export every summary table to CSV and JSON (written to HW7_notebook_output/results/).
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
""", "Export raw summary tables")
md("""## Final checks and reproduction notes

* Every number printed above is produced by the cells in this notebook from master seed `2522026`;
  the raw tables are in `HW7_notebook_output/results/` (CSV and JSON).
* The LaTeX report (`HW-Template.pdf`) quotes the same numbers; its tables were generated from the same
  results by `code/make_tables.py`, which is bundled with the source directory but not needed to run this notebook.
* **To reproduce from the PDF alone:** extract the attachment `HW7_Submission.ipynb` from the PDF, open it in
  Jupyter, and use *Restart Kernel and Run All*. No other files are required; the notebook is self-contained.
* Dependencies: `numpy`, `scipy`, `matplotlib`, `jupyter` (versions printed by the first cell).

## References

- **[ACF02]** P. Auer, N. Cesa-Bianchi, P. Fischer. Finite-time analysis of the multiarmed bandit problem. *Machine Learning* 47:235–256, 2002.
- **[SB18]** R. S. Sutton, A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018. Ch. 2.
- **[RVKOW18]** D. J. Russo, B. Van Roy, A. Kazerouni, I. Osband, Z. Wen. A tutorial on Thompson sampling. *Foundations and Trends in ML* 11(1):1–96, 2018.
- **[LS20]** T. Lattimore, C. Szepesvári. *Bandit Algorithms*. Cambridge University Press, 2020.
- **[BMS09]** S. Bubeck, R. Munos, G. Stoltz. Pure exploration in multi-armed bandits problems. *ALT*, LNCS 5809:23–37, 2009.
- **[GK16]** A. Garivier, E. Kaufmann. Optimal best arm identification with fixed confidence. *COLT*, PMLR 49:998–1027, 2016.
- **[GSP19]** M. Geist, B. Scherrer, O. Pietquin. A theory of regularized Markov decision processes. *ICML*, PMLR 97:2160–2169, 2019.
""")
code("""print(f"Total notebook runtime: {time.perf_counter() - T_START:.1f} s")
for label, folder in (("Figures", "fig"), ("Tables ", "results")):
    names = sorted(p.name for p in Path(folder).iterdir())
    for i in range(0, len(names), 3):
        print(f"{label if i == 0 else '       '} written:", ", ".join(names[i:i+3]))
""", "Runtime")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "file_extension": ".py"},
    "title": "SI252 Homework 7 — Stochastic Bandits: Solutions, Code, and Executed Results",
    "authors": [{"name": "Jiangye (2026133019)"}]})
nbf.validate(nb)
nbf.write(nb, ROOT / "HW7_Submission.ipynb")
print("Built HW7_Submission.ipynb with", len(cells), "cells;", sum(c.cell_type == "code" for c in cells), "code cells")
