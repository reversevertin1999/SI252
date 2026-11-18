"""Build a self-contained notebook from the reviewed HW6 report and code."""
from pathlib import Path
import ast
import base64
import re
import subprocess
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'HW-Template.tex').read_text()
cells = []


def md(source, **metadata):
    cells.append(nbf.v4.new_markdown_cell(source.strip(), metadata=metadata))


def code(source, label):
    cells.append(nbf.v4.new_code_cell(source.strip(), metadata={'hw6_label': label}))


def latex_markdown(source):
    source = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '', source, flags=re.S)
    source = re.sub(r'\\(?:begin|end)\{homeworkProblem\}', '', source)
    source = re.sub(r'\\part\{[^}]+\}', '', source)
    source = re.sub(r'\\(?:clearpage|small|normalsize|centering)\b', '', source)
    source = re.sub(r'\\(?:begin|end)\{center\}', '', source)
    source = re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]+\}', '', source)
    source = re.sub(r'(?<!\\)%[^\n]*', '', source)
    source = source.replace(r'\end{document}', '')
    source = re.sub(r'Figs?\.\s*~?\\ref\{[^}]+\}', 'the plots below', source)
    source = re.sub(r'~?\\ref\{[^}]+\}', 'the corresponding plot', source)
    source = source.replace(r'\begin{psmallmatrix}', r'\begin{pmatrix}')
    source = source.replace(r'\end{psmallmatrix}', r'\end{pmatrix}')
    macros = ''.join(chr(92) + 'newcommand{' + chr(92) + key + '}{' + value + '}\n' for key, value in {
        'E': r'\mathrm{E}', 'Var': r'\mathrm{Var}', 'Cov': r'\mathrm{Cov}',
        'Bias': r'\mathrm{Bias}', 'ind': r'\mathbf{1}',
        'PP': r'\mathbb{P}', 'RR': r'\mathbb{R}'}.items())
    proc = subprocess.run([
        'pandoc', '-f', 'latex', '-t',
        'markdown+pipe_tables+tex_math_dollars-simple_tables-multiline_tables-grid_tables-fenced_divs',
        '--wrap=none'], input=macros + source, text=True, capture_output=True, check=True)
    out = proc.stdout
    # Pandoc uses an explicit raw-TeX marker for a few unsupported commands.
    out = out.replace('{=latex}', '')
    return out.strip()


libsource = (ROOT / 'code/hw6_lib.py').read_text()
functions = {node.name: ast.get_source_segment(libsource, node)
             for node in ast.parse(libsource).body if isinstance(node, ast.FunctionDef)}


def lib(names, question):
    md('**Executable implementation.** These functions are reused by the later experiments.')
    for name in names:
        body = functions[name]
        if name == 'hmm_forward':
            body = body.replace('Unscaled alpha_t(i) = p(x_{1:t}, z_t = i); returns (alpha, c) with',
                                'Scaled filter f_t(i); returns (f, c) with')
        if name == 'hmm_best_permutation':
            body = body.replace('learned_label -> true_label', 'true_label -> learned_label')
        if name == 'hmm_bw_train':
            body = body.replace('(ll_old - ll_new)', '(ll_new - ll_old)')
        code(body, f'{question}: {name}')


def script(filename, question):
    """Show and execute real Python, with no imports of unseen local files."""
    src = (ROOT / 'code' / filename).read_text()
    tree = ast.parse(src)
    prefix = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == 'hw6_lib':
            continue
        part = ast.get_source_segment(src, node)
        if 'sys.path.insert' in part:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.FunctionDef, ast.If)):
            if prefix:
                code('\n'.join(prefix), f'{question}: imports and settings')
                prefix = []
            label = node.name if isinstance(node, ast.FunctionDef) else 'run experiment'
            code(part, f'{question}: {label}')
        else:
            prefix.append(part)
    if prefix:
        code('\n'.join(prefix), f'{question}: calculation')


plot_src = (ROOT / 'code/plot_figs.py').read_text()
plot_headers = list(re.finditer(r'^# ---------- (.*?) ----------\s*$', plot_src, re.M))
plots = {}
for i, match in enumerate(plot_headers):
    end = plot_headers[i+1].start() if i+1 < len(plot_headers) else len(plot_src)
    plots[match.group(1)] = plot_src[match.end():end].strip()


def plot(key, filename, caption):
    body = plots[key]
    body = re.sub(r'^print\("figures written:.*$', '', body, flags=re.M)
    if filename == 'f2_mse.png':
        body = body.replace("[0.28, 0.58, 0.38, 0.30]", "[0.08, 0.58, 0.38, 0.30]")
    code(body + f'\ndisplay(Image(filename="../fig/{filename}"))', f'Plot: {filename}')
    md('*' + caption + '*')


md('''# SI252 — Homework 6: State-Space Models

**Jiangye · Student ID 2026133019**  
Due: November 22, 2026, 10:59 pm

## Reproduction and submission

This report contains the full written solutions, executable Python cells, and their actual outputs.
Code is placed immediately after its corresponding question; purely theoretical questions retain their derivations.
Shared inference functions are defined in Parts B, D, and E and reused in the experiments.
Run the notebook from the first cell to the last using **Restart Kernel and Run All**.
No pre-existing local Python files, figures, or saved results are required.

Install the dependencies with `python -m pip install numpy scipy matplotlib sympy jupyter nbconvert`.
The code records the actual software versions below and uses master seed **2522026**.
Outputs are written to a separate `HW6_notebook_output` folder. All simulations are recomputed;
execution may take several minutes. Reported runtimes depend on the machine and system load.
The original report's timing discussion refers to its recorded run; the executable outputs and cost plots
below also show the timings measured during this notebook run.

The submission PDF prints every code cell and its output. It also embeds this executed `.ipynb`
as a PDF attachment, so the complete runnable notebook can be extracted from the same submission file.
''')
code('''from pathlib import Path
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
''', 'Environment and reproduction')

matches = list(re.finditer(r'\\subpart\{([^}]+)\}', SOURCE))
sections = {}
for i, match in enumerate(matches):
    title = match.group(1)
    if not re.match(r'[A-G]\d+ ', title):
        continue
    end = matches[i+1].start() if i+1 < len(matches) else len(SOURCE)
    body = SOURCE[match.end():end]
    if '\\end{homeworkProblem}' in body:
        body = body.split('\\end{homeworkProblem}')[0]
    sections[title.split()[0]] = (title, body)

parts = {'A': 'Unified State-Space Framework', 'B': 'HMMs: Three Tasks and Algorithms',
         'C': 'Optimal Scalar Estimation', 'D': 'Scalar Kalman Filtering: Three Viewpoints',
         'E': 'Scalar EKF, UKF, and Particle Filtering', 'F': 'Simulation and Result Analysis',
         'G': 'Synthesis and Research Extension'}
mapping = {
    'B1': ['hmm_forward', 'hmm_loglik'],
    'B2': ['hmm_scaled_messages', 'hmm_forward_backward'],
    'B3': ['hmm_viterbi'], 'B4': ['hmm_bw_step', 'hmm_bw_train'],
    'B5': ['hmm_best_permutation'], 'D1': ['kf_run'],
    'D3': ['vi_update', 'elbo_gauss'],
    'E1': ['f_t', 'fprime', 'hfun', 'hprime', 'ekf'],
    'E2': ['ukf_weights', 'ukf'],
    'E3': ['systematic_resample', 'weighted_quantiles', 'bootstrap_pf', 'gauss_ll']}
previous_part = None
for question, (title, body) in sections.items():
    if question[0] != previous_part:
        md(f'# Part {question[0]}. {parts[question[0]]}')
        previous_part = question[0]
    md('## ' + title)
    # The prose and all tables are retained; plots are generated below the code.
    prose = latex_markdown(body)
    if question == 'F3':
        prose = prose.replace('the plots below for E4;', 'the E4 plot above;')
    if question == 'G2':
        prose = prose.replace('**Interpretation.**',
            '![R1 pilot: first-trajectory state and mode estimates.](attachment:r1_note.png)\n\n'
            '**Interpretation.**')
    md(prose, hw6_question=question)
    if question == 'G2':
        cells[-1]['attachments'] = {'r1_note.png': {'image/png':
            base64.b64encode((ROOT / 'fig/r1_switch.png').read_bytes()).decode()}}
    if question in mapping:
        lib(mapping[question], question)
    if question == 'B6':
        code('''from fractions import Fraction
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
print("Unscaled alpha:\\n", alpha)
print("Unscaled beta:\\n", beta)
print("Predictive normalizers:", c)
print("Filtering posteriors:\\n", f)
print("Smoothing posteriors:\\n", gamma)
print("Pairwise posteriors:\\n", xi)
print("Viterbi delta:\\n", delta)
print("Backpointers (times 2..4, one-based):\\n", psi[1:] + 1)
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
print("New pi:", pn, "\\nNew A:\\n", an, "\\nNew B:\\n", bn)
new_evidence = np.exp(hmm_loglik(pn, an, bn, x_b6))
assert new_evidence >= float(evidence)
print("Evidence after one EM step:", new_evidence)
''', 'B6: exact enumeration and algorithm checks')
    if question == 'C3':
        code('''outcomes_c3 = np.array([[-1, -2, -3], [-1, 2, 1],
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
''', 'C3: exact four-outcome verification')
    if question == 'C4':
        code('''def sensor_update(mean, variance, observation, noise_variance):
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
''', 'C4: sequential sensor fusion')
    if question == 'D4':
        src = (ROOT / 'code/d4_kf.py').read_text().split('# ---- D5:')[0]
        src = re.sub(r'^from hw6_lib import.*\n', '', src, flags=re.M)
        src = src.replace('== 9/14?', '== 5/9?').replace('q = (0.3, 0.4)', 'q = (0.37, 0.61)')
        src = src.replace('m=0.3, s2=0.4', 'm=0.37, s2=0.61')
        code(src, 'D4: fractions, three derivations, and ELBO identity')
    if question == 'D5':
        code('''P_iter = 1.0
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
''', 'D5: Riccati and static limits')
    if question == 'E4':
        src = (ROOT / 'code/e4_static.py').read_text()
        src = re.sub(r'^from hw6_lib import.*\n', '', src, flags=re.M)
        code(src, 'E4: quadrature, EKF/UKF, and four particles')
        code('''# Independent static importance sample, also used for the F3(c) comparison.
static_rng = np.random.default_rng(np.random.SeedSequence(
    entropy=2522026, spawn_key=(2, 999, 5000)))
static_z = static_rng.normal(0, 1, 5000)
static_lw = -0.5*np.log(2*np.pi*0.25) - (1-static_z**2/2)**2/(2*0.25)
static_w = np.exp(static_lw-static_lw.max())
static_w /= static_w.sum()
np.savez("../fig_src/f3_post.npz", zp=static_z, wp=static_w)
print("Static PF-5000 mean:", np.dot(static_w, static_z))
''', 'E4: static particle comparison')
        plot('E4: static posterior', 'e4_static.png',
             'E4/F3(c): quadrature posterior, EKF and UKF Gaussians, four diagnostic particles, and an independent PF-5000 sample.')
    if question == 'F1':
        md('**Executed experiment.** All five datasets and all five starts are recomputed; no saved fitted parameters are loaded.')
        script('f1_hmm.py', 'F1')
        plot('F1: EM learning curves', 'f1_curves.png',
             'F1(a): every initialization for every dataset; panel titles give stopping iterations (cap 100).')
    if question == 'F2':
        md('**Executed experiment.** The complete J=500 simulations, VI checks, and missing-data comparison follow.')
        script('f2_kf.py', 'F2')
        plot('F2: MSE/P_t against time; NEES of run-averaged curve', 'f2_mse.png',
             'F2(b): empirical MSE versus reported variance, and run-averaged NEES; insets show the full misspecified-filter range.')
        plot('F2: missing observations', 'f2_missing.png',
             'F2(c): observations 41–60 are withheld; the correct KF uncertainty grows during the gap.')
    if question == 'F3':
        md('**Executed experiment.** Main and stress experiments share latent states and standard-normal observation noise; particle streams are separate.')
        script('f3_nonlinear.py', 'F3')
        for key, filename, caption in [
            ('F3: posterior snapshots', 'f3_post.png', 'F3(c): weighted particle histograms and Gaussian approximations at t=10,25,50.'),
            ('F3: trajectory + ESS', 'f3_ess.png', 'F3(d): first-trajectory estimates and pre-resampling ESS across all 30 trajectories.'),
            ('F3: accuracy vs cost', 'f3_cost.png', 'F3(d,e): RMSE and predictive NLL versus runtime, measured in this notebook execution.')]:
            plot(key, filename, caption)
    if question == 'G2':
        md('**End of research note. Executable implementation and pilot outputs follow.**\n\n'
           'ESS applies only to particle methods. The deterministic mixture bank has no particle '
           'weights, so its min_ess=None (null in JSON) means "not applicable". '
           'This diagnostic is reported only for particle methods.')
        script('r1_switch.py', 'G2/R1')
        plot('R1', 'r1_switch.png',
             'G2/R1: first trajectory, scalar estimates and uncertainty, and filtered mode probabilities.')

md('## Final numerical checks')
code('''f1_check = json.load(open("../results/f1_results.json"))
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
''', 'Final numerical checks')
nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'file_extension': '.py'},
    'title': 'SI252 Homework 6 — Solutions, Code, and Executed Results',
    'authors': [{'name': 'Jiangye (2026133019)'}]})
nbf.validate(nb)
destination = ROOT / 'HW6_Submission.ipynb'
nbf.write(nb, destination)
print('Built', destination, 'with', len(cells), 'cells;',
      sum(c.cell_type == 'code' for c in cells), 'code cells')
