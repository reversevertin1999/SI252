import json
from pathlib import Path
import uuid
import sys
from execute_cells import execute

WORK=Path(__file__).parent
def read(name): return json.loads((WORK/name).read_text())
def md(s): return {'cell_type':'markdown','metadata':{},'source':s.strip()}
def code(s): return {'cell_type':'code','metadata':{},'source':s,'execution_count':None,'outputs':[]}

cells=[md(r'''
# SI252 Reinforcement Learning — Homework 3

**Name:** jiang ye  
**Student ID:** 2026133019

Complete solutions to **Problems 1–15 and Bonus Problem 16**, including its research extension. The notebook contains derivations, algorithms, executable Python, numerical results, and analysis. The problem statements are in the accompanying `hw3.pdf`.

**Reproduction.** Open this file in Jupyter, VS Code, or Colab and use **Restart Kernel and Run All**. Required packages: `numpy`, `scipy`, `pandas`, and `matplotlib` (install with `python -m pip install numpy scipy pandas matplotlib` if needed). No external datasets, hidden helper files, downloaded images, or internet connection are required. Random seeds and simulation budgets appear in the code. The full Ising experiment is the longest part; allow a few minutes depending on hardware. All figures and results are embedded below.

**Explicit conventions.** Problem 7 does not specify $a$: we implement general $a$ and demonstrate $a=1.5$, $M=68$. Problem 11 uses the Poisson–binomial chicken–egg hierarchy stated in that section. In Problem 13, $d$ denotes the half-width of a symmetric uniform random-walk proposal. These choices are disclosed beside the relevant derivations.

**Organization:** Problems 1–4 cover geometric sampling and Monte Carlo integration; 5–7 cover discrete targets; 8–15 cover continuous MCMC, Gibbs sampling, and direct samplers; 16 covers GwG theory, exact calculations, Ising experiments, and a nonquadratic extension.

### Shared numerical tools

MCMC estimates retain rejected states. Unless stated otherwise, the tables report sample variance with denominator $n-1$, an effective sample size (ESS), and $\operatorname{MCSE}(\bar X)\approx\sqrt{s^2/\mathrm{ESS}}$. Autocorrelations use FFT autocovariances. We sum paired autocorrelations until the first nonpositive pair and make the retained pair sums nonincreasing (Geyer's initial-positive monotone procedure). We conservatively cap ESS at the number of recorded samples. These estimates quantify finite-run dependence; they do not certify convergence. Problem 16 adds between-chain diagnostics and explicitly flags nonconvergence.
'''),code((WORK/'common.py').read_text())]
cells += read('part1_cells.json')
part2=read('part2_cells.json')
for c in part2:
    if c['cell_type']=='markdown':
        s=''.join(c['source'])
        s=s.replace('Compare variance discrepancies with the reported MCSE for $(X-E[X])^2$; this is an asymptotic approximation to the variance-estimate MCSE.',
                    'For independent AR draws, the reported MCSE for $(X-E[X])^2$ is an asymptotic approximation to the variance-estimate MCSE. For the local MCMC chains, squared-state ESS and variance MCSE are finite-run diagnostics: a finite target fourth moment alone does not guarantee an MCMC central limit theorem or reliable tail uncertainty.')
        c['source']=s
cells += part2
theory=read('bonus_theory_cells.json')
for key in ('intro','AB','C','D'): cells+=theory[key]
bonus=read('bonus_experiment_cells.json')
cells+=bonus[:5]
cells.append(md(r'''
**Observed mixing at the documented seeds.** At $J=0.20$, all four methods pass the stated screening rule. Gibbs has about 23,536 effective magnetization samples from 160,000 retained records; uniform-flip MH has about 2,343, and LB/GwG about 3,399 each. At $J=0.80$, Gibbs records only one mode switch across all eight chains, while each of the three MH methods records zero. Every method is flagged for nonconvergence. LB/GwG still have pooled magnetization TV distance about $0.00077$ because the symmetric initial ensemble supplies both modes. Their very small estimated magnetization ESS (about four) and large $\widehat R$ expose the failure; the apparently accurate pooled PMF does not establish mixing. The high $\mathrm{ESS}(|m|)$ at strong coupling describes within-mode fluctuations and does not resolve the missing global exploration.
'''))
cells+=theory['F']
cells+=bonus[5:8]
cells.append(md(r'''
**Observed extension sensitivity.** As $\lambda$ increases from $0$ to $0.5$ to $1.5$, the attempted spin-1 proposal fraction decreases from approximately $0.0639$ to $0.0241$ to $0.00339$. Estimated $\mathrm{ESS}(x_1)$ falls from about $7715$ to $3199$ to $566$, while acceptance remains near $95\%$. The $\lambda=1.5$ run slightly exceeds the $\widehat R=1.01$ screening threshold and is flagged. These results separate acceptance rate, mixing quality, and invariant-target correctness.
'''))
cells+=theory['G']
cells+=theory['research']
cells+=bonus[8:]
cells.append(md(r'''
**Observed nonlinear-target results.** The exact target mean magnetization increases from $0$ to $0.0957362$ to $0.176023$ as $\kappa$ changes from $0$ to $0.5$ to $1$. The target-averaged proposal TV between GwG and exact LB increases from numerical zero to approximately $0.0104$ and $0.0204$. At these mild perturbations both methods pass the stated convergence screening and have similar acceptance (about $95\%$). No monotonic superiority in finite-run ESS follows from the gradient approximation: proposal quality, per-step cost, and Monte Carlo variability must be evaluated separately.

### References

1. SI252, **Homework 3**, supplied assignment `hw3.pdf` (problem statements and experiment protocol).
2. Eric W. Weisstein, [Batman Curve — MathWorld](https://mathworld.wolfram.com/BatmanCurve.html) (Problem 4 curve and area reference).
3. Grathwohl, W., Swersky, K., Hashemi, M., Duvenaud, D., and Maddison, C. J. (2021). [Oops I Took A Gradient: Scalable Sampling for Discrete Distributions](https://proceedings.mlr.press/v139/grathwohl21a.html), ICML / PMLR 139:3831–3841 (Problem 16 guiding reference).
'''))

for c in cells:
    c['source']=''.join(c['source'])
    c['id']=uuid.uuid4().hex[:8]

if '--execute' in sys.argv:
    cells,_=execute(cells,WORK/'all_executed_cells.json','final_')
else:
    raise RuntimeError('Use --execute so the delivered notebook contains verified outputs.')

count=0
for c in cells:
    c['source']=c['source'].splitlines(keepends=True)
    if c['cell_type']=='code':
        count+=1
        assert c['execution_count']==count
        assert not any(o['output_type']=='error' for o in c['outputs'])

notebook={'nbformat':4,'nbformat_minor':5,'metadata':{
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':sys.version.split()[0],
                     'file_extension':'.py','mimetype':'text/x-python',
                     'codemirror_mode':{'name':'ipython','version':3},'pygments_lexer':'ipython3'},
    'title':'SI252 Homework 3 — Complete Solution'},'cells':cells}
target=WORK.parent/'HW3_solution.ipynb'
target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
print('DELIVERED',target,'cells:',len(cells),'executed code cells:',count,'bytes:',target.stat().st_size)
