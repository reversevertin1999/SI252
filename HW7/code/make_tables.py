"""Generate every LaTeX table body used in Parts F, G and H from the saved results.
Run after g_study.py, g_gb.py, h4_entropy.py.  Writes results/tables.tex and
results/f_numbers.json."""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from hw7_lib import ts_action_probs, wilson  # noqa: E402

out = {}
# ----------------------------------------------------------------- Part F
N = np.array([8, 4, 2]); S = np.array([5, 2, 1]); mu_hat = S / N
t, eps = 15, 0.15
ucb = mu_hat + np.sqrt(2 * math.log(t) / N)
g = int(np.argmax(mu_hat))
p_eps = np.full(3, eps / 3); p_eps[g] += 1 - eps
al, be = S + 1, N - S + 1
ts_mean = al / (al + be); ts_var = al * be / ((al + be) ** 2 * (al + be + 1))
q = ts_action_probs(al, be)
theta = np.array([math.log(2), 0.0, -math.log(2)]); pi = np.exp(theta - theta.max()); pi /= pi.sum()
b15 = 4 / 7
d = 1 - b15
ghat = d * (np.eye(3)[1] - pi)
theta16 = theta + 0.2 * ghat
pi16 = np.exp(theta16 - theta16.max()); pi16 /= pi16.sum()
mu_F = np.array([0.7, 0.5, 0.4])
F = {
    "mu_hat": mu_hat.tolist(), "ucb": ucb.tolist(), "ucb_action": int(np.argmax(ucb)) + 1,
    "ucb_bonus": np.sqrt(2 * math.log(t) / N).tolist(), "eps_p": p_eps.tolist(),
    "ts_alpha": al.tolist(), "ts_beta": be.tolist(), "ts_mean": ts_mean.tolist(), "ts_var": ts_var.tolist(),
    "ts_argmax_mean": int(np.argmax(ts_mean)) + 1, "q": q.tolist(),
    "pi15": pi.tolist(), "b15": b15, "d": d, "ghat": ghat.tolist(), "theta16": theta16.tolist(),
    "pi16": pi16.tolist(), "b16": b15 + d / 15,
    "mu_hat_after": (np.array([5, 3, 1]) / np.array([8, 5, 2])).tolist(),
    "ts_after": [[int(s + 1), int(n - s + 1)] for s, n in zip([5, 3, 1], [8, 5, 2])],
    "ts_after_mean": [float((s + 1) / (n + 2)) for s, n in zip([5, 3, 1], [8, 5, 2])],
    "ts_after_var": [float((s + 1) * (n - s + 1) / ((n + 2) ** 2 * (n + 3))) for s, n in zip([5, 3, 1], [8, 5, 2])],
}
vals = {name: float(pp @ mu_F) for name, pp in
        [("eps", p_eps), ("ucb", np.eye(3)[int(np.argmax(ucb))]), ("ts", q), ("gb", pi)]}
F["value"] = vals; F["regret"] = {k: 0.7 - v for k, v in vals.items()}
Phi = stats.norm.cdf
e1 = 1 - Phi(0.2 * math.sqrt(50)); e2 = 1 - Phi(0.2 / math.sqrt(1 / 190 + 1 / 10))
F["gauss"] = {"err_bal": e1, "err_skew": e2, "cum_bal": 20.0, "cum_skew": 2.0,
              "sr_bal": 0.2 * e1, "sr_skew": 0.2 * e2}
out["F"] = F

# --------------------------------------------------------------- Part G core
core = json.load(open(ROOT / "results" / "g_core.json"))
gb = json.load(open(ROOT / "results" / "g_gb.json"))
h4 = json.load(open(ROOT / "results" / "h4.json"))
CF = ["eps-fixed", "eps-decay", "ucb1", "ts", "gb"]
NAME = {"eps-fixed": r"$\varepsilon$-greedy ($0.10$)",
        "eps-decay": r"$\varepsilon$-greedy ($K/t$)",
        "ucb1": "UCB1", "ts": "TS", "gb": r"GB ($\alpha{=}0.10$)"}
SHORT = {"eps-fixed": r"$\varepsilon$-greedy (0.10)", "eps-decay": r"$\varepsilon$-greedy ($K/t$)",
         "ucb1": "UCB1", "ts": "TS", "gb": "GB"}


def f(x, nd=2):
    return f"{x:.{nd}f}"


def terminal_tables(inst):
    """Two row-blocks: performance (regret, reward, SR, error) and allocation (+ GB policy stats)."""
    perf, alloc = [], []
    for c in CF:
        r = core["records"][f"{inst}/{c}"]["5000"]
        e = r["presc_err"]
        N = r["N_T"]
        perf.append(
            f"{NAME[c]} & {r['C_T']['mean']:.1f} ({r['C_T']['se']:.1f}) & "
            f"{r['avg_reward']['mean']:.4f} ({r['avg_reward']['se']:.4f}) & "
            f"{r['presc_sr']['mean']:.4f} ({r['presc_sr']['se']:.4f}) & "
            f"{int(round(e['mean']*200))} & [{e['wilson_lo']:.3f}, {e['wilson_hi']:.3f}] \\\\")
        extra = f" & {r['policy_gap']['mean']:.4f} & {r['pi_star']['mean']:.3f}" if c == "gb" else " & -- & --"
        alloc.append(f"{NAME[c]} & {N[0]:.0f} & {N[1]:.0f} & {N[2]:.0f} & {N[3]:.0f}{extra} \\\\")
    return "\n".join(perf), "\n".join(alloc)


def checkpoint_table(inst, key, nd=3):
    rows = []
    for c in CF:
        r = core["records"][f"{inst}/{c}"]
        cells = []
        for t_ in (100, 500, 1000, 5000):
            x = r[str(t_)]
            if key == "sr":
                cells.append(f"{x['presc_sr']['mean']:.4f} ({x['emp_sr']['mean']:.4f})")
            elif key == "err":
                e, em = x["presc_err"], x["emp_err"]
                cells.append(f"{e['mean']:.3f} ({em['mean']:.3f})")
            else:   # empirical-best rule with its own Wilson interval
                em = x["emp_err"]
                cells.append(f"{em['mean']:.3f} [{em['wilson_lo']:.3f}, {em['wilson_hi']:.3f}]")
        rows.append(f"{SHORT[c]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


tex = {}
for inst in ("separated", "close"):
    tex[f"perf_{inst}"], tex[f"alloc_{inst}"] = terminal_tables(inst)
    tex[f"sr_{inst}"] = checkpoint_table(inst, "sr")
    tex[f"err_{inst}"] = checkpoint_table(inst, "err")
    tex[f"errwb_{inst}"] = checkpoint_table(inst, "errwb")

# paired
rows = []
PAIRS = [("ts", "ucb1", "TS $-$ UCB1"), ("ts", "gb", "TS $-$ GB"), ("ucb1", "gb", "UCB1 $-$ GB"),
         ("eps-decay", "ucb1", r"$\varepsilon$-decaying $-$ UCB1"),
         ("eps-fixed", "eps-decay", r"$\varepsilon$-fixed $-$ $\varepsilon$-decaying"),
         ("eps-fixed", "ts", r"$\varepsilon$-fixed $-$ TS")]
z = np.load(ROOT / "results" / "g_runs_T.npz")
for x, y, label in PAIRS:
    for inst in ("separated", "close"):
        a = z[f"{inst}__{x}__C_T"]; b = z[f"{inst}__{y}__C_T"]
        dd = a - b; m, se = dd.mean(), dd.std(ddof=1) / math.sqrt(len(dd))
        if (f"{inst}:{x}-{y}") in core["paired"]:
            assert abs(core["paired"][f"{inst}:{x}-{y}"]["C_T"][0] - m) < 1e-9
        rows.append(f"{label} & {inst} & {m:+.2f} & {se:.2f} & [{m-1.96*se:+.2f}, {m+1.96*se:+.2f}] \\\\")
tex["paired"] = "\n".join(rows)
# GB ablation
rows = []
for a in (0.01, 0.10, 1.00):
    for base in ("mean", "none"):
        r = gb["ablation"][f"alpha={a}:{base}"]
        e = r["err"]
        alloc = " & ".join("%.0f" % x for x in r["N_T"])
        rows.append("%.2f & %s & %.2f $\\pm$ %.2f & %d/100 & [%.3f, %.3f] & %.3f $\\pm$ %.3f & %.3f & %s \\\\" % (
            a, "historical mean" if base == "mean" else "none",
            r["C_T"]["mean"], r["C_T"]["se"], e["k"], e["wilson_lo"], e["wilson_hi"],
            r["pi_star"]["mean"], r["pi_star"]["se"], r["entropy"]["mean"], alloc))
tex["gb_ablation"] = "\n".join(rows)
rows = []
for a in (0.01, 0.10, 1.00):
    p = gb["paired_mean_minus_none"][f"alpha={a}"]
    rows.append("%.2f & %+.2f & %.2f & [%+.2f, %+.2f] \\\\" % (a, p["mean"], p["se"], p["lo"], p["hi"]))
tex["gb_paired"] = "\n".join(rows)
# shift
rows = []
for base in ("mean", "none"):
    s = gb["shift"][base]
    fd = [x for x in s["first_divergent_round"] if x]
    rows.append(f"{'historical mean' if base == 'mean' else 'none'} & "
                f"{'yes' if s['same_actions'] else 'no'} & {s['runs_with_divergence']}/100 & "
                f"{s['max_abs_theta_diff']:.1e} & {s['mean_C_T']:.2f} & {s['mean_C_T_shifted']:.2f} & "
                f"{s['mean_b']:.4f} & {s['mean_b_shifted']:.4f} \\\\")
tex["shift"] = "\n".join(rows)
# H4
rows = []
for lam in (0.0, 0.01, 0.05):
    r = h4["results"][f"lam={lam}"]
    e = r["err"]
    rows.append(f"{lam} & {r['C_T']['mean']:.2f} $\\pm$ {r['C_T']['se']:.2f} & {e['k']}/100 & "
                f"[{e['wilson_lo']:.3f}, {e['wilson_hi']:.3f}] & {r['entropy']['mean']:.3f} $\\pm$ {r['entropy']['se']:.3f} & "
                f"{r['pi_star']['mean']:.3f} $\\pm$ {r['pi_star']['se']:.3f} & {r['policy_gap']['mean']:.4f} $\\pm$ {r['policy_gap']['se']:.4f} \\\\")
tex["h4_main"] = "\n".join(rows)
rows = []
for k, lab in (("lam=0.01-0", "0.01"), ("lam=0.05-0", "0.05")):
    p = h4["paired_vs_lam0"][k]
    rows.append(f"{lab} & {p['C_T'][0]:+.2f} & {p['C_T'][1]:.2f} & [{p['C_T'][2]:+.2f}, {p['C_T'][3]:+.2f}] & "
                f"{p['policy_gap'][0]:+.4f} & {p['policy_gap'][1]:.4f} \\\\")
tex["h4_paired"] = "\n".join(rows)
rows = []
for lam in ("0.01", "0.02", "0.05", "0.1", "0.5"):
    th = h4["theory_optimal_policy"][lam]
    rows.append(f"{lam} & " + " & ".join(f"{x:.3f}" for x in th["pi"]) +
                f" & {th['entropy']:.3f} & {th['gap']:.4f} \\\\")
tex["h4_theory"] = "\n".join(rows)
(ROOT / "results" / "tables.tex").write_text(
    "\n\n".join(f"%% {k}\n{v}" for k, v in tex.items()))
# TeX macros so the report can \input them without hand-copying any number
(ROOT / "results" / "tables_macros.tex").write_text("% Auto-generated by code/make_tables.py; do not edit by hand.\n" + "\n".join(
    "\\newcommand{\\tbl%s}{%%\n%s\n}" % (k.replace("_", "").replace("h4", "hfour"), v.replace("\\\\", "\\tabularnewline")) for k, v in tex.items()) + "\n")
out["G"] = {k: v for k, v in core.items() if k != "records"}
out["G"]["gb"] = {k: gb[k] for k in ("shift", "paired_mean_minus_none")}
out["H4"] = {k: h4[k] for k in ("paired_vs_lam0", "theory_optimal_policy")}
(ROOT / "results" / "f_numbers.json").write_text(json.dumps(out, indent=1, default=float))
print(tex["perf_separated"]); print(); print(tex["alloc_close"]); print(); print(tex["paired"]); print(); print(tex["shift"]); print(); print(tex["h4_main"]); print(); print(tex["h4_paired"]); print(); print(tex["h4_theory"])
