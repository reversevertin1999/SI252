"""Figures for Parts G and H.  Run: python plot_figs.py  (writes fig/*.png)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent / "HW7" / "code"))
from hw7_lib import Z95  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3})
CONFIGS = ["eps-fixed", "eps-decay", "ucb1", "ts", "gb"]
LABELS = {"eps-fixed": r"$\varepsilon$-greedy, $\varepsilon=0.10$",
          "eps-decay": r"$\varepsilon$-greedy, $\varepsilon_t=\min\{1,K/t\}$",
          "ucb1": "UCB1", "ts": "Thompson sampling",
          "gb": r"Gradient bandit, $\alpha=0.10$"}
COLORS = {"eps-fixed": "#8c564b", "eps-decay": "#e6a23c", "ucb1": "#1f77b4",
          "ts": "#2ca02c", "gb": "#d62728"}
TITLE = {"separated": "Separated means " + r"$\mu=(0.80,0.65,0.45,0.20)$",
         "close": "Close means " + r"$\mu=(0.55,0.52,0.50,0.45)$"}
Z = Z95


def load():
    core = json.load(open(ROOT / "results" / "g_core.json"))
    curves = np.load(ROOT / "results" / "g_curves.npz")
    gb = json.load(open(ROOT / "results" / "g_gb.json"))
    gba = np.load(ROOT / "results" / "g_gb_arrays.npz")
    h4 = json.load(open(ROOT / "results" / "h4.json"))
    h4t = np.load(ROOT / "results" / "h4_traj.npz")
    return core, curves, gb, gba, h4, h4t


# ---------------------------------------------------------------- G(b) core
def fig_regret(curves):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, inst in zip(axes, ("separated", "close")):
        for c in CONFIGS:
            m = curves[f"{inst}__{c}__cum_regret_mean"]
            s = curves[f"{inst}__{c}__cum_regret_se"]
            x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=COLORS[c], label=LABELS[c], lw=1.3)
            ax.fill_between(x, m - Z * s, m + Z * s, color=COLORS[c], alpha=0.15, lw=0)
        ax.set_xlabel("round $t$")
        ax.set_ylabel("mean cumulative pseudo-regret $\\bar C_t$")
        ax.set_title(TITLE[inst])
        ax.set_xlim(0, 5000)
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper left")
    fig.suptitle("Mean cumulative pseudo-regret (M = 200, T = 5000); bands: pointwise normal 95% CI "
                 "$\\bar C_t\\pm1.96\\,s_t/\\sqrt{M}$", y=1.02, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "g_regret.png")
    plt.close(fig)


def fig_frac_best(curves):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, inst in zip(axes, ("separated", "close")):
        for c in CONFIGS:
            m = curves[f"{inst}__{c}__instant_frac_best_mean"]
            s = curves[f"{inst}__{c}__instant_frac_best_se"]
            x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=COLORS[c], label=LABELS[c], lw=1.3)
            ax.fill_between(x, m - Z * s, m + Z * s, color=COLORS[c], alpha=0.15, lw=0)
        ax.set_xlabel("round $t$")
        ax.set_ylabel("fraction of runs pulling the best arm")
        ax.set_title(TITLE[inst])
        ax.set_xlim(0, 5000); ax.set_ylim(0, 1.02)
    axes[0].legend(loc="lower right")
    fig.suptitle("Fraction of runs selecting $a^\\star$ (M = 200); causal moving average over a "
                 "101-round window, pointwise 95% CI of the smoothed statistic", y=1.02, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "g_fracbest.png")
    plt.close(fig)


def fig_allocation(core):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    width = 0.18
    for ax, inst in zip(axes, ("separated", "close")):
        for i, c in enumerate(CONFIGS):
            r = core["records"][f"{inst}/{c}"]["5000"]
            N = np.array(r["N_T"]); se = np.array(r["N_T_se"])
            x = np.arange(4) + (i - 2) * width
            ax.bar(x, N, width, yerr=Z * se, capsize=2, color=COLORS[c], label=LABELS[c],
                   error_kw={"lw": 0.8})
        ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"arm {a+1}\n" + m for a, m in
                                                          enumerate(["$\\mu$=0.80", "$\\mu$=0.65", "$\\mu$=0.45", "$\\mu$=0.20"] if inst == "separated"
                                                                    else ["$\\mu$=0.55", "$\\mu$=0.52", "$\\mu$=0.50", "$\\mu$=0.45"])])
        ax.set_ylabel("mean pulls $\\overline{N_T(a)}$")
        ax.set_title(TITLE[inst])
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper right")
    fig.suptitle("Mean allocation at $T=5000$ (M = 200); error bars: normal 95% CI", y=1.02, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "g_alloc.png")
    plt.close(fig)


def fig_checkpoints(core):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    ts = np.array([100, 500, 1000, 5000])
    for col, inst in enumerate(("separated", "close")):
        # --- simple regret (linear axis; zeros are genuine values) ---
        ax = axes[0, col]
        for c in CONFIGS:
            r = core["records"][f"{inst}/{c}"]
            m = np.array([r[str(t)]["presc_sr"]["mean"] for t in ts])
            se = np.array([r[str(t)]["presc_sr"]["se"] for t in ts])
            me = np.array([r[str(t)]["emp_sr"]["mean"] for t in ts])
            ax.errorbar(ts, m, yerr=Z * se, color=COLORS[c], marker="o", ms=3, lw=1.2,
                        label=LABELS[c], capsize=2)
            ax.plot(ts, me, color=COLORS[c], ls=":", lw=1.0)
            if c == "gb":
                gap = np.array([r[str(t)]["policy_gap"]["mean"] for t in ts])
                gse = np.array([r[str(t)]["policy_gap"]["se"] for t in ts])
                ax.errorbar(ts, gap, yerr=Z * gse, color=COLORS[c], marker="s", ms=3, lw=0.8,
                            ls="--", capsize=2, label="GB: stochastic-policy gap $\\mu^\\star-J(\\theta_{t+1})$")
        ax.set_xscale("log")
        ax.set_xlabel("checkpoint $t$"); ax.set_ylabel("estimated SR($t$)")
        ax.set_title(TITLE[inst] + "\nsimple regret (solid: prescribed, dotted: empirical-best)")
        ax.legend(fontsize=6.5, loc="upper right")
        # --- identification error with Wilson intervals ---
        ax = axes[1, col]
        for c in CONFIGS:
            r = core["records"][f"{inst}/{c}"]
            lo = np.array([r[str(t)]["presc_err"]["wilson_lo"] for t in ts])
            hi = np.array([r[str(t)]["presc_err"]["wilson_hi"] for t in ts])
            m = np.array([r[str(t)]["presc_err"]["mean"] for t in ts])
            nz = m > 0
            ax.errorbar(ts[nz], m[nz], yerr=[(m - lo)[nz], (hi - m)[nz]], color=COLORS[c],
                        marker="o", ms=3, lw=1.2, capsize=2, label=LABELS[c])
            if (~nz).any():
                ax.plot(ts[~nz], hi[~nz], marker="^", ls="none", color=COLORS[c], ms=6,
                        mfc="none", mew=1.2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("checkpoint $t$"); ax.set_ylabel("estimated Err($t$)")
        ax.set_ylim(5e-3, 1.5)
        ax.set_title(TITLE[inst] + "\nidentification error, Wilson 95% ($\\triangle$: 0/200 errors, "
                      "upper limit shown)")
    fig.suptitle("Checkpoint diagnostics (M = 200); prescribed recommendation rule", y=1.0, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "g_checkpoints.png")
    plt.close(fig)


# ------------------------------------------------------------- G(c)/G(d) GB
def fig_gb_ablation(gb, gba):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    alphas = [0.01, 0.10, 1.00]
    xpos = np.arange(3)
    for i, (base, color) in enumerate((("mean", "#1f77b4"), ("none", "#d62728"))):
        m = [gb["ablation"][f"alpha={a}:{base}"]["C_T"]["mean"] for a in alphas]
        se = [gb["ablation"][f"alpha={a}:{base}"]["C_T"]["se"] for a in alphas]
        axes[0].bar(xpos + (i - 0.5) * 0.36, m, 0.36, yerr=Z * np.array(se), capsize=2,
                    color=color, label={"mean": "historical-mean baseline", "none": "no baseline"}[base])
        e = [gb["ablation"][f"alpha={a}:{base}"]["err"]["mean"] for a in alphas]
        lo = [gb["ablation"][f"alpha={a}:{base}"]["err"]["wilson_lo"] for a in alphas]
        hi = [gb["ablation"][f"alpha={a}:{base}"]["err"]["wilson_hi"] for a in alphas]
        axes[1].bar(xpos + (i - 0.5) * 0.36, e, 0.36, yerr=[np.clip(np.array(e) - np.array(lo), 0, None),
                                                           np.clip(np.array(hi) - np.array(e), 0, None)],
                    capsize=2, color=color, label={"mean": "historical-mean baseline", "none": "no baseline"}[base])
    axes[0].set_xticks(xpos); axes[0].set_xticklabels([f"$\\alpha$={a}" for a in alphas])
    axes[0].set_ylabel("mean $C_T$"); axes[0].legend()
    axes[0].set_title("mean regret (95% CI)")
    axes[1].set_xticks(xpos); axes[1].set_xticklabels([f"$\\alpha$={a}" for a in alphas])
    axes[1].set_ylabel("terminal error Err($T$)"); axes[1].set_ylim(0, 1)
    axes[1].set_title("terminal error (Wilson 95%)")
    data = [gba[f"pi__{a}__{b}"][:, 0] for a in alphas for b in ("mean", "none")]
    bp = axes[2].boxplot(data, positions=np.arange(6), widths=0.6, patch_artist=True, showfliers=False,
                         medianprops={"color": "black"})
    for j, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#1f77b4" if j % 2 == 0 else "#d62728"); patch.set_alpha(0.7)
    axes[2].set_xticks(np.arange(6))
    axes[2].set_xticklabels([f"$\\alpha$={a}\n{b}" for a in alphas for b in ("mean", "none")], fontsize=7)
    axes[2].set_ylabel(r"$\pi_{\theta_{T+1}}(a^\star)$")
    axes[2].set_title("terminal probability of the best arm")
    fig.suptitle("GB ablations on the close-means instance (M = 100, T = 5000)", y=1.02, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "g_gb_ablation.png")
    plt.close(fig)


def fig_gb_traj(gba):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharey=True)
    for i, a in enumerate((0.01, 0.10, 1.00)):
        for j, b in enumerate(("mean", "none")):
            ax = axes[j, i]
            tr = gba[f"traj__{a}__{b}"]      # (n_t, 6): rows = checkpoints, cols = runs
            rounds = np.arange(5, 5001, 10)[:tr.shape[0]]
            for r in range(tr.shape[1]):
                ax.plot(rounds, tr[:, r], lw=0.9)
            ax.set_title(f"$\\alpha$={a}, {'historical-mean baseline' if b == 'mean' else 'no baseline'}")
            ax.set_ylim(0, 1); ax.set_xlabel("round $t$")
            if i == 0:
                ax.set_ylabel(r"$\pi_{\theta_{t+1}}(a^\star)$")
    fig.suptitle("Individual GB policy trajectories of the policy after the round-$t$ update, $\\pi_{\\theta_{t+1}}(a^\\star)$, six runs (close means)", y=1.0, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "g_gb_traj.png")
    plt.close(fig)


def fig_h4(h4, h4t):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    lams = [0.0, 0.01, 0.05]
    cols = ["#444444", "#1f77b4", "#d62728"]
    for lam, col in zip(lams, cols):
        r = h4["results"][f"lam={lam}"]
        ts = [100, 500, 1000, 5000]
        m = np.array([r["checkpoints"][str(t)]["C_t"]["mean"] for t in ts])
        se = np.array([r["checkpoints"][str(t)]["C_t"]["se"] for t in ts])
        axes[0].errorbar(ts, m, yerr=Z * se, marker="o", color=col, capsize=2,
                         label=f"$\\lambda$={lam}")
        H = np.array([r["checkpoints"][str(t)]["entropy"]["mean"] for t in ts])
        Hse = np.array([r["checkpoints"][str(t)]["entropy"]["se"] for t in ts])
        axes[1].errorbar(ts, H, yerr=Z * Hse, marker="o", color=col, capsize=2, label=f"$\\lambda$={lam}")
        e = r["err"]
        axes[2].bar(str(lam), e["mean"], yerr=[[max(e["mean"] - e["wilson_lo"], 0.0)],
                                               [max(e["wilson_hi"] - e["mean"], 0.0)]],
                    color=col, capsize=3, label=f"$\\lambda$={lam}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("checkpoint $t$"); axes[0].set_ylabel("mean $C_t$")
    axes[0].set_title("unregularised cumulative regret"); axes[0].legend()
    axes[1].set_xscale("log"); axes[1].set_xlabel("checkpoint $t$"); axes[1].set_ylabel("mean entropy $H(\\pi_{\\theta_{t+1}})$")
    axes[1].set_title("policy entropy"); axes[1].legend()
    axes[2].set_xlabel("$\\lambda$"); axes[2].set_ylabel("terminal Err($T$)"); axes[2].set_ylim(0, 0.5)
    axes[2].set_title("terminal recommendation error (Wilson 95%)")
    fig.suptitle("H4: entropy-regularised GB, close means, $\\alpha=0.10$, M = 100, T = 5000", y=1.03, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "h4_main.png")
    plt.close(fig)
    # trajectories
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    rounds = h4t["rounds"]
    for ax, lam, col in zip(axes, lams, cols):
        tr = h4t[f"traj__{lam}"]
        for r in range(tr.shape[1]):
            ax.plot(rounds, tr[:, r], lw=0.9)
        ax.set_title(f"$\\lambda$={lam}"); ax.set_xlabel("round $t$"); ax.set_ylim(0, 1)
    axes[0].set_ylabel(r"$\pi_{\theta_{t+1}}(a^\star)$")
    fig.suptitle("H4: six individual trajectories of the policy after the round-$t$ update, $\\pi_{\\theta_{t+1}}(a^\\star)$", y=1.03, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "fig" / "h4_traj.png")
    plt.close(fig)


if __name__ == "__main__":
    core, curves, gb, gba, h4, h4t = load()
    fig_regret(curves); fig_frac_best(curves); fig_allocation(core); fig_checkpoints(core)
    fig_gb_ablation(gb, gba); fig_gb_traj(gba); fig_h4(h4, h4t)
    print("figures written:", sorted(p.name for p in (ROOT / "fig").glob("*.png")))
