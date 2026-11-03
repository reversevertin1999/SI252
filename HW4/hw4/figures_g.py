"""Figures for Part G (reads results/*.csv written by hw4.partG).  Run: python -m hw4.figures_g"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import FIGURES, RESULTS
from .data import P_DATA
from .figures import plt
from .fields import (DELTA, P_ONE, Q_SIGMA1, SIGMAS, b_vp, eps_star, law_fm, law_ve, law_vp, score_ve,
                     score_vp, u_star)
from .partG import ORACLE, SAMPLERS, initial, load_models, run_sampler, rng_for
from .samplers import annealed_langevin, ddpm_exact, ddpm_gaussian, fm_ode, vp_pf_ode, vp_reverse_sde

PRIMARY = ["DDPM", "NCSN", "VP-SDE", "PF-ODE Euler", "FM Euler"]
COLORS = {"DDPM": "C0", "NCSN": "C1", "VP-SDE": "C2", "PF-ODE Euler": "C3", "PF-ODE Heun": "C5",
          "FM Euler": "C4", "FM Heun": "C6", "DDPM exact": "k"}
BUDGETS = [100, 250, 500, 1000]


def _iid_band(ax, iid, col, law="p_data"):
    v = iid.loc[iid["law"] == law, col]
    ax.axhspan(v.mean() - v.std(), v.mean() + v.std(), color="0.85", zorder=0)
    ax.axhline(v.mean(), color="0.5", lw=0.8, zorder=0, label=f"iid baseline ({law})")


def _learned_summary(g2, sampler, col):
    """Per budget: mean over models of per-model means, and sd across the 3 models."""
    d = g2[(g2["sampler"] == sampler) & (g2["field"] == "learned")]
    per_model = d.groupby(["nfe", "model_seed"])[col].mean().reset_index()
    s = per_model.groupby("nfe")[col].agg(["mean", "std"]).reset_index()
    return s


def _oracle_summary(df, sampler, col, field="oracle"):
    d = df[(df["sampler"] == sampler) & (df["field"] == field)]
    return d.groupby("nfe")[col].agg(["mean", "std"]).reset_index()


def fig_g1(g1, iid):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ex = g1[(g1["init"] == "exact")]
    for name in ["DDPM", "NCSN", "VP-SDE", "PF-ODE Euler", "PF-ODE Heun", "FM Euler", "FM Heun"]:
        s = _oracle_summary(ex, name, "w1_ref")
        axes[0].errorbar(s["nfe"], s["mean"], s["std"], marker="o", ms=3, capsize=2, color=COLORS[name], label=name)
        s = _oracle_summary(ex, name, "ks_ref")
        axes[1].errorbar(s["nfe"], s["mean"], s["std"], marker="o", ms=3, capsize=2, color=COLORS[name], label=name)
        s = _oracle_summary(ex, name, "var_bias_ref")
        axes[2].errorbar(s["nfe"], s["mean"], s["std"], marker="o", ms=3, capsize=2, color=COLORS[name], label=name)
    d = ex[ex["sampler"] == "DDPM exact"].groupby("transitions")
    for ax, col in zip(axes, ["w1_ref", "ks_ref", "var_bias_ref"]):
        st = d[col].agg(["mean", "std"]).reset_index()
        ax.errorbar(st["transitions"], st["mean"], st["std"], color="k", ls=":", marker="s", ms=3, capsize=2,
                    label="DDPM exact mixture (x-axis = transitions)")
    _iid_band(axes[0], iid, "w1")
    _iid_band(axes[1], iid, "ks")
    v = iid.loc[iid["law"] == "p_data", "var_bias"]
    axes[2].axhspan(v.mean() - v.std(), v.mean() + v.std(), color="0.85", zorder=0)
    axes[2].axhline(0, color="0.5", lw=0.8)
    for ax, t in zip(axes, ["$W_1$ to ideal raw endpoint", "KS to ideal raw endpoint",
                            "variance bias vs ideal endpoint (signed)"]):
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        ax.set_xlabel("NFE per sample")
        ax.set_title(t)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].set_yscale("symlog", linthresh=0.01)
    axes[0].legend(fontsize=6.5, ncol=1, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "G1_oracle_curves.pdf")
    plt.close(fig)


def fig_i_densities(samples):
    bins = np.linspace(-7, 7, 141)
    xs = np.linspace(-7, 7, 701)
    iid = P_DATA.sample(20_000, np.random.default_rng(np.random.SeedSequence([3, 9, 0, 0, 0])))
    fig, axes = plt.subplots(3, 5, figsize=(14, 7.4), sharex=True)
    worst = 0.0
    for k, name in enumerate(PRIMARY):
        xl, xo = samples[f"{name}|learned"], samples[f"{name}|oracle"]
        ax = axes[0, k]
        ax.hist(xl, bins=bins, density=True, color=COLORS[name], alpha=0.45, label="learned")
        ax.hist(xo, bins=bins, density=True, histtype="step", color="k", lw=0.7, label="oracle field")
        ax.plot(xs, P_DATA.pdf(xs), color="C3" if name != "PF-ODE Euler" else "C1", lw=1.2, label="$p_{data}$")
        ax.set_title(f"{name}, N=1000")
        ax.set_ylim(0, 0.30)
        ax = axes[1, k]
        for x, lab, c, ls in ((xl, "learned", COLORS[name], "-"), (xo, "oracle field", "k", "--"),
                              (iid, "iid sample", "0.6", ":")):
            xsrt = np.sort(x)
            ax.step(xsrt, np.arange(1, x.size + 1) / x.size, where="post", color=c, ls=ls, lw=0.9, label=lab)
        ax.plot(xs, P_DATA.cdf(xs), color="C3" if name != "PF-ODE Euler" else "C1", lw=1.2, label="$F_{data}$")
        ax.set_ylim(-0.02, 1.02)
        ax = axes[2, k]
        for x, lab, c, ls in ((xl, "learned", COLORS[name], "-"), (xo, "oracle field", "k", "--"),
                              (iid, "iid sample", "0.6", ":")):
            xsrt = np.sort(x)
            diff = np.arange(1, x.size + 1) / x.size - P_DATA.cdf(xsrt)
            worst = max(worst, np.abs(diff).max())
            ax.step(xsrt, diff, where="post", color=c, ls=ls, lw=0.9, label=lab)
        ax.set_xlabel("$x$")
        if k == 0:
            axes[0, 0].set_ylabel("density (bin width 0.1)")
            axes[1, 0].set_ylabel("CDF")
            ax.set_ylabel("$\\hat F_n-F_{data}$")
    for ax in axes[2]:
        ax.set_ylim(-1.1 * worst, 1.1 * worst)
    axes[0, 0].legend(fontsize=6.5)
    axes[1, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "G3_i_densities.pdf")
    plt.close(fig)


def fig_ii_nfe(g2, iid):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for name in PRIMARY:
        for ax, col in zip(axes[:2], ["w1", "ks"]):
            s = _learned_summary(g2, name, col)
            ax.errorbar(s["nfe"], s["mean"], s["std"], color=COLORS[name], marker="o", ms=3, capsize=2)
            o = _oracle_summary(g2, name, col)
            ax.plot(o["nfe"], o["mean"], color=COLORS[name], ls="--", lw=0.9)
    for name in ["PF-ODE Euler", "PF-ODE Heun", "FM Euler", "FM Heun"]:
        s = _learned_summary(g2, name, "w1")
        axes[2].errorbar(s["nfe"], s["mean"], s["std"], color=COLORS[name], marker="o", ms=3, capsize=2)
        o = _oracle_summary(g2, name, "w1")
        axes[2].plot(o["nfe"], o["mean"], color=COLORS[name], ls="--", lw=0.9)
    for ax, col, t in zip(axes, ["w1", "ks", "w1"], ["$W_1$ to $p_{data}$ (raw output)", "KS to $p_{data}$",
                                                    "Euler vs Heun at matched NFE ($W_1$)"]):
        _iid_band(ax, iid, col)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        ax.set_xlabel("NFE per sample")
        ax.set_title(t)
    style = [Line2D([], [], color="k", marker="o", ms=3, label="learned (mean $\\pm$ sd, 3 models)"),
             Line2D([], [], color="k", ls="--", label="oracle field, same init/seeds"),
             Line2D([], [], color="0.5", lw=6, alpha=0.4, label="iid baseline (mean $\\pm$ sd)")]
    axes[0].legend(handles=[Line2D([], [], color=COLORS[n], lw=2, label=n) for n in PRIMARY] + style,
                   fontsize=6, loc="upper right", ncol=2)
    axes[2].legend(handles=[Line2D([], [], color=COLORS[n], lw=2, label=n) for n in
                            ["PF-ODE Euler", "PF-ODE Heun", "FM Euler", "FM Heun"]] + style[:2],
                   fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGURES / "G3_ii_nfe.pdf")
    plt.close(fig)


def fig_iii_fields(models):
    xs = np.linspace(-6, 6, 601)
    spec = [
        ("DDPM score $-\\epsilon(x,t)/b(t)$", "ddpm", [0.9, 0.5, 0.02], score_vp, "t",
         lambda c: law_vp(c)),
        ("NCSN score $s^{VE}_\\sigma(x)$", "ncsn", [SIGMAS[0], SIGMAS[12], SIGMAS[-1]], score_ve, "\\sigma",
         lambda c: law_ve(c)),
        ("VP score $s^{VP}_t(x)$", "vp", [0.9, 0.5, 0.02], score_vp, "t", lambda c: law_vp(c)),
        ("FM velocity $u(x,r)$", "fm", [0.1, 0.5, 0.9], u_star, "r", lambda c: law_fm(c)),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(12, 11))
    for i, (title, kind, conds, exact, sym, law) in enumerate(spec):
        for j, c in enumerate(conds):
            ax = axes[i, j]
            ex = exact(xs, c)
            ax.plot(xs, ex, "k--", lw=1.4, label="exact", zorder=3)
            for s in (0, 1, 2):
                pred = models[kind, s](xs, c)
                if kind == "ddpm":       # convert the learned noise predictor to a score
                    pred = -pred / b_vp(c)
                ax.plot(xs, pred, lw=0.9, alpha=0.85, label=f"learned seed {s}")
            lo, hi = np.min(ex), np.max(ex)
            pad = 0.15 * (hi - lo + 1e-9)
            ax.set_ylim(lo - pad, hi + pad)
            ax2 = ax.twinx()
            ax2.fill_between(xs, law(c).pdf(xs), color="0.8", alpha=0.5, zorder=0)
            ax2.set_yticks([])
            ax2.set_ylim(0, 3.5 * law(c).pdf(xs).max())
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            stage = ["early", "middle", "late"][j]
            ax.set_title(f"{title}, {stage}: ${sym}={c:.3g}$", fontsize=8.5)
            if i == 3:
                ax.set_xlabel("$x$")
    axes[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "G3_iii_fields.pdf")
    plt.close(fig)


def _density_image(ax, prog_grid, law_of_prog, ylim, n_y=300):
    ys = np.linspace(ylim[0], ylim[1], n_y)
    img = np.stack([law_of_prog(p).pdf(ys) for p in prog_grid], axis=1)
    img = img / img.max(axis=0, keepdims=True)
    ax.imshow(img, origin="lower", aspect="auto", extent=[0, 1, ylim[0], ylim[1]], cmap="Greys", alpha=0.6)


def fig_iv_trajectories(models, gamma):
    n, keep = 4000, 8
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2))
    grid = np.linspace(0, 1, 201)
    vp_law = lambda p: law_vp(1 - p * (1 - DELTA))
    ncsn_law = lambda p: law_ve(SIGMAS[min(int(p * len(SIGMAS)), len(SIGMAS) - 1)])
    panels = [
        ("DDPM (stochastic)", lambda rng: ddpm_gaussian(eps_star, P_ONE.sample(n, rng), rng, K=1000, keep=keep), vp_law, (-6, 6)),
        ("NCSN Langevin (stochastic)", lambda rng: annealed_langevin(score_ve, Q_SIGMA1.sample(n, rng), rng, M=40, gamma=gamma, keep=keep), ncsn_law, (-14, 14)),
        ("VP reverse SDE (stochastic)", lambda rng: vp_reverse_sde(score_vp, P_ONE.sample(n, rng), rng, 1000, keep=keep), vp_law, (-6, 6)),
        ("VP PF-ODE (deterministic)", lambda rng: vp_pf_ode(score_vp, P_ONE.sample(n, rng), 1000, keep=keep), vp_law, (-6, 6)),
        ("FM ODE (deterministic)", lambda rng: fm_ode(u_star, rng.standard_normal(n), 1000, keep=keep), lambda p: law_fm(p), (-6, 6)),
    ]
    for k, (title, runner, law, ylim) in enumerate(panels):
        ax = axes[0, k]
        _density_image(ax, grid, law, ylim)
        run = runner(np.random.default_rng(np.random.SeedSequence([6, k])))
        for i in range(keep):
            ax.plot(run.progress, run.traj[:, i], lw=0.6)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("progress: noise $\\rightarrow$ data")
        ax.annotate("", xy=(0.95, ylim[0] + 0.06 * (ylim[1] - ylim[0])), xytext=(0.05, ylim[0] + 0.06 * (ylim[1] - ylim[0])),
                    arrowprops=dict(arrowstyle="->", color="C3"))
    axes[0, 0].set_ylabel("$x$ (oracle fields, exact init, N=1000)")
    # intermediate densities of the learned samplers (seed 0, practical init) at mid progress
    xs = np.linspace(-6, 6, 400)
    bins = np.linspace(-6, 6, 97)
    mid = [("DDPM", "ddpm", lambda f, rng: ddpm_gaussian(f, rng.standard_normal(n * 5), rng, K=1000, snap_js=(800, 500, 200)),
            lambda p: law_vp(1 - p)),
           ("NCSN", "ncsn", lambda f, rng: annealed_langevin(f, SIGMAS[0] * rng.standard_normal(n * 5), rng, M=40, gamma=gamma, snap_levels=(9, 15, 21)),
            lambda p: law_ve(SIGMAS[int(round(p * 25)) - 1])),
           ("VP-SDE", "vp", lambda f, rng: vp_reverse_sde(f, rng.standard_normal(n * 5), rng, 1000, snap_steps=(200, 500, 800)),
            lambda p: law_vp(1 - p * (1 - DELTA))),
           ("PF-ODE Euler", "vp", lambda f, rng: vp_pf_ode(f, rng.standard_normal(n * 5), 1000, snap_steps=(200, 500, 800)),
            lambda p: law_vp(1 - p * (1 - DELTA))),
           ("FM Euler", "fm", lambda f, rng: fm_ode(f, rng.standard_normal(n * 5), 1000, snap_steps=(200, 500, 800)),
            lambda p: law_fm(p))]
    for k, (name, kind, runner, law) in enumerate(mid):
        ax = axes[1, k]
        run = runner(models[kind, 0], np.random.default_rng(np.random.SeedSequence([7, k])))
        for (p, xsnap), c in zip(sorted(run.snaps.items()), ["C0", "C2", "C3"]):
            ax.hist(xsnap, bins=bins, density=True, histtype="step", color=c, lw=1.0)
            ax.plot(xs, law(p).pdf(xs), color=c, ls="--", lw=0.9, label=f"progress {p:.2f}")
        ax.set_title(f"{name}: learned (hist) vs exact (dashed)", fontsize=8.5)
        ax.set_xlabel("$x$")
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "G3_iv_trajectories.pdf")
    plt.close(fig)


def fig_g4(ddpm_var, ncsn_mix, ncsn_lev):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    styles = {"tilde": ("$\\tilde\\beta_j$ (default)", "C0"), "beta": ("$\\beta_j$", "C1"),
              "moment": ("moment-matched", "C2")}
    for v, (lab, c) in styles.items():
        d = ddpm_var[(ddpm_var["variance"] == v) & (ddpm_var["field"] == "oracle")].groupby("N")
        s = d["w1"].agg(["mean", "std"]).reset_index()
        axes[0].errorbar(s["N"], s["mean"], s["std"], color=c, marker="o", ms=3, capsize=2, label=f"{lab}, oracle")
        s = d["var_bias"].agg(["mean", "std"]).reset_index()
        axes[1].errorbar(s["N"], s["mean"], s["std"], color=c, marker="o", ms=3, capsize=2, label=f"{lab}, oracle")
        d = ddpm_var[(ddpm_var["variance"] == v) & (ddpm_var["field"] == "learned")].groupby("N")
        s = d["w1"].agg(["mean", "std"]).reset_index()
        axes[0].errorbar(s["N"], s["mean"], s["std"], color=c, ls="--", marker="^", ms=3, capsize=2, label=f"{lab}, learned")
        s = d["var_bias"].agg(["mean", "std"]).reset_index()
        axes[1].errorbar(s["N"], s["mean"], s["std"], color=c, ls="--", marker="^", ms=3, capsize=2, label=f"{lab}, learned")
    axes[1].axhline(0, color="0.5", lw=0.8)
    for ax, t in zip(axes[:2], ["DDPM: $W_1$ to $p_{data}$", "DDPM: signed variance bias"]):
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        ax.set_xlabel("K = NFE")
        ax.set_title(t)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=6)
    for arm, c, xcol, xlab in (("fixed h", "C3", "M", "M (steps per level), $\\gamma=0.1$ fixed"),
                               ("fixed Mh", "C4", "gamma", "$\\gamma$ ($M\\gamma=4$ fixed)")):
        d = ncsn_mix[ncsn_mix["arm"] == arm].groupby(xcol)["w1_ref"].agg(["mean", "std"]).reset_index()
        ax = axes[2] if arm == "fixed h" else axes[3]
        ax.errorbar(d[xcol], d["mean"], d["std"], color=c, marker="o", ms=3, capsize=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if xcol == "gamma":
            ax.set_xticks(d[xcol], [f"{g:g}" for g in d[xcol]])
            ax.minorticks_off()
        ax.set_xlabel(xlab)
        ax.set_title(f"NCSN ({arm}): $W_1$ to $q_{{\\sigma_L}}$")
    fig.tight_layout()
    fig.savefig(FIGURES / "G4_ablations.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 3.5))
    for (arm, g, M), d in ncsn_lev.groupby(["arm", "gamma", "M"]):
        if (arm, M) in {("fixed h", 4), ("fixed h", 40), ("fixed h", 400), ("fixed Mh", 320)}:
            ax.plot(d["sigma"], d["chain_var"] / d["exact_var"] - 1, marker=".",
                    label=f"{arm}: $\\gamma$={g:g}, M={M}")
    sig = np.asarray(SIGMAS)
    hv = 0.1 * sig**2 / np.array([law_ve(s).var for s in sig])
    ax.plot(sig, 1 / (1 - hv / 2) - 1, "k--", lw=0.9, label="Gaussian-proxy ULA inflation, $\\gamma=0.1$")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.invert_xaxis()
    ax.set_xlabel("noise level $\\sigma_\\ell$ (annealing goes left $\\rightarrow$ right)")
    ax.set_ylabel("chain var / Var$(q_{\\sigma_\\ell}) - 1$")
    ax.set_title("NCSN: relative variance excess at the end of each level (oracle score)")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "G4_ncsn_levels.pdf")
    plt.close(fig)


def main():
    torch.set_num_threads(16)
    import json
    gamma = json.load(open(RESULTS / "repro.json"))["selected_gamma"]
    g1 = pd.read_csv(RESULTS / "G1_oracle.csv")
    g2 = pd.read_csv(RESULTS / "G2_samplers.csv")
    iid = pd.read_csv(RESULTS / "G3_iid_baseline.csv")
    samples = dict(np.load(RESULTS / "samples_N1000.npz"))
    models = load_models()
    fig_g1(g1, iid)
    fig_i_densities(samples)
    fig_ii_nfe(g2, iid)
    fig_iii_fields(models)
    fig_iv_trajectories(models, gamma)
    fig_g4(pd.read_csv(RESULTS / "G4_ddpm_variance.csv"), pd.read_csv(RESULTS / "G4_ncsn_mixing.csv"),
           pd.read_csv(RESULTS / "G4_ncsn_levels.csv"))
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
