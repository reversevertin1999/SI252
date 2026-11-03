"""Figures for Part I (reads results/I1_*.csv written by hw4.partI).  Run: python -m hw4.figures_i"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import FIGURES, RESULTS
from .data import P_DATA
from .fields import law_fm, u_star
from .figures import plt
from .partG import load_models
from .partI import QuantileField
from .samplers import fm_ode

STYLE = {("oracle", "independent"): ("k", "--", "independent, oracle $u^*$"),
         ("oracle", "quantile"): ("C3", "--", "quantile, oracle $u_q$"),
         ("learned", "independent"): ("k", "-", "independent, learned"),
         ("learned", "quantile"): ("C3", "-", "quantile (oracle pairing), learned"),
         ("learned", "sorted"): ("C0", "-", "minibatch-sorted, learned")}


def fig_curves(curves, iid, cv):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    eul = curves[curves["method"] == "euler"]
    for (field, coupling), (c, ls, lab) in STYLE.items():
        d = eul[(eul["field"] == field) & (eul["coupling"] == coupling)]
        if field == "learned":
            per = d.groupby(["nfe", "model_seed"])[["w1", "ks"]].mean().reset_index()
            s = per.groupby("nfe")[["w1", "ks"]].agg(["mean", "std"])
        else:
            s = d.groupby("nfe")[["w1", "ks"]].agg(["mean", "std"])
        for ax, col in zip(axes[:2], ["w1", "ks"]):
            ax.errorbar(s.index, s[(col, "mean")], s[(col, "std")], color=c, ls=ls, marker="o", ms=3,
                        capsize=2, label=lab)
    for ax, col in zip(axes[:2], ["w1", "ks"]):
        v = iid.loc[iid["law"] == "p_data", col]
        ax.axhspan(v.mean() - v.std(), v.mean() + v.std(), color="0.85", zorder=0)
        ax.axhline(v.mean(), color="0.5", lw=0.8, label="iid baseline")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("NFE (Euler steps)")
    axes[0].set_title("$W_1$ to $p_{data}$")
    axes[1].set_title("KS to $p_{data}$")
    axes[0].legend(fontsize=6.3)
    axes[2].plot(cv["r"], cv["E_cond_var_independent"], color="k", label="independent pairing")
    axes[2].axhline(0, color="C3", label="quantile coupling (= 0)")
    axes[2].set_xlabel("$r$")
    axes[2].set_title("conditional-target variance $E[\\mathrm{Var}(D-Z\\mid V_r)]$")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "I1_curves.pdf")
    plt.close(fig)


def fig_paths(qf, models):
    z = np.array([-2.2, -1.5, -0.9, -0.4, 0.0, 0.25, 0.5, 0.9, 1.5, 2.2])
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    grid = np.linspace(0, 1, 201)
    ys = np.linspace(-6, 6, 300)
    img = np.stack([law_fm(p).pdf(ys) for p in grid], axis=1)
    img = img / img.max(axis=0, keepdims=True)
    fields = [("independent oracle $u^*$", u_star), ("quantile oracle $u_q$", qf),
              ("quantile, learned (seed 0)", models["quantile"]), ("minibatch-sorted, learned (seed 0)", models["sorted"])]
    for ax, (title, f) in zip(axes, fields):
        ax.imshow(img, origin="lower", aspect="auto", extent=[0, 1, -6, 6], cmap="Greys", alpha=0.5)
        run = fm_ode(f, z.copy(), 400, method="heun", keep=z.size)
        for i in range(z.size):
            ax.plot(run.progress, run.traj[:, i], lw=0.9)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("$r$ (noise $\\rightarrow$ data)")
        ax.set_ylim(-6, 6)
    axes[0].set_ylabel("$x_r$")
    fig.suptitle("Grey background in every panel: independent-coupling reference $\\rho_r$; "
                 "quantile/learned paths have different intermediate laws", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIGURES / "I1_paths.pdf")
    plt.close(fig)


def main():
    torch.set_num_threads(16)
    curves = pd.read_csv(RESULTS / "I1_nfe_curves.csv")
    iid = pd.read_csv(RESULTS / "G3_iid_baseline.csv")
    cv = pd.read_csv(RESULTS / "I1_conditional_variance.csv")
    fig_curves(curves, iid, cv)
    qf = QuantileField()
    models = {"quantile": load_models("", kinds=("fmq",))["fmq", 0],
              "sorted": load_models("", kinds=("fms",))["fms", 0]}
    fig_paths(qf, models)
    print("Part I figures written")


if __name__ == "__main__":
    main()
