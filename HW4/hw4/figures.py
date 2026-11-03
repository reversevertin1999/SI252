"""Figure routines (matplotlib, PDF output)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import P_DATA

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "legend.fontsize": 7.5, "axes.titlesize": 9.5, "savefig.bbox": "tight"})

XS = np.linspace(-7.0, 7.0, 1401)


def plot_target(path):
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 2.7))
    axes[0].plot(XS, P_DATA.pdf(XS), color="C3")
    axes[0].set_title("density $p_{data}(x)$")
    axes[1].plot(XS, P_DATA.cdf(XS), color="C3")
    axes[1].axhline(1 - P_DATA.sf(0.0), color="gray", ls=":", lw=0.8)
    axes[1].set_title("CDF $F_{data}(x)$")
    axes[2].plot(XS, P_DATA.score(XS), color="C3")
    axes[2].plot(XS, -XS, color="gray", ls=":", lw=0.8, label="$-x$")
    axes[2].set_ylim(-5, 5)
    axes[2].legend(loc="upper right")
    axes[2].set_title("score $s_{data}(x)$")
    axes[3].plot(XS, P_DATA.resp_plus(XS), color="C3")
    axes[3].axvline(np.log(1.5) / 4, color="gray", ls=":", lw=0.8)
    axes[3].set_title("responsibility $R_+(x)$")
    for ax in axes:
        ax.set_xlabel("$x$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
