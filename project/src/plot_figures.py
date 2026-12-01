"""Render the four paper figures from frozen CPU replay results."""
import argparse
import csv
import json
import os
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PHASE = RESULTS / "phase4"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
import numpy as np
from scipy.stats import binom
from solver_dp import DELAYS, query_value

INK, MUTED, GRID = "#1c2b37", "#455c68", "#d9e1e4"
BLUE, RUST, TEAL, LAV = "#006799", "#b34919", "#137f74", "#855e9c"
GAIN = LinearSegmentedColormap.from_list("gain", ["#ab401c", "#f7f6ed", "#0b688e"])
MODELS = ["Qwen", "Llama", "Gemma", "Phi", "Mistral"]
TASKS = [
    ("MMLU-Pro", "mmlu1000", "deadline_budget.csv", "200 test questions", "ms", 1),
    ("GSM8K", "gsm500", "oof_deadline_budget.csv", "500 out-of-fold questions", "s", 1000),
]
# Every method uses its own marker as well as a distinct line or color.
STYLES = {
    "fqi": ("FQI", BLUE, "o", "-"),
    "single_large": ("32B", RUST, "D", "-"),
    "best_single_small": ("Best single small", "#172d32", "s", "--"),
    "accuracy_only_greedy": ("Accuracy greedy", TEAL, "^", (0, (4, 2))),
    "fixed_threshold_cascade": ("Fixed cascade", LAV, "v", (0, (2, 2))),
    "serial_majority": ("Serial vote", "#937231", "P", (0, (6, 2, 1, 2))),
    "ideal_parallel_majority": ("Ideal parallel vote", "#617889", "X", ":"),
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_table(task):
    return read_csv(RESULTS / task[1] / task[2])


def init_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Lato", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 10.4, "axes.titleweight": "semibold",
        "axes.labelsize": 8, "xtick.labelsize": 7.1, "ytick.labelsize": 7.1,
        "legend.fontsize": 7.2, "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#81919a", "axes.linewidth": .65, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "savefig.facecolor": "white", "figure.facecolor": "white", "axes.unicode_minus": True,
    })


def panels(narrow, narrow_height, bottom=.22):
    fig, axs = plt.subplots(2, 1, figsize=(3.55, narrow_height)) if narrow else plt.subplots(1, 2, figsize=(8.4, 4.725))
    if narrow:
        fig.subplots_adjust(left=.16, right=.97, top=.93, bottom=bottom, hspace=.61)
    else:
        fig.subplots_adjust(left=.078, right=.976, top=.86, bottom=bottom, wspace=.30)
    return fig, axs


def heading(ax, title, detail):
    ax.set_title(title, loc="left", pad=18)
    ax.text(0, 1.018, detail, va="bottom", color=MUTED, fontsize=7.3, transform=ax.transAxes)


def label_d(d, unit):
    return f"{d:.0f}" if unit == "ms" else f"{d:.1f}"


def grid_loc(value, deadlines):
    # The heatmap compares discrete settings in equal-width columns. Interpolate
    # in log deadline between the two adjacent measured centers, in the same units.
    deadlines = np.asarray(deadlines, dtype=float)
    if not deadlines[0] <= value <= deadlines[-1] or np.any(np.diff(deadlines) <= 0):
        raise ValueError(f"Cannot locate theory boundary {value} within {deadlines}")
    return float(np.interp(np.log(value), np.log(deadlines), np.arange(len(deadlines))))


def phase_diagram(narrow):
    fig, axes = panels(narrow, 6.55, bottom=.255 if narrow else .345)
    if narrow:
        fig.subplots_adjust(left=.14, right=.985, hspace=.62)
    else:
        fig.subplots_adjust(left=.071, right=.978, wspace=.27)
    theory = json.loads((PHASE / "theory.json").read_text())
    norm = plt.Normalize(-60, 60, clip=True)
    cmap = GAIN.copy()
    cmap.set_bad("#f2f3f3")
    for ax, task in zip(axes, TASKS):
        name, folder, _, sample, unit, divisor = task
        rows = [r for r in load_table(task) if r["method"] == "fqi"]
        deadlines = sorted({float(r["deadline_ms"]) for r in rows})
        budgets = sorted({int(r["budget_bytes"]) for r in rows})
        colors = np.full((len(budgets), len(deadlines)), np.nan)
        over_budget = np.zeros(colors.shape, dtype=bool)
        for row in rows:
            i = budgets.index(int(row["budget_bytes"]))
            j = deadlines.index(float(row["deadline_ms"]))
            if row["feasibility"] == "both":
                colors[i, j] = float(row["delta_accuracy"]) * 100
            elif row["feasibility"] in ("method_only", "neither"):
                over_budget[i, j] = True
            else:
                raise ValueError(f"Unrepresented feasibility status: {row['feasibility']}")
        ax.imshow(colors, origin="lower", aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_xticks(range(len(deadlines)), [label_d(d/divisor, unit) for d in deadlines])
        ax.set_yticks(range(len(budgets)), [f"{((10*b + 512)//1024)/10:.1f}" for b in budgets])
        ax.set_xticks(np.arange(len(deadlines)-1)+.5, minor=True)
        ax.set_yticks(np.arange(len(budgets)-1)+.5, minor=True)
        ax.grid(which="minor", color="white", lw=.58)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel(f"Tested deadline ({unit})")
        ax.set_ylabel("Mean budget (KiB / question)")

        reference = theory["datasets"][folder]
        crossing = reference["last_network_to_large"]["new_lead_ms"]
        xpos = grid_loc(crossing, deadlines)
        eligible = [b >= reference["both_feasible_mean_budget_bytes"] for b in budgets]
        first = eligible.index(True)
        ax.plot([xpos, xpos], [first-.5, len(budgets)-.5], color=INK, lw=1.3,
                ls=(0, (2.7, 1.6)), dash_capstyle="butt", zorder=4)
        ax.plot(xpos, len(budgets)-.5, marker="v", mfc=INK, mec="white",
                mew=.45, ms=5, clip_on=False, zorder=5)
        heading(ax, name, f"{sample}  ·  training crossover {crossing/divisor:.1f} {unit}")

        # Move just the text in the intersected cell. Measure its type width
        # at this panel's physical size, keeping a gutter on both sides.
        renderer = fig.canvas.get_renderer()
        cell_px = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
        point = fig.dpi / 72 / cell_px
        gutter, edge_pad = 2.4 * point, .6 * point
        for i, j in np.ndindex(colors.shape):
            if over_budget[i, j]:
                ax.add_patch(Rectangle((j-.5,i-.5), 1, 1, facecolor="none", edgecolor="#aeb8bd",
                                       hatch="///", linewidth=0))
                continue
            value = colors[i, j]
            if not np.isfinite(value):
                raise ValueError(f"Missing result for {name}, {budgets[i]}, {deadlines[j]}")
            red, green, blue = cmap(norm(value))[:3]
            linear = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in (red, green, blue)]
            luminance = np.dot(linear, [.2126, .7152, .0722])
            label = ax.text(j, i, f"{value:+.1f}".replace("-", "−"), ha="center", va="center",
                            fontsize=6.6 if narrow else 7.2, color="white" if luminance < .22 else INK)
            if not eligible[i] or abs(j-xpos) >= .5:
                continue
            side = 1 if j >= xpos else -1
            room = abs((j+side*.5)-xpos) - gutter - edge_pad
            width = label.get_window_extent(renderer).width / cell_px
            if width > room:
                label.set_family(["Liberation Sans Narrow", "DejaVu Sans"])
                width = label.get_window_extent(renderer).width / cell_px
            if width > room:
                label.set_fontsize(label.get_fontsize() * room/width)
                width = label.get_window_extent(renderer).width / cell_px
            label.set_x(xpos + side*max(gutter + width/2, abs(j-xpos)))

    bar_ax = fig.add_axes([.18,.163,.67,.015] if narrow else [.35,.207,.31,.020])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax,
                      orientation="horizontal", ticks=[-60,-30,0,30,60], extend="both", extendfrac=.045)
    cb.outline.set_visible(False)
    cb.set_label("FQI − 32B on-time accuracy (pp, colors saturate at ±60)",
                 fontsize=6.8 if narrow else 7.7, labelpad=1.3)
    handles = [
        Patch(facecolor="#f2f3f3", edgecolor="#aeb8bd", hatch="///", label="32B exceeds budget"),
        Line2D([], [], color=INK, lw=1.3, ls="--", label="Static three-vote crossover"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.065 if narrow else .082),
               frameon=False, ncol=2, fontsize=6.5 if narrow else 7.5,
               handlelength=1.65, columnspacing=1.3)
    note = ("Dashes stop where the three-model vote and 32B no longer both fit the budget." +
            ("\n" if narrow else " ") +
            "The crossover uses log interpolation between tested deadlines.")
    fig.text(.50, .017 if narrow else .033, note, ha="center", va="bottom", color=MUTED,
             fontsize=6.45 if narrow else 7.1, linespacing=1.35)
    return fig


def threshold_segments(model, fits, training_grid):
    """Summarize unbounded thresholds over time supported by at least two fitted folds."""
    curves = []
    for fit in fits:
        if fit["first_model"] != model or int(fit["train_states"]) == 0:
            continue
        support = training_grid.get((model, fit["fold"]), [])
        if not support or float(fit["confidence_slope"]) <= 0:
            continue
        curves.append((min(support), max(support), fit))
    if not curves:
        return
    times = np.unique(np.r_[np.linspace(0, 46, 461), [v for low, high, _ in curves for v in (low, high)]])
    supported = np.array([(times >= low) & (times <= high) for low, high, _ in curves])
    # A change in contributing folds can cause a jump. Connect points only within one fold set.
    breaks = np.flatnonzero(np.any(np.diff(supported, axis=1), axis=0)) + 1
    for chunk in np.split(np.arange(len(times)), breaks):
        active = np.flatnonzero(supported[:, chunk[0]])
        if len(active) < 2 or len(chunk) < 2:
            continue
        tau = times[chunk]
        bounds = []
        for index in active:
            fit = curves[index][2]
            time_z = (np.log1p(tau) - float(fit["log_time_center"])) / float(fit["log_time_scale"])
            confidence_z = -(float(fit["intercept"]) + float(fit["log_time_slope"]) * time_z) / float(fit["confidence_slope"])
            bounds.append(float(fit["confidence_center"]) + float(fit["confidence_scale"]) * confidence_z)
        yield tau, np.percentile(bounds, [25, 50, 75], axis=0)


def policy_map(narrow):
    fig = plt.figure(figsize=(3.55, 7.45) if narrow else (8.4, 4.725))
    if narrow:
        outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.4], left=.18, right=.97, top=.896, bottom=.207, hspace=.78)
    else:
        outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.4], left=.084, right=.978, top=.80, bottom=.24, wspace=.40)
    theory_box, real_box = (slot.get_position(fig) for slot in outer)
    left = fig.add_subplot(outer[0])
    qspec = json.loads((PHASE / "theory.json").read_text())["theorem1"]
    q, cost = qspec["expert_q"], qspec["query_penalty"]
    edges = np.array([0, *[t for t, _ in DELAYS], 125])
    threshold = np.array([q * sum(float(p) for d, p in DELAYS if d <= t) - cost for t in edges])
    beliefs = np.unique(np.r_[.5, threshold[(threshold > .5) & (threshold < 1)], 1.])
    for lower, upper in zip(beliefs[:-1], beliefs[1:]):
        b = (lower + upper) / 2
        for lo, hi in zip(edges[:-1], edges[1:]):
            if query_value(float(b), q, lo, cost) > b + 1e-12:
                left.add_patch(Rectangle((lo, lower), hi-lo, upper-lower, facecolor="#add2e0", edgecolor="none"))
    left.set_facecolor("#edf1f2")
    left.step(edges, threshold, where="post", lw=1.9, color=BLUE, label="Analytic threshold")
    left.set(xlim=(0,125), ylim=(.5,1), xticks=[0,25,60,100,125], yticks=[.5,.6,.7,.8,.9,1],
             xlabel="Remaining time (ms)", ylabel="MAP confidence")
    left.text(14, .84, "Stop", weight="semibold", color="#526873")
    left.text(78, .60, "Query", weight="semibold", color="#19536b")
    left.legend(loc="upper left", bbox_to_anchor=(.015,1), frameon=False, fontsize=7)

    pts = read_csv(PHASE / "threshold_oof.csv")
    fits = read_csv(PHASE / "threshold_coefficients.csv")
    training_grid = {}
    for r in read_csv(PHASE / "threshold_grid.csv"):
        if r["in_training_rectangle"] == "True":
            training_grid.setdefault((r["first_model"],r["fold"]), set()).add(float(r["remaining_ms"])/1000)
    metrics = json.loads((PHASE / "threshold_summary.json").read_text())["summary"]
    grid = outer[1].subgridspec(2, 2, wspace=.16, hspace=.38)
    for i, model in enumerate(["llama", "gemma", "qwen", "phi"]):
        ax = fig.add_subplot(grid[i])
        subset = [r for r in pts if r["first_model"] == model]
        domain = Rectangle((-.7,0), 46.7, 1, transform=ax.transData)
        for tau, (lower, median, upper) in threshold_segments(model, fits, training_grid):
            band = ax.fill_between(tau, lower, upper, color="#a7c7db", alpha=.50, lw=0, zorder=1)
            line, = ax.plot(tau, median, color=BLUE, lw=1.35, zorder=4, solid_capstyle="butt")
            # Crop the drawing after taking quantiles, keeping out-of-range folds in the summaries.
            band.set_clip_path(domain)
            line.set_clip_path(domain)
        for action, marker, color, size, alpha in (("STOP","o","#465f71",4,.34),("QUERY","^",RUST,6,.43)):
            chosen = [r for r in subset if r["action"] == action]
            ax.scatter([float(r["remaining_ms"])/1000 for r in chosen], [float(r["confidence"]) for r in chosen],
                       s=size, marker=marker, color=color, alpha=alpha, linewidths=0, zorder=2)
        ax.set_title(f"{model.capitalize()}  ·  n = {len(subset):,}", loc="left", pad=3.5, fontsize=7.7)
        ax.set(xlim=(-.7,46), ylim=(-.06,1.05), xticks=[0,20,40], yticks=[0,.5,1])
        ax.tick_params(labelleft=i % 2 == 0, labelbottom=i >= 2, labelsize=6.6, pad=1.9)
        ax.axhline(0, color="#9baab0", lw=.45, ls=":", zorder=0)
        ax.axhline(.5, color=GRID, lw=.4, zorder=0)
        if i == 0:
            ax.text(44.5, .046, "y = 0: unparseable", va="bottom", ha="right", color=MUTED, fontsize=6.2)
    for box, title, detail in (
            (theory_box, "Exact binary DP", f"One expert (illustrative)  ·  q = {q:.2f}  ·  cost = {cost:.2f}"),
            (real_box, "GSM8K first-hop decisions", f"{len(pts):,} timely states  ·  {metrics['agreement']:.1%} proxy agreement")):
        fig.text(box.x0, box.y1 + (.057 if narrow else .097), title, va="bottom", fontsize=10.8, weight="semibold")
        fig.text(box.x0, box.y1 + (.033 if narrow else .058), detail, va="bottom", fontsize=7.2, color=MUTED)
    fig.text(real_box.x0 - (.126 if narrow else .051), (real_box.y0+real_box.y1)/2, "First-answer confidence",
             rotation=90, ha="center", va="center", fontsize=8)
    fig.text((real_box.x0+real_box.x1)/2, real_box.y0 - (.035 if narrow else .064),
             "Remaining time after first answer (s)", ha="center", va="top", fontsize=8)
    handles = [Line2D([],[],marker="o",ls="",color="#465f71",ms=4,label="Stop"),
               Line2D([],[],marker="^",ls="",color=RUST,ms=4.4,label="Query"),
               Line2D([],[],color=BLUE,lw=1.35,label="Fold median"),
               Patch(facecolor="#a7c7db",alpha=.50,edgecolor="none",label="Fold IQR")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .115 if narrow else .112), ncol=4,
               handlelength=1.35, columnspacing=.9 if narrow else 1.7, handletextpad=.4,
               frameon=False, fontsize=6.45 if narrow else 7.2)
    if narrow:
        footer = ("At least 2 of 5 folds need a fit and training-grid time support.\n"
                  "Out-of-range thresholds count in the median and IQR.\n"
                  "Only the confidence range [0, 1] is drawn.")
    else:
        footer = ("At least 2 of 5 folds need a fit and training-grid time support.   "
                  "Out-of-range thresholds count in the median and IQR before clipping to [0, 1].")
    fig.text(.5, .032 if narrow else .042, footer, ha="center", va="bottom", fontsize=6.55 if narrow else 7, color=MUTED,
             linespacing=1.33)
    return fig


def error_matrices():
    rows = read_csv(RESULTS / "mmlu1000/test_error_correlation.csv")
    names = [next(r["model"] for r in rows if model.lower() in r["model"].lower()) for model in MODELS]
    by_model = {r["model"]: r for r in rows}
    mmlu = np.array([[float(by_model[a][b]) for b in names] for a in names])
    pairs = {(r["first"], r["second"]): float(r["error_rho"]) for r in
             read_csv(RESULTS / "gsm500/pairwise_errors.csv") if r["scope"] == "all_oof_questions"}
    gsm = np.array([[pairs.get((a.lower(), b.lower()), np.nan) for b in MODELS] for a in MODELS])
    for matrix in (mmlu, gsm):
        np.fill_diagonal(matrix, np.nan)
        off_diagonal = matrix[~np.eye(len(MODELS), dtype=bool)]
        if not np.isfinite(off_diagonal).all() or off_diagonal.min() < 0 or off_diagonal.max() > .5:
            raise ValueError("An off-diagonal error correlation falls outside the common color scale")
    return mmlu, gsm


def efficiency():
    deadline, budget = 22069.862, 2624
    policies = ["single/phi", "accuracy_only_greedy", "fqi", "ideal_parallel_majority"]
    rows = {r["method"]: r for r in load_table(TASKS[1])
            if float(r["deadline_ms"]) == deadline and int(r["budget_bytes"]) == budget}
    points = [dict(calls=float(rows[m]["mean_queries"]), score=int(rows[m]["correct_on_time"]),
                   cost=float(rows[m]["mean_bytes"]), within=rows[m]["val_budget_ok"] == "True"
                   and rows[m]["test_budget_ok"] == "True") for m in policies]
    with (ROOT / "traces/gsm500/phi.jsonl").open() as stream:
        phi = {r["qid"]: r["is_correct"] and r["latency_ms"] <= deadline for r in map(json.loads, stream)}
    paired = [(r["qid"], r["correct"] == "True", phi[r["qid"]]) for r in
              read_csv(RESULTS / "gsm500/fqi_decisions.csv") if r["split"] != "main"
              and float(r["deadline_ms"]) == deadline and int(r["budget_bytes"]) == budget]
    if ({q for q, _, _ in paired} != set(phi) or len(paired) != len(phi)
            or sum(a for _, a, _ in paired) != points[2]["score"] or sum(phi.values()) != points[0]["score"]):
        raise ValueError("Missing or inconsistent paired FQI and Phi outcomes")
    pool = json.loads((RESULTS / "phase3_mmlu/decision.json").read_text())["primary"]
    paired_counts = [(sum(a and not b for _, a, b in paired), sum(b and not a for _, a, b in paired)),
                     (pool["pool_only_correct"], pool["phi_only_correct"])]
    return points, paired_counts


def complementarity(narrow):
    width, height = (3.55, 7.05) if narrow else (8.4, 4.725)
    fig = plt.figure(figsize=(width, height))

    def panel(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    def caption(x, y, label, size=8, **style):
        fig.text(x / width, y / height, label, fontsize=size, va="center", **style)

    hmx = [.43, 1.99] if narrow else [.49, 2.37]
    matrix_y, side = (4.94, 1.36) if narrow else (1.78, 1.63)
    caption(.11 if narrow else .20, 6.83 if narrow else 4.37, "Cross-family error correlation", 10.5, weight="semibold")
    caption(.11 if narrow else .20, 6.62 if narrow else 4.14,
            "Errors are coded 1 for wrong answers and 0 for correct answers.", 7.1 if narrow else 7.7, color=MUTED)
    cmap = LinearSegmentedColormap.from_list("error_pairs", ["#edf4f4", "#a3cbd3", "#003548"])
    cmap.set_bad("#d9dddf")
    norm = plt.Normalize(0, .5)
    for i, (matrix, title, n) in enumerate(zip(error_matrices(), ["MMLU-Pro", "GSM8K"], [200, 500])):
        ax = panel(hmx[i], matrix_y, side, side)
        ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_xticks(range(5), MODELS, rotation=43, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(5), MODELS if i == 0 else [""] * 5)
        ax.tick_params(length=0, pad=2.4, labelsize=6.8 if narrow else 7.4)
        ax.set_xticks(np.arange(4) + .5, minor=True)
        ax.set_yticks(np.arange(4) + .5, minor=True)
        ax.grid(which="minor", color="white", lw=.60)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        caption(hmx[i], matrix_y + side + .16, title, 8.6 if narrow else 9, weight="bold")
        caption(hmx[i] + side, matrix_y + side + .16, f"n = {n}", 7.2, color=MUTED, ha="right")
        for diagonal in range(len(MODELS)):
            ax.text(diagonal, diagonal, "1.00", ha="center", va="center", fontsize=6.5 if narrow else 7.2,
                    color="#59656b")
        for row, col in zip(*np.nonzero(np.isfinite(matrix))):
            v = matrix[row, col]
            rgb = np.asarray(cmap(norm(v))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            luminance = linear @ [.2126, .7152, .0722]
            ax.text(col, row, f"{v:.2f}", ha="center", va="center", fontsize=6.9 if narrow else 8,
                    color="white" if luminance < .179 else "black")
    cb_axis = panel(.66 if narrow else .83, 4.30 if narrow else 1.00, 2.35 if narrow else 2.85, .085)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cb_axis,
                      ticks=np.linspace(0, .5, 6), orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=6.8, pad=2)
    cb.set_label("Pearson correlation of model errors", fontsize=7.4, labelpad=2)

    x_title, y_title = (.11, 3.76) if narrow else (4.32, 4.37)
    caption(x_title, y_title, "GSM8K query efficiency", 10.5, weight="semibold")
    caption(x_title, y_title - .23, "22.07 s deadline  ·  2,624 B per question  ·  500 out-of-fold questions",
            7.1 if narrow else 7.7, color=MUTED)
    plot_y, plot_h = (2.14, .99) if narrow else (2.49, 1.34)
    score_x, score_w, call_x, call_w = (.90, 1.37, 2.47, 1.02) if narrow else (5.32, 1.55, 7.08, 1.16)
    score = panel(score_x, plot_y, score_w, plot_h)
    calls = panel(call_x, plot_y, call_w, plot_h)
    points, corrections = efficiency()
    names = ["Single Phi", "Accuracy greedy", "FQI", "Ideal 5-way vote"]
    markers = ["s", "^", "o", "D"]
    for col, (ax, field, low, high, ticks, title) in enumerate(
            ((score, "score", 403, 431.5, [405, 415, 425], "Correct by deadline / 500"),
             (calls, "calls", 0, 7.2, [0, 2, 4, 6], "Mean calls / question"))):
        ax.set(xlim=(low, high), ylim=(-.45, 3.45), xticks=ticks)
        ax.set_yticks([3, 2, 1, 0], names if col == 0 else [""] * 4)
        ax.tick_params(axis="y", length=0, pad=3.3, labelsize=7.3 if narrow else 8)
        ax.tick_params(axis="x", length=2, pad=2, labelsize=6.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=7.7 if narrow else 8.4, pad=6, weight="semibold")
        for i, (p, marker) in enumerate(zip(points, markers)):
            y = 3 - i
            v = p[field]
            color = BLUE if i == 2 else RUST if not p["within"] else MUTED
            ax.plot([low, v], [y, y], color=color, ls="-" if p["within"] else "--", lw=1.0)
            ax.plot(v, y, marker=marker, ms=4.4, color=color, mfc=color if p["within"] else "white", mew=1)
            value = str(v) if field == "score" else f"{v:.2f}"
            ax.annotate(value, (v, y), xytext=(4.2, 0), textcoords="offset points", va="center",
                        color=color, fontsize=7.2 if narrow else 8.1, weight="bold" if i == 2 else "normal")
        if col == 0:
            ax.get_yticklabels()[2].set(color=BLUE, weight="bold")
            ax.get_yticklabels()[3].set_color(RUST)
    note = f"Five-way vote exceeds GSM8K budget ({points[3]['cost']:,.0f} B, dashed open diamond)."
    caption(x_title, 1.80 if narrow else 2.09, note, 7.0 if narrow else 7.5, color=RUST)

    pair_title = 1.46 if narrow else 1.64
    caption(x_title, pair_title, "Paired answer changes vs single Phi", 9.8 if narrow else 10.5, weight="semibold")
    caption(x_title, pair_title - .22, "Questions lost (−) or corrected (+) on the same instances", 7.1 if narrow else 7.7, color=MUTED)
    change = panel(1.18 if narrow else 5.60, .40 if narrow else .55, 2.18 if narrow else 2.38, .63)
    for y, (fixed, lost) in zip([1, 0], corrections):
        change.barh(y, -lost, height=.31, color=RUST)
        change.barh(y, fixed, height=.31, color=TEAL)
        change.annotate(f"−{lost}", (-lost, y), xytext=(-3.2, 0), textcoords="offset points", ha="right",
                        va="center", color=RUST, fontsize=8, weight="bold")
        change.annotate(f"+{fixed}", (fixed, y), xytext=(3.2, 0), textcoords="offset points",
                        va="center", color=TEAL, fontsize=8, weight="bold")
    change.axvline(0, color=INK, lw=.75)
    change.set(xlim=(-8.8, 18.4), ylim=(-.55, 1.55), xticks=[-5, 0, 5, 10, 15])
    change.set_yticks([1, 0], ["GSM8K FQI (500)", "MMLU-Pro pool (200)"])
    change.tick_params(axis="y", length=0, pad=4, labelsize=7.3 if narrow else 8)
    change.tick_params(axis="x", length=2, pad=2, labelsize=6.6)
    change.spines[["top", "right", "left"]].set_visible(False)
    return fig


def accuracy_ci(counts):
    # Exact percentiles of the empirical-bootstrap distribution of ONE rate.
    # Paired method differences use the original paired tables, not these intervals.
    pmf=np.array([1.])
    for k,n in counts:
        pmf=np.convolve(pmf, binom.pmf(np.arange(n+1),n,k/n))
    cdf=np.cumsum(pmf/pmf.sum())
    return np.searchsorted(cdf,[.025,.975])*100/sum(n for _,n in counts)


@cache
def deadline_statistics(task):
    rows = load_table(task)
    budget = max(int(r["budget_bytes"]) for r in rows)
    fold_counts = {}
    if task[1] == "gsm500":
        for row in read_csv(RESULTS / "gsm500/fold_deadline_budget.csv"):
            if int(row["budget_bytes"]) == budget:
                key = (float(row["deadline_ms"]), row["method"])
                fold_counts.setdefault(key, []).append((int(row["correct_on_time"]), int(row["n"])))
    scores = {}
    for row in rows:
        if row["method"] not in STYLES or int(row["budget_bytes"]) != budget:
            continue
        if row["feasibility"] != "both":
            raise ValueError("Wide-budget curve contains an infeasible setting")
        key = (float(row["deadline_ms"]), row["method"])
        if fold_counts:
            counts = fold_counts[key]
            if len(counts) != 5 or sum(k for k, _ in counts) != int(row["correct_on_time"]):
                raise ValueError("Fold count mismatch")
        else:
            counts = [(int(row["test_correct_on_time"]), int(row["test_n"]))]
        estimate = 100 * sum(k for k, _ in counts) / sum(n for _, n in counts)
        scores[key] = (estimate, *accuracy_ci(counts))
    return budget, sorted({d for d, _ in scores}), scores


def write_ci_appendix(folder):
    lines = ["# 图 4 附录 · 按时答对率与 95% 区间", "",
             "单元格为按时答对率和逐点 95% bootstrap 区间，单位为百分比。MMLU-Pro 对 200 道留出题重采样；"
             "GSM8K 在五个冻结的外层折内分别重采样 100 题，再汇总 500 题。区间使用各方法自身的观测正误，"
             "全错时经验重采样区间为 [0, 0]。", ""]
    for task in TASKS:
        name, _, _, _, unit, div = task
        budget, ds, scores = deadline_statistics(task)
        lines.extend([f"## {name} · 平均预算 {budget:,} 字节/题", ""])
        for start in range(0, len(ds), 4):
            deadlines = ds[start:start + 4]
            lines.append("| 方法 | " + " | ".join(f"{d/div:.2f} {unit}" for d in deadlines) + " |")
            lines.append("| --- |" + " ---: |" * len(deadlines))
            for method, (title, *_) in STYLES.items():
                values = ["{:.1f} [{:.1f}, {:.1f}]".format(*scores[d, method]) for d in deadlines]
                lines.append(f"| {title} | " + " | ".join(values) + " |")
            lines.append("")
    (folder / "fig4_ci_appendix.md").write_text("\n".join(lines), encoding="utf-8")


def deadline_curves(narrow):
    fig, axes = panels(narrow, 6.8, bottom=.18 if narrow else .27)
    for ax, task in zip(axes, TASKS):
        name, _, _, _, unit, div = task
        budget, ds, scores = deadline_statistics(task)
        xs = np.array(ds) / div
        delta = np.array([scores[d, "fqi"][0] - scores[d, "single_large"][0] for d in ds])
        changes = np.flatnonzero(delta[1:] * delta[:-1] < 0)
        if len(changes) != 1:
            raise ValueError(f"Unexpected observed sign changes for {name}")
        j = changes[0]
        ax.axvspan(xs[j], xs[j+1], color="#e6e5d8", alpha=.42, zorder=0)
        for method, (_, color, marker, ls) in reversed(STYLES.items()):
            y, low, high = np.array([scores[d, method] for d in ds]).T
            strong = method in ("fqi", "single_large")
            if strong:
                ax.fill_between(xs, low, high, color=color, alpha=.13, linewidth=0, zorder=1)
            ax.plot(xs, y, color=color, ls=ls, lw=1.65 if strong else .95, marker=marker,
                    ms=3.4 if strong else 3.1, mfc=color if strong else "white", mew=.7,
                    zorder=4 if strong else 2)
        ax.set_xscale("log")
        ticks=[20,50,100,200,400,800] if unit=="ms" else [2,5,10,22,45]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
        ax.set(xlim=(xs[0]/1.09,xs[-1]*1.10),ylim=(-2,101),yticks=range(0,101,20),
               xlabel=f"Deadline ({unit}, log scale)",ylabel="Correct by deadline (%)")
        ax.grid(axis="y",color=GRID,lw=.55,zorder=-1)
        ax.set_axisbelow(True)
        population = "200 test" if unit == "ms" else "500 OOF"
        heading(ax,name,f"{population}  ·  {budget:,} B  ·  switch {xs[j]:.2f}–{xs[j+1]:.2f} {unit}")
        if unit == "s":
            callouts = [(2039.267, (2.14, 80 if narrow else 74), "First-hop timeouts"),
                        (22069.862, (9.2, 97), "Collaboration gain")]
            for deadline, position, detail in callouts:
                ax.annotate(f"{deadline/1000:.2f} s\n{detail}",
                            xy=(deadline/1000, scores[deadline, "fqi"][0]), xytext=position,
                            ha="left", va="top", fontsize=6.6, color=INK, linespacing=1.05,
                            arrowprops={"arrowstyle":"->", "color":MUTED, "lw":.65,
                                        "shrinkA":2.5, "shrinkB":2.8}, zorder=6)
    items=[Line2D([],[],color=c,marker=m,ms=3.7,ls=s,lw=1.4,label=l) for l,c,m,s in STYLES.values()]
    items.append(Patch(facecolor="#e6e5d8",edgecolor="none",label="FQI / 32B reversal bracket"))
    fig.legend(handles=items,ncol=2 if narrow else 4,loc="lower center",bbox_to_anchor=(.51,.037 if narrow else .06),
               frameon=False,columnspacing=1.2,handlelength=1.8,fontsize=6.8 if narrow else 7.4)
    fig.text(.50,.013 if narrow else .028,"Bands show pointwise 95% bootstrap intervals for FQI and 32B.",
             ha="center",fontsize=6.8,color=MUTED)
    return fig


FIGURES={"fig1_phase_diagram":phase_diagram,"fig2_policy_map":policy_map,
         "fig3_complementarity":complementarity,"fig4_deadline_curves":deadline_curves}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=ROOT/"figures")
    cli.add_argument("--only",choices=FIGURES,nargs="+",default=list(FIGURES))
    args=cli.parse_args()
    init_style()
    for narrow in (False,True):
        folder=args.out/"single_column" if narrow else args.out
        folder.mkdir(parents=True,exist_ok=True)
        for name in args.only:
            fig=FIGURES[name](narrow)
            for ext in ("pdf","png"):
                fig.savefig(folder/f"{name}.{ext}",dpi=300)
            plt.close(fig)
    if "fig4_deadline_curves" in args.only:
        write_ci_appendix(args.out)


if __name__=="__main__":
    main()
