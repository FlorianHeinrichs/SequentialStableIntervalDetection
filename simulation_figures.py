#
# simulation_figures.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-11-12; 2026-11-20 (null hypothesis shaded up to d_infty in every design,
#       scale of false certification rates adapts to rates above 6%)
# Author: Florian Heinrichs
#
# Figures for the simulation study:
#   fig_sim_designs.pdf   mean functions with one sample path (top) and signals
#                         with tolerance, first stable window and relevant
#                         change (bottom) for the five designs,
#   fig_sim_baseline.pdf  certification rates, false certification rates and
#                         delays in the baseline setting for all sample sizes.

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from results_tables import BASELINE, D_INF, DESIGNS, _select, tidy
from data import generate_data, mean_function, time_grid
from experiments import (SCENARIOS, _change_truth, _truth, load_results,
                         minimax_deviation)
from procedures import window_mean, window_size

INK, INK2, MUTED, HAIR, LIGHT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#b4b2ab"
BLUE, ORANGE, BAND = "#2a78d6", "#eb6834", "#b7d3f6"
RAMP = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")          # sample sizes, light to dark
STYLES = {"P1": "-", "P2": "--", "P1sim": ":", "P1rice": "-.", "P2spend": ":"}
TOLERANCE = {"lvl_vshape": 1.1, "lvl_settling": 0.2, "lvl_settle_change": 0.2,
             "drv_settling": 1.3, "drv_settle_change": 1.5}  # tolerances in the design plot
SIGNAL_LIMITS = {"lvl_vshape": (-3, 3), "drv_settling": (-5, 1)}
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.1, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def figure_designs(path: str, n: int = 1000, delta: float = 0.2, seed: int = 1):
    """
    Mean functions with one sample path (i.i.d. errors, constant standard
    deviation) and signals with the tolerance band, the first stable window
    [u_0 - delta, u_0] and, for the change designs, the relevant change.

    :param path: Output path.
    :param n: Number of observations of the sample path.
    :param delta: Minimal duration of stable intervals.
    :param seed: Random seed.
    """
    t = time_grid(n)
    fig, axes = plt.subplots(2, 5, figsize=(6.5, 3.1), sharex=True)

    for k, (mean, scenario) in enumerate(SCENARIOS.items()):
        top, bottom = axes[:, k]
        mu, d = mean_function(mean, t, delta)
        X = generate_data(mean, n, 1, delta, "iid", "0", scenario["std"], seed + k)[:, 0]
        Delta = TOLERANCE[mean]
        size = window_size(n, delta)
        M, u0 = _truth(mean, n, delta, Delta)
        start = int(np.argmax(M < Delta))

        top.plot(t, X, color=LIGHT, lw=0.4)
        top.plot(t, mu, color=INK, lw=0.9)
        bottom.axhspan(-Delta, Delta, color=HAIR, lw=0)
        bottom.axvspan((start + 1) / n, u0, color=BAND, lw=0)
        if mean in D_INF:
            for sign in (-1, 1):
                bottom.axhline(sign * D_INF[mean], color=MUTED, lw=0.6, ls=":")
        bottom.plot(t, d, color=INK, lw=0.9)

        change = scenario.get("change")
        if change:
            stability = {"index": np.array([start]), "size": size, "u_hat": np.array([u0])}
            v0 = _change_truth(mean, n, delta, stability, **change)[1][0]
            if change["case"] == "C2":
                b = window_mean(mu[:, None], np.array([start]), size)[0]
                for sign in (-1, 1):
                    top.plot([u0, 1], [b + sign * change["Delta_c"]] * 2, color=ORANGE,
                             lw=0.8, ls="--")
            else:
                for sign in (-1, 1):
                    bottom.axhline(sign * change["Delta_c"], color=ORANGE, lw=0.8, ls="--")
            for ax in (top, bottom):
                ax.axvline(v0, color=ORANGE, lw=0.8)

        top.set_title(DESIGNS[mean].replace(" and ", " + "), loc="left")
        bottom.set_ylim(*SIGNAL_LIMITS.get(mean, bottom.get_ylim()))
        bottom.set_xlabel("$t$")
        bottom.set_xticks([0, 0.5, 1])
    axes[0, 0].set_ylabel(r"$X_{i,n}$ and $\mu$")
    axes[1, 0].set_ylabel(r"signal $d$")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def figure_baseline(df, path: str, setting: dict = BASELINE, procedures: tuple = ("P1", "P2"),
                    alpha: float = 0.05, min_rate: float = 0.1):
    """
    Certification rates, false certification rates and average delays of
    correct certifications as functions of the tolerance, for all sample sizes
    (colors) and procedures (line styles). Tolerances under the null hypothesis
    are shaded. False certification rates share the scale up to 6%, unless they
    exceed it. Delays are shown if the certification rate is at least min_rate.

    :param df: Output of results_tables.tidy.
    :param path: Output path.
    :param setting: Setting, see results_tables.BASELINE.
    :param procedures: Procedures to include.
    :param alpha: Level, shown as reference line for false certifications.
    :param min_rate: Minimal certification rate for showing delays.
    """
    base = _select(df, setting)
    ns = sorted(base["n"].unique())
    fig, axes = plt.subplots(3, 5, figsize=(6.5, 4.6))
    tops = []

    for k, mean in enumerate(DESIGNS):
        sub = base[base["mean"] == mean]
        lo, hi = sub["Delta"].min() - 0.02, sub["Delta"].max() + 0.02
        d_inf = minimax_deviation(mean, setting["delta"])
        for row, ax in enumerate(axes[:, k]):
            if d_inf >= sub["Delta"].min():
                ax.axvspan(lo, d_inf, color=HAIR, lw=0)
            for n, color in zip(ns, RAMP[-len(ns):]):
                for p in procedures:
                    res = sub[(sub["n"] == n) & (sub["procedure"] == p)].sort_values("Delta")
                    y = (100 * res["certified"], 100 * res["false"],
                         res["delay"].where(res["certified"] >= min_rate))[row]
                    ax.plot(res["Delta"], y, color=color, ls=STYLES[p], marker="o", ms=1.8)
            ax.set_xlim(lo, hi)
        axes[1, k].axhline(100 * alpha, color=MUTED, lw=0.6, ls="--")
        axes[0, k].set_title(DESIGNS[mean].replace(" and ", " + "), loc="left")
        axes[2, k].set_xlabel(r"$\Delta$")
        tops.append(max(6., 1.08 * 100 * sub["false"].max()))

    for ax in axes[0]:
        ax.set_ylim(-3, 103)
    for ax, top in zip(axes[1], tops):
        ax.set_ylim(-0.05 * top, top)
    for ax in axes[0, 1:]:
        ax.set_yticklabels([])
    for ax, top in zip(axes[1, 1:], tops[1:]):
        if top == 6.:
            ax.set_yticklabels([])
    for ax in axes[2]:
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("certification (%)")
    axes[1, 0].set_ylabel("false cert. (%)")
    axes[2, 0].set_ylabel(r"delay $\hat u-u_0$")
    handles = ([mpl.lines.Line2D([], [], color=c, label=f"$n={n}$")
                for n, c in zip(ns, RAMP[-len(ns):])]
               + [mpl.lines.Line2D([], [], color=INK, ls=STYLES[p], label=f"Procedure {p[1:]}")
                  for p in procedures])
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.03))
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


if __name__ == '__main__':
    # Usage: python simulation_figures.py results1.jsonl [results2.jsonl ...]
    figure_designs("fig_sim_designs.pdf")
    paths = ["../results/sequential_samples1000_<date>.jsonl"]
    df = tidy({k: v for path in paths for k, v in load_results(path).items()})
    figure_baseline(df, "fig_sim_baseline.pdf")
    print("Figures written to fig_sim_designs.pdf and fig_sim_baseline.pdf.")
