#
# results_tables.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-11-12 (table A3 compares the calibrations of Procedures 1 and 2;
#       Procedure 2 uses the covering thresholds tilde c_n); 2026-11-20 (selected
#       tolerances in the transition of the certification rates, table A4 with the
#       largest error rates per design); 2026-11-26 (table A3 with a header row for
#       Procedures 1 and 2)
# Author: Florian Heinrichs
#
# LaTeX tables (booktabs) for the results of experiments.py. Rates
# are given in percent. All tables start from the baseline setting (delta = 0.2,
# i.i.d. errors, constant scale function) and vary one factor at a time:
#   main text: (1) ablation over the error process and the scale function for
#              n = 1000 and selected tolerances,
#              (2) alarms of Procedure 3 for the change designs, baseline,
#   appendix:  (A1) certification rates for the baseline, all tolerances,
#              (A2) ablation over AR(1) and MA(1) errors and delta = 0.1,
#              (A3) calibrations: Procedure 1 with c_bar_n, the simulated critical
#                   value and tilde c_n; Procedure 2 with the spending thresholds and
#                   with the covering thresholds tilde c_n,
#              (A4) largest false certification and false alarm rates over the
#                   selected tolerances for n = 1000.
# The baseline results for all sample sizes are shown in a figure, see
# simulation_figures.py. Tolerances under the null hypothesis are marked by a
# dagger, such that certification rates in these rows are false certification
# rates.

import sys

import numpy as np
import pandas as pd

from experiments import load_results, summarize

DESIGNS = {"lvl_vshape": "(L1) V-shape",
           "lvl_settling": "(L2) settling",
           "lvl_settle_change": "(L3) settling and change",
           "drv_settling": "(D1) settling",
           "drv_settle_change": "(D2) saturation and change"}
CHANGE_DESIGNS = ("lvl_settle_change", "drv_settle_change")
D_INF = {"lvl_vshape": 1., "drv_settling": 1.}        # minimax deviation d_infty
# Tolerances of tables 1, A2 and A3: for n = 1000, the certification rates in the baseline
# setting rise from about 0% to 100%. In (D2), d_infty depends on delta (0.518 for
# delta = 0.2 and 0.375 for delta = 0.1), such that no tolerance under the null hypothesis
# is selected.
SELECTED = {"lvl_vshape": (1., 1.05, 1.1, 1.15), "lvl_settling": (0.06, 0.08, 0.1, 0.12),
            "lvl_settle_change": (0.075, 0.1, 0.125, 0.15),
            "drv_settling": (1., 1.2, 1.3, 1.4), "drv_settle_change": (0.6, 0.7, 0.8, 0.9)}
# Tolerances of table 2, at which stability is certified reliably for all n.
CHANGE_TOLERANCES = {"lvl_settle_change": 0.2, "drv_settle_change": 1.5}
LABELS = {"P1": "P1", "P1rice": r"P1$^\circ$", "P1sim": r"P1$^\ast$", "P2": "P2",
          "P2spend": r"P2$^\circ$"}
# column labels of the comparison of calibrations (table A3)
CALIBRATION_LABELS = {"P1rice": r"$\bar c_n$", "P1sim": "sim.", "P1": r"$\tilde c_n$",
                      "P2spend": r"$\gamma_F$", "P2": r"$\tilde c_n$"}
DAGGER = r"$^\dagger$"
BASELINE = {"delta": 0.2, "error": "iid", "sigma": "0"}
VARIANTS_MAIN = {"baseline": {}, r"loc.\ stat.": {"error": "loc_stat"},
                 "increasing": {"sigma": "1"}, "non-monot.": {"sigma": "2"},
                 "step": {"sigma": "3"}}
VARIANTS_APPENDIX = {"AR(1)": {"error": "ar"}, "MA(1)": {"error": "ma"},
                     r"$\delta=0.1$": {"delta": 0.1}}
RATES = ("certified", "false", "alarm", "false_alarm", "joint_error")


def tidy(results: dict) -> pd.DataFrame:
    """
    Summarize all experiments in one table.

    :param results: Dictionary mapping experiment ids to outputs of experiment.
    :return: DataFrame as returned by summarize, with additional columns for the
        configuration, u_0 ('u0') and an indicator of the null hypothesis
        ('null'), i.e., u_0 = infinity or Delta <= d_infty.
    """
    frames = []
    for res in results.values():
        u0 = dict(zip(res["Delta"], res["u0"]))
        frames.append(summarize(res).assign(**res["config"],
                                            u0=lambda df: df["Delta"].map(u0)))
    df = pd.concat(frames, ignore_index=True)

    return df.assign(null=np.isinf(df["u0"])
                     | (df["Delta"] <= df["mean"].map(D_INF).fillna(-np.inf) + 1e-9))


def _fmt(x: float, value: str) -> str:
    """Format rates in percent with one digit and times with three digits."""
    if not np.isfinite(x):
        return "--"
    if value in RATES:
        return f"{100 * x:.1f}"

    return f"{x:.3f}"


def _tol(D: float) -> str:
    """Format tolerances with two or, if necessary, three digits."""
    s = f"{D:.2f}"

    return s if np.isclose(float(s), D) else f"{D:.3f}"


def _select(df: pd.DataFrame, setting: dict) -> pd.DataFrame:
    """Rows of df matching all entries of setting."""
    return df[np.logical_and.reduce([df[k] == v for k, v in setting.items()])]


def _wrap(rows: list[str], groups: list[str], procedures: tuple, first: str,
          caption: str, label: str, labels: dict | None = None,
          parts: tuple | None = None) -> str:
    """
    Wrap rows in a table with one column block per group and one column per
    procedure, labeled by labels (default: LABELS). Optionally, parts, a tuple
    of pairs (header, number of procedures), adds a header row that splits the
    procedures of every group, e.g. (("P1", 3), ("P2", 2)).
    """
    labels = LABELS if labels is None else labels
    k = len(procedures)
    top = " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{name}}}" for name in groups)
    rules = "".join(rf"\cmidrule(lr){{{2 + i * k}-{1 + (i + 1) * k}}}" for i in range(len(groups)))
    mid = []
    if parts:
        widths = [w for _ in groups for _, w in parts]
        starts = 2 + np.cumsum([0] + widths[:-1])
        mid = [" & " + " & ".join(rf"\multicolumn{{{w}}}{{c}}{{{name}}}"
                                  for _ in groups for name, w in parts) + r" \\",
               "".join(rf"\cmidrule(lr){{{a}-{a + w - 1}}}" for a, w in zip(starts, widths))]
    sub = " & ".join(labels[p] for _ in groups for p in procedures)

    return "\n".join([r"\begin{table}[htbp]", r"\centering", r"\small",
                      r"\setlength{\tabcolsep}{4pt}", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", rf"\begin{{tabular}}{{l{'c' * k * len(groups)}}}",
                      r"\toprule", rf" & {top} \\", rules, *mid, rf"{first} & {sub} \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def table(df: pd.DataFrame, groups: dict, value: str = "certified",
          designs: tuple = tuple(DESIGNS), procedures: tuple = ("P1", "P2"),
          tolerances: dict | None = None, caption: str = "", label: str = "",
          trim: bool = False, labels: dict | None = None, parts: tuple | None = None) -> str:
    """
    Table of one summary statistic with one row per design and tolerance and one
    column block per group of settings. With trim=True, rows that repeat the
    boundary values of certification rates are omitted: rows under the null
    hypothesis with rates of 0% in all columns, except the largest such
    tolerance, further leading rows with rates of 0% in all columns, except the
    last one, and rows with rates of 100% in all columns, except the smallest
    such tolerance.

    :param df: Output of tidy.
    :param groups: Dictionary mapping column headers to settings, i.e.,
        dictionaries mapping columns of df (e.g., 'n', 'error') to values.
    :param value: Column of summarize, e.g., 'certified' or 'delay'.
    :param designs: Designs to include.
    :param procedures: Procedures to include.
    :param tolerances: Optional dictionary mapping designs to the tolerances to
        include. By default, all tolerances are included.
    :param caption: Caption.
    :param label: Label.
    :param trim: Whether to omit rows with rates of 0% or 100% in all columns,
        see above.
    :param labels: Optional column labels per procedure (default: LABELS).
    :param parts: Optional header row that splits the procedures, see _wrap.
    :return: LaTeX code.
    :raises ValueError: If no results match the settings.
    """
    selected = {name: _select(df, setting) for name, setting in groups.items()}
    if all(sel.empty for sel in selected.values()):
        raise ValueError(f"No results for {groups}.")

    width = 1 + len(procedures) * len(groups)
    rows = []
    for j, design in enumerate(designs):
        sub = {name: sel[sel["mean"] == design] for name, sel in selected.items()}
        means = {name: s.groupby(["Delta", "procedure"])[value].mean() for name, s in sub.items()}
        null = pd.concat(sub.values()).groupby("Delta")["null"].all()
        if tolerances is not None:
            null = null[np.isclose(null.index.values[:, None],
                                   np.array(tolerances[design])[None]).any(axis=1)]
        rows += [r"\addlinespace"] * (j > 0) + [
            rf"\multicolumn{{{width}}}{{l}}{{\textit{{{DESIGNS[design]}}}}} \\"]
        last_null = null.index[null.values].max() if null.any() else -np.inf
        cells = [[_fmt(means[name].get((D, p), np.nan), value)
                  for name in groups for p in procedures] for D in null.index]
        zero = [all(c == "0.0" for c in row) for row in cells] + [False]
        saturated = False
        for i, (D, is_null) in enumerate(null.items()):
            if trim and ((zero[i] and is_null and D < last_null)
                         or (all(zero[:i + 2]) and D != last_null)
                         or (saturated and all(c == "100.0" for c in cells[i]))):
                continue
            saturated = saturated or all(c == "100.0" for c in cells[i])
            rows.append(f"{_tol(D)}{DAGGER * is_null} & " + " & ".join(cells[i]) + r" \\")

    return _wrap(rows, list(groups), procedures, r"$\Delta$", caption, label, labels, parts)


def table_changes(df: pd.DataFrame, tolerances: dict | None = None,
                  procedures: tuple = ("P1", "P2"), label: str = "tab:sim_changes") -> str:
    """
    Alarm rates, false alarm rates and delays of correct alarms of Procedure 3
    for the change designs in the baseline setting, one row per design and
    statistic and one column block per sample size.

    :param df: Output of tidy.
    :param tolerances: Dictionary mapping the change designs to one tolerance.
        By default, the smallest tolerance of each design is used.
    :param procedures: Procedures to include.
    :param label: Label.
    :return: LaTeX code.
    """
    base = _select(df, BASELINE)
    ns = sorted(base["n"].unique())
    statistics = {"alarm rate": "alarm", "false alarm rate": "false_alarm",
                  "delay of correct alarms": "delay_c"}
    width = 1 + len(procedures) * len(ns)
    rows, used = [], {}
    for j, design in enumerate(CHANGE_DESIGNS):
        sub = base[base["mean"] == design]
        D = (tolerances or {}).get(design, sub["Delta"].min())
        used[design] = D
        sub = sub[np.isclose(sub["Delta"], D)].set_index(["n", "procedure"])
        rows += [r"\addlinespace"] * (j > 0) + [
            rf"\multicolumn{{{width}}}{{l}}{{\textit{{{DESIGNS[design]}, $\Delta={D:g}$}}}} \\"]
        for name, value in statistics.items():
            cells = [_fmt(sub[value].get((n, p), np.nan), value) for n in ns for p in procedures]
            rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    caption = (r"Procedure~3 in the baseline setting, started at the stopping time of P1 or "
               r"P2: alarm and false alarm rates (in \%) and average delays "
               r"$\hat{v}_n-v_n^\ast$ of correct alarms.")

    return _wrap(rows, [rf"$n={n}$" for n in ns], procedures, "", caption, label)


def table_errors(df: pd.DataFrame, n: int = 1000, procedures: tuple = ("P1", "P2"),
                 tolerances: dict = SELECTED, label: str = "tab:sim_errors") -> str:
    """
    Largest false certification rates under the alternative and largest false
    alarm rates of Procedure 3 over the given tolerances, with one column per
    design and one row per setting and procedure, for all settings of the
    ablation tables.

    :param df: Output of tidy.
    :param n: Sample size.
    :param procedures: Procedures to include.
    :param tolerances: Dictionary mapping designs to the tolerances to include.
    :param label: Label.
    :return: LaTeX code.
    """
    alarms = [m for m in DESIGNS if m in CHANGE_DESIGNS]

    def largest(sel: pd.DataFrame, mean: str, col: str) -> str:
        sel = sel[(sel["mean"] == mean) & np.isclose(
            sel["Delta"].values[:, None], np.array(tolerances[mean])[None]).any(axis=1)]
        if col == "false":
            sel = sel[~sel["null"]]
        return _fmt(sel[col].max(), col)

    rows = []
    for j, (name, change) in enumerate({**VARIANTS_MAIN, **VARIANTS_APPENDIX}.items()):
        sel = _select(df, {**BASELINE, "n": n, **change})
        rows += [r"\addlinespace"] * (j > 0)
        for k, p in enumerate(procedures):
            s = sel[sel["procedure"] == p]
            cells = ([largest(s, m, "false") for m in DESIGNS]
                     + [largest(s, m, "false_alarm") for m in alarms])
            rows.append(f"{name if k == 0 else ''} & {LABELS[p]} & " + " & ".join(cells) + r" \\")

    short = {m: name.split(" ")[0] for m, name in DESIGNS.items()}  # e.g. '(L1)'
    k, a = len(DESIGNS), len(alarms)
    top = (rf"\multicolumn{{{k}}}{{c}}{{false certifications}} & "
           rf"\multicolumn{{{a}}}{{c}}{{false alarms}}")
    rules = rf"\cmidrule(lr){{3-{k + 2}}}\cmidrule(lr){{{k + 3}-{k + a + 2}}}"
    sub = " & ".join(short[m] for m in list(DESIGNS) + alarms)
    caption = (rf"False certification and false alarm rates (in \%) for $n={n}$. For each design, "
               r"the table shows the highest rate among the tolerances under the alternative in "
               r"Tables~\ref{tab:sim_ablation} and~\ref{tab:sim_ablation_errors}.")

    return "\n".join([r"\begin{table}[htbp]", r"\centering", r"\small",
                      r"\setlength{\tabcolsep}{4pt}", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", rf"\begin{{tabular}}{{ll{'c' * (k + a)}}}",
                      r"\toprule", rf" & & {top} \\", rules, rf" & & {sub} \\", r"\midrule",
                      *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def by_n(df: pd.DataFrame, **setting) -> dict:
    """Column groups for all sample sizes in a fixed setting."""
    return {rf"$n={n}$": {**setting, "n": n} for n in sorted(df["n"].unique())}


def ablation(n: int, variants: dict, **setting) -> dict:
    """Column groups that change one factor of the setting at a time."""
    return {name: {**setting, "n": n, **change} for name, change in variants.items()}


def main_tables(df: pd.DataFrame, n: int = 1000) -> str:
    """
    Tables for the main text.

    :param df: Output of tidy.
    :param n: Sample size of the ablation table.
    :return: LaTeX code.
    """
    return "\n".join([
        table(df, ablation(n, VARIANTS_MAIN, **BASELINE), tolerances=SELECTED,
              label="tab:sim_ablation",
              caption=rf"Certification rates (in \%) for $n={n}$ in the baseline setting and "
                      r"with locally stationary errors or the scale functions $v_1$ "
                      r"(increasing), $v_2$ (non-monotonic) and $v_3$ (step). $\dagger$: null "
                      r"hypothesis."),
        table_changes(df, tolerances=CHANGE_TOLERANCES)])


def appendix_tables(df: pd.DataFrame, n: int = 1000) -> str:
    """
    Tables for the appendix.

    :param df: Output of tidy.
    :param n: Sample size of the ablation table.
    :return: LaTeX code.
    """
    return "\n".join([
        table(df, by_n(df, **BASELINE), label="tab:sim_baseline", trim=True,
              caption=r"Certification rates (in \%) in the baseline setting, see "
                      r"Figure~\ref{fig:sim_baseline}. $\dagger$: null hypothesis. Rates for "
                      r"smaller (larger) tolerances than shown are $0\%$ ($100\%$)."),
        table(df, ablation(n, {"baseline": {}, **VARIANTS_APPENDIX}, **BASELINE),
              tolerances=SELECTED, label="tab:sim_ablation_errors",
              caption=rf"Certification rates (in \%) for $n={n}$ in the baseline setting and "
                      r"with AR(1) or MA(1) errors or $\delta=0.1$. $\dagger$: null "
                      r"hypothesis."),
        table(df, {rf"$n={m}$": {**BASELINE, "n": m} for m in (1000, 5000)},
              procedures=("P1rice", "P1sim", "P1", "P2spend", "P2"), tolerances=SELECTED,
              labels=CALIBRATION_LABELS, label="tab:sim_simulated",
              parts=(("P1", 3), ("P2", 2)),
              caption=r"Certification rates (in \%) in the baseline setting for different "
                      r"calibrations of Procedures~1 (P1) and~2 (P2): the critical value "
                      r"$\bar c_n$ in \eqref{eq:seq_c_bar}, the simulated critical value of "
                      r"Remark~\ref{rem:seq_simulation} (sim.), $\tilde c_n$ in "
                      r"\eqref{eq:seq_c_n} and the spending thresholds $\gamma_F$ in "
                      r"\eqref{eq:seq_threshold}. $\dagger$: null hypothesis."),
        table_errors(df, n)])


def key_numbers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Error rates (in percent) per sample size, minimal duration, error process
    and standard deviation function, for checking statements in the text:
    certification rates under the null hypothesis, false certification rates
    under the alternative and false alarm rates of Procedure 3, each maximized
    over designs, tolerances and procedures.

    :param df: Output of tidy.
    :return: DataFrame with one row per setting.
    """
    keys = ["n", "delta", "error", "sigma"]
    out = pd.concat({
        "null": df[df["null"]].groupby(keys)["certified"].max(),
        "false (alternative)": df[~df["null"]].groupby(keys)["false"].max(),
        "false alarm": df.groupby(keys)["false_alarm"].max()}, axis=1)

    return (100 * out).round(1)


if __name__ == '__main__':
    # Usage: python results_tables.py results1.jsonl [results2.jsonl ...]
    paths = ["../results/sequential_samples1000_<date>.jsonl"]
    df = tidy({k: v for path in paths for k, v in load_results(path).items()})

    with open("tables_main.tex", "w") as file:
        file.write(main_tables(df))
    with open("tables_appendix.tex", "w") as file:
        file.write(appendix_tables(df))
    print(key_numbers(df).to_string())
    print("Tables written to tables_main.tex and tables_appendix.tex.")
