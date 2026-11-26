#
# experiments.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-11-12 (covering bound: P1 and P2 use tilde c_n = min(c_bar_n, c_delta);
#       P1rice, P1sim and P2spend compare calibrations; Procedure 3 only after P1
#       and P2); 2026-11-20 (tolerances of (L2), (L3) and (D2) cover the transition
#       of the certification rates; by default, only the configurations of the paper
#       are run)
# Author: Florian Heinrichs
#
# Simulation study for Procedures 1-3. The function experiment has the same
# signature as in the retrospective study, so that run_in_parallel from
# experiments_multiprocess.py can be used after changing its import.

from datetime import datetime
import json
import sys

import numpy as np
import pandas as pd

from data import ERRORS, SIGMAS, generate_data, mean_function, time_grid
from estimators import default_tuning, estimate, first_index
from procedures import (covering_critical_value, critical_value, forward_max,
                        monitor_changes, monitor_stability, 
                        simulated_critical_value, window_mean, window_size)

# Signal mode, tolerances, noise scale and (optional) relevant change per mean. In the
# baseline setting, the tolerances cover the transition of the certification rates from
# about 0% to 100% for all sample sizes and, in (L1), (D1) and (D2), tolerances under the
# null hypothesis (d_infty = 1, 1 and 0.518 for delta = 0.2, see minimax_deviation).
SCENARIOS = {
    "lvl_vshape": {"mode": "lvl", "std": 0.1,
                   "Delta": np.array([0.9, 0.95, 1., 1.05, 1.1, 1.15, 1.2, 1.3])},
    "lvl_settling": {"mode": "lvl", "std": 0.1,
                     "Delta": np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15,
                                        0.2])},
    "lvl_settle_change": {"mode": "lvl", "std": 0.1,
                          "Delta": np.array([0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25]),
                          "change": {"case": "C2", "Delta_c": 1., "delta_c": 0.05}},
    "drv_settling": {"mode": "drv", "std": 0.005, "Delta": 0.8 + 0.1 * np.arange(8)},
    "drv_settle_change": {"mode": "drv", "std": 0.005,
                          "Delta": np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1., 1.25, 1.5]),
                          "change": {"case": "C1", "Delta_c": 3., "delta_c": 0.05}},
}

# Procedure 1 with tilde c_n = min(c_bar_n, c_delta) of (7) (P1), with c_bar_n of (6) (P1rice)
# and with the simulated critical value of Remark 1 (P1sim); Procedure 2 with the covering
# thresholds tilde c_n (P2) and with the spending thresholds (8) (P2spend).
PROCEDURES = ("P1", "P1rice", "P1sim", "P2", "P2spend")
# Procedures after which Procedure 3 monitors relevant changes.
CHANGE_PROCEDURES = ("P1", "P2")


def _truth(mean: str, n: int, delta: float, Delta: float) -> tuple[np.ndarray, float]:
    """
    Calculate the moving-window deviation M(t) of the true signal on the
    observation grid and the last time u_0 at which H_0^(u) holds.

    :param mean: Name of the mean function.
    :param n: Number of observations.
    :param delta: Minimal duration of stable intervals.
    :param Delta: Tolerance.
    :return: Tuple containing M(t) for all window starts and u_0.
    """
    size = window_size(n, delta)
    M = forward_max(np.abs(mean_function(mean, time_grid(n), delta)[1]), size)
    stable = M < Delta

    return M, (np.argmax(stable) + size) / n if stable.any() else np.inf


def minimax_deviation(mean: str, delta: float, n: int = 100_000) -> float:
    """
    Calculate the minimax deviation d_infty = min_t max_{s in [t, t + delta]} |d(s)| on
    a fine grid, such that the null hypothesis holds on [0, 1] for Delta <= d_infty.

    :param mean: Name of the mean function.
    :param delta: Minimal duration of stable intervals.
    :param n: Number of grid points.
    :return: Minimax deviation d_infty.
    """
    d = mean_function(mean, time_grid(n), delta)[1]

    return float(forward_max(np.abs(d), window_size(n, delta)).min())


def _change_truth(mean: str, n: int, delta: float, stability: dict, case: str,
                  Delta_c: float, delta_c: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the true change functional N(t) per time series and the earliest
    time at which a change alarm after u_hat is correct.

    :param mean: Name of the mean function.
    :param n: Number of observations.
    :param delta: Minimal duration of stable intervals.
    :param stability: Output of monitor_stability.
    :param case: Either 'C1' or 'C2'.
    :param Delta_c: Change tolerance.
    :param delta_c: Minimal duration of relevant changes.
    :return: Tuple containing N(t) of shape (n, n_samples) and the earliest
        correct alarm times (inf if there is none).
    """
    mu, d = mean_function(mean, time_grid(n), delta)
    size = window_size(n, delta_c)

    if case == "C1":
        e = np.abs(d)[:, None] * np.ones_like(stability["u_hat"])
    else:
        mus = np.broadcast_to(mu[:, None], (n, len(stability["index"])))
        baseline = window_mean(mus, stability["index"], stability["size"])
        e = np.abs(mu[:, None] - baseline)

    N = -forward_max(-e, size)
    after = np.arange(n)[:, None] >= stability["index"] + stability["size"] - 1
    relevant = after & (N > Delta_c) & np.isfinite(stability["u_hat"])
    index = np.argmax(relevant, axis=0)

    return N, np.where(relevant.any(axis=0), (index + size) / n, np.inf)


def experiment(n: int, n_samples: int, mean: str, delta: float, Delta: np.ndarray,
               error: str, sigma: str, alpha: float = 0.05, seed: int | None = None,
               batch_size: int = 250) -> dict:
    """
    Main function for running the experiments.

    :param n: Length of generated time series.
    :param n_samples: Number of generated time series.
    :param mean: Type of mean, see SCENARIOS.
    :param delta: Minimal length of stable interval.
    :param Delta: Tolerances Delta.
    :param error: Type of error in ['iid', 'ar', 'ma', 'loc_stat'].
    :param sigma: Type of sigma in ['0', '1', '2', '3'].
    :param alpha: Level of each procedure.
    :param seed: Random seed.
    :param batch_size: Number of time series processed at once.
    :return: Dictionary containing u_0 per Delta and, per procedure, stopping
        times, indicators of false certifications and, for scenarios with a
        relevant change, alarm times, indicators of false alarms, and earliest
        correct alarm times, each of shape (len(Delta), n_samples).
    """
    scenario = SCENARIOS[mean]
    mode, std, change = scenario["mode"], scenario["std"], scenario.get("change")
    j = 0 if mode == "lvl" else 1
    rng = np.random.default_rng(seed)
    tuning = default_tuning(n, delta)

    # Procedure 2 uses the default localization phi_n = Delta h_n / delta.
    first = first_index(n, **tuning)
    c_rice = critical_value(tuning["h"], (first + 1) / n, alpha, j)
    c_cover = covering_critical_value(n, delta, first, alpha)
    settings = {"P1": {"critical": min(c_rice, c_cover)},
                "P1rice": {"critical": c_rice},
                "P1sim": {"critical": simulated_critical_value(
                    n, tuning["h"], first, alpha, j, seed=rng.integers(2 ** 32))},
                "P2": {"procedure": "localized", "critical": min(c_rice, c_cover)},
                "P2spend": {"procedure": "localized", "calibration": "spending"}}

    truth = [_truth(mean, n, delta, D) for D in Delta]
    keys = ["u_hat", "false"]
    change_keys = ["v_hat", "false_alarm", "v_oracle"] if change else []
    results = {name: {key: [[] for _ in Delta]
                      for key in keys + (change_keys if name in CHANGE_PROCEDURES else [])}
               for name in PROCEDURES}

    for start in range(0, n_samples, batch_size):
        batch = min(batch_size, n_samples - start)
        X = generate_data(mean, n, batch, delta, error, sigma, std,
                          rng.integers(2 ** 32))
        est = estimate(X, mode=mode, **tuning)

        for k, (D, (M, _)) in enumerate(zip(Delta, truth)):
            for name in PROCEDURES:
                res = monitor_stability(est, D, delta, alpha, **settings[name])
                certified = np.isfinite(res["u_hat"])
                out = results[name]
                out["u_hat"][k] += res["u_hat"].tolist()
                out["false"][k] += (certified & (M[res["index"]] >= D)).tolist()

                if change and name in CHANGE_PROCEDURES:
                    chg = monitor_changes(X, est, res, alpha=alpha, **change)
                    N, oracle = _change_truth(mean, n, delta, res, **change)
                    N_alarm = np.take_along_axis(N, chg["index"][None], axis=0)[0]
                    out["v_hat"][k] += chg["v_hat"].tolist()
                    out["false_alarm"][k] += (np.isfinite(chg["v_hat"])
                                              & (N_alarm <= change["Delta_c"])).tolist()
                    out["v_oracle"][k] += oracle.tolist()

    return {"config": {"n": n, "mean": mean, "delta": delta, "error": error,
                       "sigma": sigma},
            "Delta": np.asarray(Delta).tolist(), "u0": [u0 for _, u0 in truth],
            "tuning": tuning,
            "critical": {name: settings[name].get("critical") for name in PROCEDURES},
            **results}


def summarize(result: dict) -> pd.DataFrame:
    """
    Summarize the results of one experiment.

    :param result: Output of experiment.
    :return: DataFrame with one row per procedure and tolerance, containing the
        rate of false certifications ('false'), the rate of certifications
        ('certified'), the average delay u_hat - u_0 of correct certifications
        ('delay') and, for scenarios with a relevant change, the rate of false
        alarms ('false_alarm'), the rate of joint errors ('joint_error'), the rate
        of alarms ('alarm'), and the average delay of correct alarms ('delay_c').
    """
    rows = []
    for name in PROCEDURES:
        res = result[name]
        for k, (D, u0) in enumerate(zip(result["Delta"], result["u0"])):
            u_hat, false = np.array(res["u_hat"][k]), np.array(res["false"][k])
            correct = np.isfinite(u_hat) & ~false
            row = {"procedure": name, "Delta": D, "false": false.mean(),
                   "certified": np.isfinite(u_hat).mean(),
                   "delay": np.mean(u_hat[correct] - u0) if correct.any() else np.nan}

            if "v_hat" in res:
                v_hat = np.array(res["v_hat"][k])
                false_alarm = np.array(res["false_alarm"][k])
                correct_c = np.isfinite(v_hat) & ~false_alarm
                delay_c = v_hat[correct_c] - np.array(res["v_oracle"][k])[correct_c]
                row.update(false_alarm=false_alarm.mean(),
                           joint_error=(false | false_alarm).mean(),
                           alarm=np.isfinite(v_hat).mean(),
                           delay_c=delay_c.mean() if correct_c.any() else np.nan)
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_all(results: dict) -> pd.DataFrame:
    """
    Summarize the results of all experiments.

    :param results: Dictionary mapping experiment ids to outputs of experiment.
    :return: DataFrame as returned by summarize, with additional columns for the
        configuration.
    """
    return pd.concat([summarize(res).assign(**res["config"])
                      for res in results.values()], ignore_index=True)


def load_results(filepath: str) -> dict:
    """
    Load results stored as JSON lines, i.e., one experiment per line.

    :param filepath: Path of the results file.
    :return: Dictionary mapping experiment ids to outputs of experiment.
    """
    with open(filepath, "r") as file:
        return {key: value for line in file for key, value in json.loads(line).items()}


def get_config(n_samples: int) -> list:
    """
    Get list of configurations for experiments.

    :param n_samples: Number of generated time series.
    :return: List of configurations, where each entry of the list is a tuple
        of arguments of experiment().
    """
    return [(n, n_samples, mean, delta, scenario["Delta"], error, sigma)
            for n in [500, 1000, 2000, 5000]
            for mean, scenario in SCENARIOS.items()
            for delta in [0.1, 0.2]
            for error in ERRORS
            for sigma in SIGMAS]


def used(config: tuple) -> bool:
    """
    Check whether a configuration enters the tables and figures of the paper,
    i.e., the baseline setting (delta = 0.2, i.i.d. errors, constant scale
    function) for all sample sizes, or n = 1000 with one factor changed.

    :param config: Entry of get_config.
    :return: True if the configuration is used.
    """
    n, _, _, delta, _, error, sigma = config
    if delta == 0.2 and error == "iid" and sigma == "0":
        return True

    return n == 1000 and ((delta == 0.2 and (error == "iid") != (sigma == "0"))
                          or (delta == 0.1 and error == "iid" and sigma == "0"))


def convert_to_serializable(data):
    """
    Convert NumPy objects in nested containers to JSON-serializable objects.

    :param data: Nested dictionaries, lists, tuples and arrays.
    :return: Serializable version of data.
    """
    if isinstance(data, dict):
        return {key: convert_to_serializable(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [convert_to_serializable(x) for x in data]
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, np.generic):
        return data.item()

    return data


if __name__ == '__main__':
    alpha = 0.05
    n_samples = 1000
    config = get_config(n_samples)

    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filepath = f"../results/sequential_samples{n_samples}_" + now + ".jsonl"

    for i, args in enumerate(config):
        arg_str = f"n{args[0]}_{args[2]}_delta{args[3]}_{args[5]}_sigma{args[6]}"
        print(f"Starting experiment: {arg_str}")
        result = experiment(*args, alpha=alpha, seed=i)

        with open(filepath, 'a') as file:
            file.write(json.dumps({arg_str: convert_to_serializable(result)}) + "\n")

    summary = summarize_all(load_results(filepath))
    print(summary.query("n == 1000 and delta == 0.2 and error == 'iid' "
                        "and sigma == '0'").round(3).to_string(index=False))
