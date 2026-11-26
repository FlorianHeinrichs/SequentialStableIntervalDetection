#
# data_application_distillation.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-11-05 (two-sided calibration of the stability procedures)
# Author: Florian Heinrichs
#
# Data application to the batch distillation data of Arweiler et al. (2026),
# "Batch Distillation Data for Developing Machine Learning Anomaly Detection
# Methods", Scientific Data 13, 513, https://doi.org/10.1038/s41597-026-07124-3;
# data: CC BY 4.0, https://doi.org/10.5281/zenodo.17395544.
#
# Data. The sensor modality (01_Batch_Distillation_Plant_M-202210_Timeseries_
# Sensors) contains one CSV file per phase and experiment, sampled every second
# (Section 2.4 of Arweiler et al.),
#   <root>/<phase>/<system>/operating_point_<idx>/<experiment>.csv.
# The phases 'Startup' and 'Operation' of each experiment are concatenated; the
# shutdown is not monitored. The three mixtures (systems) are analyzed
# separately. The label modality is not needed.
#
# Question. The operators start the withdrawal of distillate (operation phase)
# "when the temperatures in the distillation column stop shifting significantly
# over time" (Section 3.1). We certify the first stable interval of the top
# temperature sequentially, compare the certification with the operators'
# start, and monitor relevant changes after the certification.
#
# Design (sections and tables refer to Arweiler et al.):
# - Sensor: T705, the fluid temperature on top of column section C003 (Table 2),
#   measured by a Pt100 class 1/3 sensor with uncertainty u = 0.1 K (Table 3).
#   It determines the composition of the distillate. T709 (beneath C001)
#   drifts with the composition in the reboiler throughout the batch, and T711
#   and T712 settle later and fluctuate more than T705.
# - Resolution: the native 1 s, i.e., n = 28,800 observations over the horizon
#   of 8 h. The default tuning gives h = tau = (delta / 2) (n / 1000)^(-1/6),
#   i.e., 1.4 min for delta = 5 min, and blocks of m = ceil(n^(1/3)) = 31 s for
#   the long-run variance, which exceed the dependence of the noise on the
#   plateaus (autocorrelation of about 0.05 at 30 s). Block means over several
#   seconds lengthen these blocks in physical time, and the curvature of the
#   settling then inflates the long-run variance estimate for a long time.
# - Start of monitoring: first time at which T705 exceeds the median of the
#   preceding minute by more than 50u = 5 K, i.e., when the vapor reaches the
#   top of the column and T705 rises abruptly (by 9 K or more within one minute
#   in 95% of the experiments). A threshold relative to the initial value is not
#   reliable: in many experiments the top section warms up slowly by up to 6 K
#   before the vapor arrives, and the first recorded value can be erroneous.
# - Horizon: 8 h after the start of monitoring, which covers every experiment
#   (1 to 8 h, Section 4.1), such that the design is closed-ended.
# - Data quality: experiments are excluded if the start-up and operation files
#   are not contiguous or contain gaps of more than 1 min, or if T705 is
#   linearly interpolated over more than 2 min, which indicates an outage of
#   the recording. Recordings with a resolution of 0.1 K are kept.
# - Stability (level case with the window mean as reference): an interval I of
#   length delta is stable if |mu(s) - g_I| <= Delta for all s in I, where g_I
#   denotes the mean of mu over I. g_I is estimated by the mean of the
#   observations in I, whose error is negligible compared with that of the
#   one-sided local quadratic estimator (h / delta -> 0); the exact standard
#   error of the difference is used (factor kappa = 1.006 here).
#   Procedure 1 (P1) with the critical value of the level case, and
#   Procedure 2 (P2) with phi = Delta h / delta and the rational spending
#   function: points s of a window I with ||mu_hat(s) - g_hat_I| - Delta| <=
#   phi are tested with threshold gamma_F(V(s)), points further inside pass,
#   and windows with a point further outside are not admissible. The contact
#   set is the union of the tested points over all admissible windows, and the
#   exposure clock counts each of its components (no merging, since the sign
#   of the deviation may differ between windows).
#   Calibration: since the reference depends on the window, a point may lie
#   above the reference of one window and below that of another, such that the
#   sign invariance (Lemma 2) does not apply. As in case (C2), both tails are
#   calibrated: P1 uses the critical value with rho = 2, i.e., alpha / 2, and
#   P2 spends alpha / 2 for each sign along the clock of the union of the
#   contact sets (DESIGN["two_sided"] = True; False reproduces the one-sided
#   calibration of the version of 2026-10-30).
# - Tolerances: Delta_c = 10u = 1 K for relevant changes (case C2, deviations
#   from the mean of the certified window) with delta_c = 2 min, the shortest
#   duration of the applied perturbations (Section 3.2). Delta = Delta_c / 2 =
#   0.5 K, i.e., within a stable interval T705 varies by less than a relevant
#   change; Delta = Delta_c / 4 = 0.25 K as sensitivity analysis (appendix).
#   delta = 5 min, which is short compared with the start-up (the operators
#   start a median of 14 to 31 min after the arrival of the vapor); a linear
#   drift beta satisfies the tolerance if and only if |beta| <= 2 Delta / delta.
# - Levels alpha_s = alpha_c = 0.05.
# - Evaluation: the retrospective settling time is the first end of a window of
#   length delta on which the centered 1-min moving average of T705 stays within
#   +-Delta of its window mean. It uses future observations and serves only for
#   the evaluation. Operators' starts before the settling time are premature,
#   and so are certifications of windows on which the moving average leaves
#   +-Delta around its window mean.
#
# Usage: python data_application_distillation.py [sensor_root [output_folder]]
# Outputs: results_distillation.csv (one row per experiment, setting and
# procedure),
# table_distillation.tex (Delta = 0.5 K), table_distillation_appendix.tex
# (Delta = 0.25 K), fig_distillation.pdf and inventory_sensors.csv.

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from numpy.lib.stride_tricks import sliding_window_view
from pandas.api.types import is_numeric_dtype

from estimators import default_tuning, estimate, local_quadratic_weights
from procedures import (critical_value, exposure_clock, first_certified,
                        forward_max, monitor_changes, spending_threshold, 
                        window_size)

PHASES = ("Startup", "Operation")
KEYS = ("system", "operating_point", "experiment")
SENSOR = "T705"
SYSTEMS = {"batch_dist_ternary_butan-1-ol+propan-2-ol+water": "1-butanol + 2-propanol + water",
           "batch_dist_ternary_acetone+butan-1-ol+methanol": "acetone + 1-butanol + methanol",
           "batch_dist_binary_ethanol+propan-2-ol": "ethanol + 2-propanol"}

UNCERTAINTY = 0.1                                       # u in K, Table 3
RELEVANT = 10 * UNCERTAINTY                             # Delta_c = 1 K, case C2
DESIGN = {"resolution": 1, "horizon": 480., "alpha": 0.05,
          "two_sided": True,                            # calibrate both tails, see header
          "rise": 50 * UNCERTAINTY, "rise_window": 1.,  # start of monitoring (K, min)
          "max_gap": 60., "max_interpolated": 120.,     # data quality, in s
          "smooth": 1.}                                 # evaluation, in min
TOLERANCES = {"delta": 5., "Delta_c": RELEVANT, "delta_c": 2.}
SETTINGS = {"main": {"Delta": RELEVANT / 2, **TOLERANCES},
            "appendix": {"Delta": RELEVANT / 4, **TOLERANCES}}
PROCEDURES = {"P1": "conservative", "P2": "localized"}

INK, INK2, MUTED, HAIR = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
STYLE = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8,
         "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
         "ytick.labelcolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight",
         "savefig.pad_inches": 0.02}


def find_experiments(root: str | Path, phases: tuple = PHASES) -> dict[tuple, dict]:
    """
    Find the CSV files <phase>/<system>/<operating point>/<experiment>.csv of all
    experiments at any depth below root. Phase folders are matched regardless
    of case.

    :param root: Folder of the modality, containing the phase folders.
    :param phases: Phases to include.
    :return: Dictionary mapping (system, operating point, experiment) to
        dictionaries mapping phases to file paths.
    :raises FileNotFoundError: If root does not exist or contains no such files.
    :raises ValueError: If a file occurs repeatedly, e.g., because root contains
        several modalities.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder {root} does not exist. Please pass the folder of the "
                                f"sensor modality, see the usage in the header.")
    names, files = {p.lower(): p for p in phases}, {}
    for path in sorted(root.rglob("*.csv")):
        parts = path.relative_to(root).parts
        if len(parts) >= 4 and parts[-4].lower() in names:
            key, phase = (parts[-3], parts[-2], path.stem), names[parts[-4].lower()]
            if phase in files.get(key, {}):
                raise ValueError(f"Repeated file {Path(*parts[-4:])} below {root}: "
                                 f"{files[key][phase]} and {path}. Please pass the folder of "
                                 f"one modality.")
            files.setdefault(key, {})[phase] = path
    if not files:
        content = sorted(p.name for p in root.iterdir())
        raise FileNotFoundError(f"No files <phase>/<system>/<operating point>/<experiment>.csv "
                                f"with phase in {phases} below {root}, which contains "
                                f"{content[:10]}.")

    return files


def _seconds(time: pd.Series) -> np.ndarray:
    """
    Convert a time column to seconds, i.e., clock times (HH:MM:SS) to seconds
    since midnight, time stamps to seconds since the epoch and numbers as given.
    Clock times passing midnight are unwrapped.

    :param time: Time column.
    :return: Time in seconds as NumPy array.
    """
    if is_numeric_dtype(time):
        seconds = time.to_numpy(dtype=float)
    elif time.astype(str).str.fullmatch(r"\d{1,2}:\d{2}:\d{2}(\.\d*)?").all():
        seconds = pd.to_timedelta(time.astype(str)).dt.total_seconds().to_numpy()
    else:
        stamps = pd.to_datetime(time)
        seconds = (stamps - pd.Timestamp("1970-01-01", tz=stamps.dt.tz)).dt.total_seconds()
        seconds = seconds.to_numpy()

    return seconds + 86400. * np.cumsum(np.diff(seconds, prepend=seconds[0]) < -43200)


def inventory(root: str | Path, phases: tuple = PHASES, sensor: str = SENSOR) -> pd.DataFrame:
    """
    Overview of the sensor modality to check the assumptions of load_runs, i.e.,
    a sampling interval of one second, contiguous phases, identical columns and
    the resolution of the sensor.

    :param root: Folder of the sensor modality, containing the phase folders.
    :param phases: Phases to include.
    :param sensor: Sensor whose resolution is reported.
    :return: DataFrame with one row per experiment and phase, containing the
        number of rows, the type and range of the time column, the median and
        maximal time step in seconds, the share of missing values, the smallest
        difference between distinct values of the sensor, and the columns
        deviating from those of the first file.
    """
    rows, reference = [], None
    for key, files in find_experiments(root, phases).items():
        for phase, path in files.items():
            df = pd.read_csv(path)
            step = np.diff(_seconds(df["Time"]))
            values = np.unique(df[sensor].dropna()) if sensor in df else np.array([])
            reference = reference or set(df.columns)
            rows.append({**dict(zip(KEYS, key)), "phase": phase, "rows": len(df),
                         "time": "numeric" if is_numeric_dtype(df["Time"]) else "stamp",
                         "first": df["Time"].iloc[0], "last": df["Time"].iloc[-1],
                         "median_step": np.median(step), "max_step": step.max(),
                         "missing": df.drop(columns="Time").isna().mean().mean(),
                         "resolution": np.diff(values).min() if len(values) > 1 else np.nan,
                         "columns": ", ".join(sorted(set(df.columns) ^ reference))})

    return pd.DataFrame(rows)


def load_experiment(files: dict, phases: tuple = PHASES,
                    columns: list | None = None) -> pd.DataFrame:
    """
    Load and concatenate the phases of one experiment. Time is converted to
    seconds since the start of the first phase, where a time axis restarting in
    a later phase is shifted to continue the previous one.

    :param files: Dictionary mapping phases to file paths, see find_experiments.
    :param phases: Phases in chronological order.
    :param columns: Columns to load (including 'Time'), all if None.
    :return: DataFrame with columns 'time' (seconds), 'phase' and the sensors.
        The attribute 'offsets' maps each phase to the shift that converts its
        time (in seconds) to the column 'time', and the attribute 'gap' contains
        the largest gap in seconds within or between the phases.
    """
    frames, offsets, shift, end, gaps = [], {}, None, None, [0.]
    for phase in (p for p in phases if p in files):
        df = pd.read_csv(files[phase], usecols=columns)
        time = _seconds(df.pop("Time"))
        gaps.append(np.max(np.diff(time), initial=1.) - 1)
        if shift is None:
            shift = -time[0]
        else:
            gaps.append(abs(time[0] + shift - end) - 1)
            if time[0] + shift <= end:                       # time restarts
                shift = end + np.median(np.diff(time)) - time[0]
        offsets[phase], end = shift, time[-1] + shift
        frames.append(df.assign(time=time + shift, phase=phase))

    data = pd.concat(frames, ignore_index=True)
    data.attrs.update(offsets=offsets, gap=max(gaps))

    return data


def attach_labels(data: pd.DataFrame, paths: dict,
                  label_col: str | None = None) -> pd.DataFrame:
    """
    Attach the anomaly labels (1 = blind, 2 = anomalous, 3 = recovery) of the
    label modality to an experiment (optional). Label files of phases that are
    not part of data are ignored, and the time stamps of each label file are
    converted as those of the corresponding phase.

    :param data: Output of load_experiment.
    :param paths: Dictionary mapping phases to label files with a column 'Time',
        see find_experiments.
    :param label_col: Name of the label column, by default the first column
        other than 'Time'.
    :return: Copy of data with the additional column 'label', which is 0
        outside of labelled anomalies.
    """
    offsets, frames = data.attrs["offsets"], []
    for phase, path in paths.items():
        if phase in offsets:
            labels = pd.read_csv(path)
            col = label_col or next(c for c in labels.columns if c != "Time")
            frames.append(pd.DataFrame({"time": _seconds(labels["Time"]) + offsets[phase],
                                        "label": labels[col].to_numpy(dtype=float)}))
    if not frames:
        return data.assign(label=0)
    merged = pd.merge_asof(data, pd.concat(frames).sort_values("time"), on="time",
                           direction="nearest", tolerance=0.5)

    return merged.assign(label=merged["label"].fillna(0).astype(int))


def prepare(data: pd.DataFrame, sensor: str = SENSOR, resolution: int = 6) -> np.ndarray:
    """
    Means of a sensor over consecutive blocks of resolution seconds on the time
    axis, after linear interpolation of missing values. Blocks without
    observations are interpolated.

    :param data: Output of load_experiment.
    :param sensor: Name of the sensor column.
    :param resolution: Block length in seconds.
    :return: Block means, where block j covers the seconds [j, j + 1) * resolution
        after the start of the experiment.
    """
    block = np.floor((data["time"] - data["time"].iloc[0]) / resolution + 1e-9).astype(int)
    means = data[sensor].interpolate(limit_direction="both").groupby(block).mean()

    return means.reindex(range(block.max() + 1)).interpolate(limit_direction="both").to_numpy()


def interpolated(x: np.ndarray) -> int:
    """
    Length of the longest stretch on which a series is linear but not constant,
    which indicates a linearly interpolated outage of the recording.

    :param x: Series, e.g., recorded every second.
    :return: Length of the longest such stretch in samples, 0 if there is none.
    """
    step = np.diff(x)
    linear = (np.abs(np.diff(step)) < 1e-6) & (np.abs(step[1:]) > 1e-9)
    edges = np.diff(np.concatenate([[0], linear.astype(int), [0]]))

    return int((np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)).max() + 2) if linear.any() else 0


def monitoring_start(x: np.ndarray, rise: float, window: int) -> int | None:
    """
    Start of monitoring, i.e., the first index at which the signal exceeds the
    median of the preceding window values by more than rise (an abrupt rise,
    such as the arrival of the vapor at the top of the column). The median
    makes the rule robust to single erroneous values.

    :param x: Signal, see prepare.
    :param rise: Threshold for the rise.
    :param window: Number of preceding values defining the reference.
    :return: Index of the start of monitoring, None if there is none.
    """
    reference = pd.Series(x).rolling(window).median().shift(1).to_numpy()
    hit = x - reference > rise

    return int(np.argmax(hit)) if hit.any() else None


def load_runs(root: str | Path, sensor: str = SENSOR, resolution: int = 6,
              label_root: str | Path | None = None) -> list[dict]:
    """
    Load start-up and operation of all experiments and average the sensor over
    blocks of resolution seconds.

    :param root: Folder of the sensor modality, containing the phase folders.
    :param sensor: Name of the sensor.
    :param resolution: Block length in seconds.
    :param label_root: Optional folder of the label modality, used to record the
        first labelled perturbation.
    :return: List with one dictionary per experiment, containing the keys of
        KEYS, whether the experiment is anomalous ('anomalous'), the block means
        ('x'), the block length in minutes ('dt'), the start of the operation
        phase ('startup_end'), the end of the experiment ('end') and the first
        time labelled 1 or 2 ('perturbation'), all in minutes since the start
        of the start-up phase, as well as the largest gap of the recording
        ('gap') and the longest interpolated stretch of the sensor
        ('interpolated'), both in seconds.
    """
    labels = {} if label_root is None else find_experiments(label_root)
    runs = []
    for key, files in find_experiments(root).items():
        data = load_experiment(files, columns=["Time", sensor])
        time = (data["time"] - data["time"].iloc[0]) / 60
        operation = data["phase"] == "Operation"
        run = {**dict(zip(KEYS, key)), "x": prepare(data, sensor, resolution),
               "dt": resolution / 60, "end": time.iloc[-1] + 1 / 60,
               "anomalous": any(s in key[2].lower() for s in ("anormal", "abnormal", "abormal")),
               "startup_end": time[operation].iloc[0] if operation.any() else np.nan,
               "perturbation": np.nan, "gap": data.attrs["gap"],
               "interpolated": interpolated(data[sensor].to_numpy())}
        if key in labels:
            hit = attach_labels(data, labels[key])["label"].isin([1, 2]).to_numpy()
            run["perturbation"] = time.iloc[np.argmax(hit)] if hit.any() else np.nan
        runs.append(run)

    return runs


def certify_window_mean(X: np.ndarray, est: dict, Delta: float, delta: float,
                        alpha: float = 0.05, procedure: str = "conservative",
                        two_sided: bool = True, chunk: int = 2048) -> dict:
    """
    Sequential certification of a window I of length delta with
    |mu(s) - g_I| <= Delta for all s in I, where g_I denotes the mean of mu over
    I, estimated by the mean of the observations in I (level case with the
    window mean as reference). Both procedures certify I if
    max_{s in I} (|mu_hat(s) - g_hat_I| + r(s)) <= Delta. For Procedure 1
    ('conservative'), r(s) = c kappa ||w|| sigma_hat(s) with the critical value
    c of the level case. For Procedure 2 ('localized'), r(s) =
    min(phi, gamma_F(V(s)) kappa ||w|| sigma_hat(s)) on the contact set and phi
    elsewhere, with phi = Delta h / delta. This is equivalent to requiring that
    the window is admissible (all deviations at most Delta + phi) and that all
    points with ||mu_hat(s) - g_hat_I| - Delta| <= phi pass the test with
    threshold gamma_F(V(s)). The contact set is the union of these points over
    all admissible windows, and the exposure clock V counts each of its
    components (no merging, since the sign of the deviation may differ between
    windows). For the same reason, a point may lie above the reference of one
    window and below that of another, and both tails are calibrated by default:
    c is the critical value with rho = 2, and gamma_F spends alpha / 2 for each
    sign.

    :param X: Time series of length n (zeros after the last observation).
    :param est: Output of estimators.estimate in the level case, with
        NaN after the last observation.
    :param Delta: Tolerance for the deviation from the window mean.
    :param delta: Minimal duration on the [0, 1] scale.
    :param alpha: Level.
    :param procedure: Either 'conservative' (Procedure 1) or 'localized'
        (Procedure 2).
    :param two_sided: If True, calibrate both tails (level alpha / 2 for each
        sign); if False, use the one-sided calibration with level alpha.
    :param chunk: Number of time points processed at once for the contact set.
    :return: Dictionary containing the start index of the first certified window
        ('index', -1 if there is none), the window size ('size'), the stopping
        time on the [0, 1] scale ('u_hat', inf if there is none), the margin r
        ('margin'), the upper bound max_{s in I} (|mu_hat(s) - g_hat_I| + r(s))
        per window start ('bound'), and for Procedure 2 the contact set
        ('contact'), the exposure clock ('clock') and phi.
    :raises ValueError: If procedure is unknown.
    """
    n, h, first = est["n"], est["h"], est["first"]
    size = window_size(n, delta)
    weights = local_quadratic_weights(n, h, 0)
    # sd(mu_hat(s) - window mean) <= kappa ||w|| sigma for all positions s in the window
    kappa = np.sqrt(1 + max(1 - 2 * np.cumsum(weights).min(), 0)
                    / (size * est["se_level"] ** 2))
    scale = kappa * est["se_level"] * est["sigma"]
    level = est["level"]
    S = np.concatenate([[0.], np.cumsum(X)])
    starts = np.arange(n - size + 1)
    mean = (S[starts + size] - S[starts]) / size
    level_per_tail = alpha / 2 if two_sided else alpha
    result = {}

    if procedure == "conservative":
        margin = critical_value(h, (first + 1) / n, level_per_tail) * scale
    elif procedure == "localized":
        phi = Delta * h / delta
        spread = np.maximum(forward_max(level, size)[starts] - mean,
                            mean + forward_max(-level, size)[starts])
        admissible = (starts >= first) & (spread <= Delta + phi)
        # row s: means and admissibility of the windows starting at s - size + 1, ..., s
        means = sliding_window_view(np.concatenate([np.full(size - 1, np.nan), mean,
                                                    np.full(size - 1, np.nan)]), size)
        allowed = sliding_window_view(np.concatenate([np.zeros(size - 1, dtype=bool),
                                                      admissible,
                                                      np.zeros(size - 1, dtype=bool)]), size)
        contact = np.zeros(n, dtype=bool)
        for i in range(0, n, chunk):
            near = np.abs(np.abs(level[i:i + chunk, None] - means[i:i + chunk]) - Delta) <= phi
            contact[i:i + chunk] = (near & allowed[i:i + chunk]).any(axis=1)
        clock = exposure_clock(contact, np.zeros(n), h, merge=False)
        threshold = np.where(contact, spending_threshold(clock, level_per_tail), np.inf)
        margin = np.minimum(phi, threshold * scale)
        result.update(contact=contact, clock=clock, phi=phi)
    else:
        raise ValueError(f"{procedure=} unknown.")

    bound = np.maximum(forward_max(level + margin, size)[starts] - mean,
                       mean + forward_max(margin - level, size)[starts])
    bound[starts < first] = np.inf
    certified = np.concatenate([bound <= Delta, np.zeros(size - 1, dtype=bool)])
    index, u_hat = first_certified(certified, size)
    result.update(index=int(index), size=size, u_hat=float(u_hat), margin=margin, bound=bound)

    return result


def monitor_level(x: np.ndarray, dt: float, horizon: float, Delta: float, delta: float,
                  Delta_c: float, delta_c: float, alpha: float = 0.05,
                  procedure: str = "conservative", two_sided: bool = True) -> dict:
    """
    Monitor one signal on a closed-end design for a stable interval, i.e., a
    window I of length delta with |mu(s) - g_I| <= Delta for all s in I, where
    g_I denotes the mean of mu over I (Procedure 1 or 2, see
    certify_window_mean), and afterwards for relevant changes |mu - b| > Delta_c
    of duration delta_c, where b denotes the mean of the observations in the
    certified window (Procedure 3, case C2). The signal is observed until its
    end or the end of the horizon, whichever comes first.

    :param x: Signal sampled every dt minutes, starting at the start of
        monitoring.
    :param dt: Sampling interval in minutes.
    :param horizon: Monitoring horizon in minutes.
    :param Delta: Tolerance for the deviation from the window mean.
    :param delta: Minimal duration of stable intervals in minutes.
    :param Delta_c: Tolerance for relevant changes.
    :param delta_c: Minimal duration of relevant changes in minutes.
    :param alpha: Level alpha_s = alpha_c.
    :param procedure: Either 'conservative' (Procedure 1) or 'localized'
        (Procedure 2).
    :param two_sided: Calibration of the stability procedures, see
        certify_window_mean.
    :return: Dictionary containing the estimates ('est'), the outputs of
        certify_window_mean ('stability') and of Procedure 3 ('changes'), the
        number of observed values ('observed'), the start index ('index', -1 if
        there is none) and the size of the certified window, and, in minutes
        since the start of x, the start ('t_hat') and the end ('u_hat') of the
        certified window and the first alarm ('v_hat'), inf if there is none.
    """
    n = int(round(horizon / dt))
    observed = min(len(x), n)
    X = np.concatenate([x[:observed], np.zeros(n - observed)])
    est = estimate(X, mode="lvl", **default_tuning(n, delta / horizon))
    for key in ("d", "level", "sigma"):
        est[key][observed:] = np.nan                     # not yet observed

    stability = certify_window_mean(X, est, Delta, delta / horizon, alpha, procedure, two_sided)
    changes = monitor_changes(X, est, stability, Delta_c, delta_c / horizon, alpha, "C2")
    index = stability["index"]

    return {"est": est, "stability": stability, "changes": changes, "observed": observed,
            "index": index, "size": stability["size"],
            "t_hat": (index + 1) * dt if index >= 0 else np.inf,
            "u_hat": stability["u_hat"] * horizon, "v_hat": float(changes["v_hat"]) * horizon}


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    """
    Centred moving average over k values (k odd).

    :param x: Series.
    :param k: Number of values per average.
    :return: Moving averages, NaN where the window is incomplete.
    """
    S = np.concatenate([[0.], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k // 2:len(x) - k // 2] = (S[k:] - S[:-k]) / k

    return out


def settling(x: np.ndarray, dt: float, Delta: float, delta: float,
             smooth: float = 1.) -> tuple[np.ndarray, float]:
    """
    Retrospective evaluation of the stability criterion: maximal deviation of
    the centered moving average of x (over smooth minutes) from its window mean
    on each window of length delta, and the retrospective settling time, i.e.,
    the first end of a window on which this deviation is at most Delta. Uses
    future observations and serves only for the evaluation.

    :param x: Signal sampled every dt minutes, starting at the start of
        monitoring.
    :param dt: Sampling interval in minutes.
    :param Delta: Tolerance for the deviation from the window mean.
    :param delta: Minimal duration of stable intervals in minutes.
    :param smooth: Length of the moving average in minutes.
    :return: Tuple containing the deviations per window start (inf if the window
        is incomplete) and the settling time in minutes since the start of x (inf
        if there is none).
    """
    xs = moving_average(x, 2 * int(round(smooth / dt / 2)) + 1)
    size = int(np.floor(delta / dt + 1e-9)) + 1
    S = np.concatenate([[0.], np.cumsum(np.nan_to_num(xs))])
    starts = np.arange(len(x) - size + 1)
    mean = (S[starts + size] - S[starts]) / size
    deviation = np.maximum(forward_max(xs, size)[starts] - mean,
                           mean + forward_max(-xs, size)[starts])
    settled = deviation <= Delta

    return deviation, (np.argmax(settled) + size) * dt if settled.any() else np.inf


def run_application(runs: list[dict], settings: dict = SETTINGS,
                    procedures: dict = PROCEDURES, design: dict = DESIGN) -> pd.DataFrame:
    """
    Main function for running the data application.

    :param runs: Output of load_runs.
    :param settings: Dictionary mapping names to tolerances (Delta, delta,
        Delta_c, delta_c), see SETTINGS.
    :param procedures: Dictionary mapping names to procedures, see PROCEDURES.
    :param design: Design parameters, see DESIGN.
    :return: DataFrame with one row per experiment, setting and procedure,
        containing the keys of KEYS, whether the experiment is anomalous and
        satisfies the data-quality criteria ('usable'), the tolerances, the start
        of monitoring ('start', in minutes since the start of the start-up phase,
        NaN if monitoring did not start) and, in minutes after the start of
        monitoring, the start of the operation phase ('operation'), the end of
        the experiment ('end'), the retrospective settling time ('settled'), the
        start and end of the certified window ('t_hat', 'u_hat') and the first
        alarm ('v_hat'), inf if there is none, the retrospective deviation from
        the window mean on the certified window ('deviation'), and the
        calibration of the stability procedures ('two_sided').
    """
    rows = []
    for run in runs:
        info = {k: run[k] for k in KEYS + ("anomalous",)} | {"two_sided": design["two_sided"]}
        info["usable"] = (run["gap"] <= design["max_gap"]
                          and run["interpolated"] <= design["max_interpolated"])
        start = monitoring_start(run["x"], design["rise"],
                                 int(round(design["rise_window"] / run["dt"])))
        x = None if start is None else run["x"][start:]
        observed = 0 if x is None else min(len(x), int(round(design["horizon"] / run["dt"])))
        for name, tol in settings.items():
            if x is not None:
                deviation, settled = settling(x[:observed], run["dt"], tol["Delta"],
                                              tol["delta"], design["smooth"])
            for p, procedure in procedures.items():
                row = {**info, "setting": name, "procedure": p, **tol, "start": np.nan}
                if x is not None:
                    t0 = start * run["dt"]
                    res = monitor_level(x, run["dt"], design["horizon"], **tol,
                                        alpha=design["alpha"], procedure=procedure,
                                        two_sided=design["two_sided"])
                    row |= {"start": t0, "operation": run["startup_end"] - t0,
                            "end": run["end"] - t0, "settled": settled,
                            **{k: res[k] for k in ("t_hat", "u_hat", "v_hat")},
                            "deviation": deviation[res["index"]] if res["index"] >= 0 else np.nan}
                rows.append(row)

    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, setting: str = "main") -> pd.DataFrame:
    """
    Summary of the data application per mixture and procedure for the
    experiments satisfying the data-quality criteria. Times in minutes after the
    arrival of the vapor at the top of the column. A decision is premature if
    the operators start before the column has settled, or if a procedure
    certifies a window on which the smoothed temperature leaves +-Delta around
    its window mean, both judged retrospectively.

    :param results: Output of run_application, e.g., read from the result file.
    :param setting: Setting to summarize.
    :return: DataFrame with one row per mixture and procedure, containing the
        numbers of analyzed ('experiments') and excluded experiments
        ('excluded'), the median start of the operation phase ('operators') and
        the number of premature starts ('premature'), which do not depend on the
        procedure, the number of certified experiments ('certified'), the median
        certification time ('certification'), the number of certifications
        before the operators' start ('earlier'), the number of premature
        certifications ('violations') and the number of certified experiments
        with a relevant change afterwards ('changes').
    """
    df = results[results["setting"] == setting]
    analyzed = df["usable"].astype(bool) & np.isfinite(df["start"])
    excluded = (~analyzed).groupby([df["system"], df["procedure"]]).sum()
    df = df[analyzed]
    certified = np.isfinite(df["u_hat"])
    df = df.assign(certified=certified, premature=df["operation"] < df["settled"],
                   certification=df["u_hat"].where(certified),
                   earlier=df["u_hat"] < df["operation"],
                   violation=df["deviation"] > df["Delta"],
                   changes=certified & np.isfinite(df["v_hat"]))
    order = {s: i for i, s in enumerate([*SYSTEMS, *sorted(set(df["system"]) - set(SYSTEMS))])}

    return (df.groupby(["system", "procedure"])
            .agg(experiments=("experiment", "size"), operators=("operation", "median"),
                 premature=("premature", "sum"), certified=("certified", "sum"),
                 certification=("certification", "median"), earlier=("earlier", "sum"),
                 violations=("violation", "sum"), changes=("changes", "sum"))
            .join(excluded.rename("excluded"), how="outer").fillna({"experiments": 0, "excluded": 0})
            .sort_index(key=lambda idx: idx.map(lambda s: order.get(s, s))))


def _num(x: float, digits: int = 1) -> str:
    """Format a number for LaTeX, '--' if it is not finite."""
    if not np.isfinite(x):
        return "--"
    return f"$-${abs(x):.{digits}f}" if x < 0 else f"{x:.{digits}f}"


def _label(system: str) -> str:
    """Name of a mixture."""
    return SYSTEMS.get(system, system.replace("_", r"\_"))


def table_application(results: pd.DataFrame, setting: str = "main",
                      label: str = "tab:distillation", reference: str | None = None) -> str:
    """
    LaTeX table (booktabs) of the data application with one block per mixture
    and one row per decision rule (operators, P1, P2): number of decisions
    (starts of the operation phase or certifications), median decision time,
    number of certifications before the operators' start, number of premature
    decisions and number of relevant changes after the certification.

    :param results: Output of run_application, e.g., read from the result file.
    :param setting: Setting to report.
    :param label: Label of the table.
    :param reference: Label of a table with the full caption; if given, the
        caption only states the tolerance and refers to that table.
    :return: LaTeX code.
    """
    summary = summarize(results, setting)
    tol = results.loc[results["setting"] == setting].iloc[0]
    rows = []
    for j, (system, block) in enumerate(summary.groupby(level="system", sort=False)):
        first = block.iloc[0]
        rows += [r"\addlinespace"] * (j > 0) + [rf"\multicolumn{{6}}{{l}}{{\textit{{{_label(system)}}}}} \\"]
        rows.append("Operators & " + " & ".join([f"{first['experiments']:.0f}", _num(first["operators"]),
                                                 "--", f"{first['premature']:.0f}", "--"]) + r" \\")
        for (_, procedure), s in block.iterrows():
            rows.append(f"{procedure} & " + " & ".join([f"{s['certified']:.0f}", _num(s["certification"]),
                                                        f"{s['earlier']:.0f}", f"{s['violations']:.0f}",
                                                        f"{s['changes']:.0f}"]) + r" \\")
    if reference is None:
        caption = (rf"Batch distillation, $\Delta={tol['Delta']:g}$\,K: numbers of decisions (start of the "
                   r"operation phase or certification), median decision times in min after the arrival of "
                   r"the vapor, and numbers of certifications before the operators' start, of premature "
                   r"decisions and of relevant changes after the certification.")
    else:
        caption = rf"As Table~\ref{{{reference}}}, but for $\Delta={tol['Delta']:g}$\,K."

    return "\n".join([r"\begin{table}[htbp]", r"\centering", r"\small", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", r"\begin{tabular}{lccccc}", r"\toprule",
                      r" & Decisions & Time & Earlier & Premature & Changes \\", r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def representative(results: pd.DataFrame, early: float = 15.) -> tuple:
    """
    Representative experiment of the mixture with the most experiments: among
    the fault-free experiments certified before the operators' start whose
    first relevant change occurs more than early minutes after the
    certification (or, failing that, among all certified experiments), the one
    whose certification time is closest to the median of all certified
    experiments of this mixture.

    :param results: Rows of the output of run_application for one setting and
        procedure.
    :param early: Minimal time between the certification and the first relevant
        change in minutes.
    :return: Key (system, operating point, experiment).
    """
    sub = results[results["system"] == results["system"].value_counts().idxmax()]
    certified = sub[np.isfinite(sub["u_hat"])]
    if certified.empty:
        return tuple(sub.iloc[0][list(KEYS)])
    normal = ~certified["anomalous"].astype(bool)
    earlier = certified["u_hat"] < certified["operation"]
    later = np.isfinite(certified["v_hat"]) & (certified["v_hat"] - certified["u_hat"] > early)
    pool = next(p for p in (certified[normal & earlier & later], certified[normal & earlier],
                            certified) if len(p))
    best = (pool["u_hat"] - certified["u_hat"].median()).abs().idxmin()

    return tuple(pool.loc[best, list(KEYS)])


def figure_application(runs: list[dict], results: pd.DataFrame, path: str | Path,
                       setting: str = "main", procedure: str = "P2",
                       example: tuple | None = None, design: dict = DESIGN,
                       unit: str = r"$^\circ$C") -> tuple:
    """
    Figure of the data application with times relative to the arrival of the
    vapor at the top of the column: (a) start-up of one experiment with the
    one-sided estimate of the level and the margin r of the procedure, the
    certified window with its mean +- Delta, the retrospective settling time and
    the start of the operation phase; (b) the whole experiment with b +- Delta_c
    after the certification and the first alarm; (c) empirical distribution
    functions of the start of the operation phase and of the certifications by
    both procedures relative to the retrospective settling time for all
    analyzed experiments.

    :param runs: Output of load_runs.
    :param results: Output of run_application, e.g., read from the result file.
    :param path: Output path.
    :param setting: Setting to show.
    :param procedure: Procedure shown in (a) and (b), 'P1' or 'P2'.
    :param example: Key of the experiment in (a) and (b), see representative.
    :param design: Design parameters, see DESIGN.
    :param unit: Unit of the temperature.
    :return: Key of the experiment in (a) and (b).
    """
    res_all = results[(results["setting"] == setting) & results["usable"].astype(bool)
                      & np.isfinite(results["start"])]
    res = res_all[res_all["procedure"] == procedure]
    example = representative(res) if example is None else tuple(example)
    run = next(r for r in runs if tuple(r[k] for k in KEYS) == example)
    row = res.set_index(list(KEYS)).loc[[example]].iloc[0]
    tol = {k: row[k] for k in ("Delta", "delta", "Delta_c", "delta_c")}
    dt, start = run["dt"], int(round(row["start"] / run["dt"]))
    mon = monitor_level(run["x"][start:], dt, design["horizon"], **tol, alpha=design["alpha"],
                        procedure=PROCEDURES[procedure], two_sided=design["two_sided"])
    obs, b = mon["observed"], mon["changes"]["baseline"]
    t = np.arange(1, obs + 1) * dt
    level = mon["est"]["level"][:obs]
    t_all = (np.arange(len(run["x"])) + 1) * dt - row["start"]

    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(6.5, 3.9))
        grid = fig.add_gridspec(2, 2, width_ratios=(1.7, 1), hspace=0.45, wspace=0.28)
        ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
        ax_c = fig.add_subplot(grid[:, 1])

        right = max(row["u_hat"], row["operation"]) + 8
        ax_a.plot(t_all, run["x"], color=MUTED, lw=0.5, label="T705")
        ax_a.plot(t, level, color=BLUE, lw=0.8, label="one-sided estimate")
        if np.isfinite(row["u_hat"]):
            ax_a.add_patch(Rectangle((row["t_hat"], b - tol["Delta"]), row["u_hat"] - row["t_hat"],
                                     2 * tol["Delta"], fill=False, ec=INK, lw=0.8,
                                     label=rf"window certified by {procedure}, mean $\pm\Delta$"))
        ax_a.axvline(row["settled"], color=INK2, lw=0.8, ls="--", label="settled (retrospective)")
        ax_a.set(xlim=(-2, right), ylim=(b - 5 * tol["Delta"], b + 3 * tol["Delta"]),
                 ylabel=f"T705 [{unit}]")
        ax_a.set_title("(a) start-up of one experiment", loc="left")

        ax_b.plot(t_all, run["x"], color=INK, lw=0.6)
        if np.isfinite(row["u_hat"]):
            ax_b.axvspan(row["t_hat"], row["u_hat"], color=HAIR, lw=0)
            for sign in (-1, 1):
                ax_b.plot([row["u_hat"], row["end"]], [b + sign * tol["Delta_c"]] * 2, color=ORANGE,
                          lw=0.7, ls="--", label=r"$b\pm\Delta_c$" if sign > 0 else None)
        if np.isfinite(row["v_hat"]):
            ax_b.axvline(row["v_hat"], color=ORANGE, lw=1.1, label="alarm")
        ax_b.set(xlim=(-2, row["end"]), ylim=(b - 4 * tol["Delta_c"], b + 4 * tol["Delta_c"]),
                 xlabel="time after the arrival of the vapor [min]", ylabel=f"T705 [{unit}]")
        ax_b.set_title("(b) whole experiment", loc="left")
        for ax in (ax_a, ax_b):
            ax.axvline(row["operation"], color=INK2, lw=0.8, ls=":",
                       label="start of operation" if ax is ax_a else None)
        handles, labels = zip(*[(h, l) for ax in (ax_a, ax_b)
                                for h, l in zip(*ax.get_legend_handles_labels())])
        fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07),
                   handlelength=1.6, columnspacing=1.)

        ax_c.axvline(0, color=HAIR, lw=0.8)
        operators = res_all[res_all["procedure"] == procedure]
        curves = [("start of operation", operators["operation"] - operators["settled"], INK2, "--")]
        for p, color, ls in (("P1", AQUA, "-."), ("P2", BLUE, "-")):
            sub = res_all[res_all["procedure"] == p]
            if len(sub):
                curves.append((f"certification, {p}", sub["u_hat"] - sub["settled"], color, ls))
        for name, values, color, ls in curves:
            delay = np.sort(values.to_numpy())
            share = np.arange(1, len(delay) + 1) / len(delay)
            finite = np.isfinite(delay)
            ax_c.step(delay[finite], share[finite], where="post", color=color, ls=ls, lw=1.,
                      label=name)
        ax_c.text(-1, 0.97, "premature", ha="right", va="top", color=INK2, fontsize=7)
        ax_c.set(xlim=(-15, 60), ylim=(0, 1), xlabel="time after settling [min]",
                 ylabel="share of experiments")
        ax_c.set_title("(c) all analyzed experiments", loc="left")
        ax_c.legend(loc="lower right")
        fig.savefig(path)
        plt.close(fig)

    return example


if __name__ == '__main__':
    # folder of the sensor modality (adapt or pass as first argument)
    root = Path(r"data\01_Batch_Distillation_Plant_M-202210_Timeseries_Sensors")
    out = Path("results_distillation")
    out.mkdir(exist_ok=True)
    print(f"Sensor data: {root.resolve()}")

    overview = inventory(root)
    overview.to_csv(out / "inventory_sensors.csv", index=False)
    print(overview.groupby("phase")[["rows", "median_step", "max_step", "missing",
                                     "resolution"]].max())

    runs = load_runs(root, resolution=DESIGN["resolution"])
    run_application(runs).to_csv(out / "results_distillation.csv", index=False)

    results = pd.read_csv(out / "results_distillation.csv")
    for setting, tol in SETTINGS.items():
        print(f"\nDelta = {tol['Delta']:g} K:\n", summarize(results, setting).round(1).to_string())
    (out / "table_distillation.tex").write_text(table_application(results, "main"),
                                                encoding="utf-8")
    (out / "table_distillation_appendix.tex").write_text(
        table_application(results, "appendix", label="tab:distillation_appendix",
                          reference="tab:distillation"), encoding="utf-8")
    example = figure_application(runs, results, out / "fig_distillation.pdf")
    print(f"Example in the figure: {_label(example[0])}, {example[1]}, {example[2]}.")
    print(f"Results, tables and figure written to {out.resolve()}.")
