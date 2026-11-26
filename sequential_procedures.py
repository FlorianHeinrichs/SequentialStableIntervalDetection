#
# procedures.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-11-12 (covering bound: critical value tilde c_n = min(c_bar_n, c_delta)
#       for Procedures 1 and 2, spending thresholds of Procedure 2 as an option
#       for window-dependent references, covering bound for change windows in
#       case C1)
# Author: Florian Heinrichs
#
# Sequential certification of stable intervals (Procedures 1 and 2) and of
# relevant changes after stabilization (Procedure 3). All procedures are
# applied to the frozen path of one-sided estimates. Since no quantity is
# revised after it has been computed (Lemma 4), evaluating the procedures on a
# complete path yields the same decisions as monitoring in real time.
#
# Time series are stored column-wise, i.e., arrays have shape (n,) or
# (n, n_samples). Observation i (0-based) corresponds to time (i + 1) / n, and
# the window [t, t + delta] starting at observation i covers the observations
# i, ..., i + floor(n delta).

from typing import Literal

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.stats import norm

from estimators import (causal_filter, estimate, kernel_constants, 
                        local_quadratic_weights)

Procedure = Literal["conservative", "localized"]
Calibration = Literal["rice", "simulated", "spending"]
Spending = Literal["rational", "log"]
ChangeCase = Literal["C1", "C2"]


def forward_max(x: np.ndarray, size: int, fill: float = np.inf) -> np.ndarray:
    """
    Calculate max(x[i], ..., x[i + size - 1]) along the time axis. Missing
    values and windows exceeding the end of the series are replaced by fill.

    :param x: Array of shape (n,) or (n, n_samples).
    :param size: Number of observations per window.
    :param fill: Value used for missing values and beyond the end.
    :return: Array of window maxima with the shape of x.
    """
    x = np.where(np.isnan(x), fill, x)

    return maximum_filter1d(x, size, axis=0, mode="constant", cval=fill,
                            origin=-(size // 2))


def window_size(n: int, delta: float) -> int:
    """
    Number of observations in a window [t, t + delta].

    :param n: Number of observations.
    :param delta: Window length on the [0, 1] scale.
    :return: Window size floor(n delta) + 1.
    """
    return int(np.floor(n * delta + 1e-9)) + 1


def critical_value(h: float, gamma: float, alpha: float, j: int = 0,
                   rho: int = 1) -> float:
    """
    Critical value sqrt(2 log(rho {1 + W_n([gamma, 1])} / alpha)) of (6) and (10),
    where W_n(A) = Lambda lambda(A) / (2 pi h_n) denotes the exposure.

    :param h: Bandwidth h_n on the [0, 1] scale.
    :param gamma: Start gamma_n of monitoring.
    :param alpha: Level.
    :param j: Order of the derivative of the equivalent kernel.
    :param rho: Factor rho = 1 (one-sided) or rho = 2 (two-sided).
    :return: Critical value.
    """
    lam = kernel_constants(j)[1]

    return float(np.sqrt(2 * np.log(rho * (1 + lam * (1 - gamma) / (2 * np.pi * h))
                                    / alpha)))


def covering_number(n: int, delta: float, first: int) -> float:
    """
    Number J_delta = 2 ceil((1 - gamma_n) / delta) of points that meet every
    window [t, t + delta], t >= gamma_n, intersecting a given closed set
    (Lemma 3), where gamma_n = (first + 1) / n. On the grid, a window spans
    floor(n delta) steps, which is used in place of n delta.

    :param n: Number of observations.
    :param delta: Window length on the [0, 1] scale.
    :param first: Index of the first monitored observation.
    :return: J_delta, or inf if the window spans no step.
    """
    steps = np.floor(n * delta + 1e-9)
    if steps <= 0:
        return np.inf

    return 2. * np.ceil((n - first - 1) / steps)


def covering_critical_value(n: int, delta: float, first: int, alpha: float) -> float:
    """
    Critical value c_delta = Phi_bar^{-1}(alpha / J_delta) of the covering bound,
    see (7) and Lemma 3.

    :param n: Number of observations.
    :param delta: Window length on the [0, 1] scale.
    :param first: Index of the first monitored observation.
    :param alpha: Level.
    :return: Critical value, inf if delta = 0.
    """
    K = covering_number(n, delta, first)

    return float(norm.isf(alpha / K)) if np.isfinite(K) else np.inf


def simulated_critical_value(n: int, h: float, first: int, alpha: float, j: int = 0,
                             n_sim: int = 2_000, seed: int | None = None) -> float:
    """
    Simulated (1 - alpha)-quantile of the maximum of the standardized one-sided
    estimator applied to white noise, see Remark 1.

    :param n: Number of observations.
    :param h: Bandwidth h_n on the [0, 1] scale.
    :param first: Index of the first monitored observation.
    :param alpha: Level.
    :param j: Order of the estimated derivative.
    :param n_sim: Number of simulated paths.
    :param seed: Random seed.
    :return: Simulated critical value.
    """
    weights = local_quadratic_weights(n, h, j)
    noise = np.random.default_rng(seed).standard_normal((n, n_sim))
    Z = causal_filter(noise, weights)[first:] / np.linalg.norm(weights)

    return float(np.quantile(Z.max(axis=0), 1 - alpha))


def spending_threshold(V: np.ndarray, alpha: float, spending: Spending = "rational",
                       omega: float = 1.) -> np.ndarray:
    """
    Thresholds gamma_F(V) = sqrt(2 log^+(1 / F'(V))) for the spending functions
    F(v) = alpha v / (omega + v) ('rational') and F(v) = alpha {1 - 1 / log(e + v)}
    ('log'), see Remark 2.

    :param V: Values of the exposure clock.
    :param alpha: Level.
    :param spending: Spending function, either 'rational' or 'log'.
    :param omega: Parameter of the rational spending function.
    :return: Thresholds as NumPy array.
    :raises ValueError: If the spending function is unknown.
    """
    if spending == "rational":
        dF = alpha * omega / (omega + V) ** 2
    elif spending == "log":
        dF = alpha / ((np.e + V) * np.log(np.e + V) ** 2)
    else:
        raise ValueError(f"{spending=} unknown.")

    return np.sqrt(2 * np.maximum(-np.log(dF), 0))


def contact_set(d: np.ndarray, Delta: float, phi: float,
                size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimated sets P(phi), W(phi) and the contact set E(phi) of Section 2.4.

    :param d: Estimated signal, NaN where not available.
    :param Delta: Tolerance.
    :param phi: Localization parameter phi_n.
    :param size: Number of observations per window.
    :return: Boolean arrays P (points), W (window starts) and E (points).
    """
    P = np.abs(np.abs(d) - Delta) <= phi
    W = forward_max(np.abs(d), size) <= Delta + phi
    covered = forward_max(W[::-1].astype(float), size, fill=0.)[::-1] > 0

    return P, W, P & covered


def exposure_clock(E: np.ndarray, d: np.ndarray, h: float, j: int = 0,
                   merge: bool = True) -> np.ndarray:
    """
    Exposure clock V_n(s) = sum_{k : a_k <= s} iota_k + W_n(E cap [gamma_n, s)),
    where a_k denote the starting points of the components of E. The first start
    increases the clock by one. If merge=True, every further start increases it
    by the minimum of one and the exposure of the gap to the previous component,
    if d has the same sign on both components, and by one otherwise. If
    merge=False, every start increases the clock by one.

    :param E: Boolean array indicating the (estimated) contact set.
    :param d: Estimated signal with the shape of E.
    :param h: Bandwidth h_n on the [0, 1] scale.
    :param j: Order of the derivative of the equivalent kernel.
    :param merge: Whether nearby components with the same sign are merged.
    :return: Clock values with the shape of E (meaningful on E only).
    """
    n = len(E)
    rate = kernel_constants(j)[1] / (2 * np.pi * h * n)
    prev = np.concatenate([np.zeros_like(E[:1]), E[:-1]])
    iota = np.ones(E.shape)

    if merge:
        idx = np.arange(n).reshape((-1,) + (1,) * (E.ndim - 1))
        last = np.maximum.accumulate(np.where(prev, idx - 1, -1), axis=0)  # last point of E before i
        sign = np.sign(np.nan_to_num(d))
        same = (last >= 0) & (np.take_along_axis(sign, np.maximum(last, 0), axis=0) == sign)
        iota = np.where(same, np.minimum(1., rate * (idx - last - 1)), 1.)

    return np.cumsum((E & ~prev) * iota, axis=0) + rate * (np.cumsum(E, axis=0) - E)


def first_certified(certified: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Determine the first certified window and its decision time.

    :param certified: Boolean array indicating certified window starts.
    :param size: Number of observations per window.
    :return: Tuple containing the start index of the first certified window
        (-1 if there is none) and its decision time (inf if there is none).
    """
    n = len(certified)
    found = certified.any(axis=0)
    index = np.where(found, certified.argmax(axis=0), -1)
    time = np.where(found, (index + size) / n, np.inf)

    return index, time


def monitor_stability(est: dict, Delta: float, delta: float, alpha: float = 0.05,
                      procedure: Procedure = "conservative",
                      calibration: Calibration = "rice", critical: float | None = None,
                      covering: bool = True, phi: float | None = None,
                      spending: Spending = "rational", omega: float = 1.,
                      merge: bool = True, n_sim: int = 2_000,
                      seed: int | None = None) -> dict:
    """
    Sequential certification of stable intervals by Procedure 1 (conservative)
    or Procedure 2 (localized).

    :param est: Output of sequential_estimators.estimate.
    :param Delta: Tolerance Delta.
    :param delta: Minimal duration delta on the [0, 1] scale.
    :param alpha: Level.
    :param procedure: Either 'conservative' (Procedure 1) or 'localized'
        (Procedure 2).
    :param calibration: Either 'rice' for the critical value (6), 'simulated'
        for the simulated quantile of Remark 1, or, for Procedure 2, 'spending'
        for the spending thresholds (8) along the exposure clock. With 'rice'
        and 'simulated', Procedure 2 uses the critical value of Procedure 1 as
        a constant threshold on the contact set (covering thresholds).
    :param critical: Precomputed critical value, which overrides calibration
        and covering (not used with calibration='spending').
    :param covering: Whether the critical value is replaced by its minimum with
        the covering critical value c_delta, see (7). This requires a reference
        that does not depend on the window.
    :param phi: Localization parameter phi_n of Procedure 2. By default,
        phi_n = Delta h_n / delta, i.e., (Delta / 2) (n / 1000)^(-1/6) for the
        default tuning, such that phi_n -> 0, phi_n = O(h_n) and
        sqrt(|log h_n|) = o(r_n phi_n).
    :param spending: Spending function, 'rational' or 'log' (Remark 2).
    :param omega: Parameter of the rational spending function.
    :param merge: Whether the exposure clock merges nearby components.
    :param n_sim: Number of simulated paths if calibration='simulated'.
    :param seed: Random seed if calibration='simulated'.
    :return: Dictionary containing the studentized signal 'T', the boolean
        array 'certified' of certified window starts, the start index 'index'
        and time 't_hat' of the first certified window, the stopping time
        'u_hat' (inf if no window is certified), and the thresholds.
    :raises ValueError: If procedure or calibration is unknown, or if the
        spending thresholds are requested for Procedure 1.
    """
    n, h, first = est["n"], est["h"], est["first"]
    j = 0 if est["mode"] == "lvl" else 1
    size = window_size(n, delta)
    T = (np.abs(est["d"]) - Delta) / (est["se"] * est["sigma"])
    T[:first] = np.nan
    result = {}

    if calibration == "spending":
        if procedure != "localized":
            raise ValueError("Spending thresholds require procedure='localized'.")
    elif critical is not None:
        c = critical
    elif calibration in ("rice", "simulated"):
        c = (critical_value(h, (first + 1) / n, alpha, j) if calibration == "rice"
             else simulated_critical_value(n, h, first, alpha, j, n_sim, seed))
        if covering:
            c = min(c, covering_critical_value(n, delta, first, alpha))
    else:
        raise ValueError(f"{calibration=} unknown.")

    if procedure == "conservative":
        threshold, checked, admissible = c, True, True
    elif procedure == "localized":
        phi = Delta * h / delta if phi is None else phi
        d = np.where(np.isnan(T), np.nan, est["d"])
        checked, admissible, E = contact_set(d, Delta, phi, size)
        if calibration == "spending":
            V = exposure_clock(E, d, h, j, merge)
            threshold = np.where(E, spending_threshold(V, alpha, spending, omega), np.inf)
            result.update(clock=V)
        else:
            threshold = np.where(E, c, np.inf)
        result.update(contact_set=E, phi=phi)
    else:
        raise ValueError(f"{procedure=} unknown.")

    violation = checked & ~(T < -threshold)
    certified = admissible & (forward_max(violation.astype(float), size, fill=1.) == 0)
    index, u_hat = first_certified(certified, size)

    result.update(T=T, certified=certified, index=index, u_hat=u_hat,
                  t_hat=np.where(index >= 0, (index + 1) / n, np.inf),
                  threshold=threshold, size=size)

    return result


def window_mean(X: np.ndarray, start: np.ndarray, size: int) -> np.ndarray:
    """
    Calculate the means of X over the windows starting at the given indices.

    :param X: Time series of shape (n,) or (n, n_samples).
    :param start: Start index per time series, -1 if there is no window.
    :param size: Number of observations per window.
    :return: Window means, NaN if there is no window.
    """
    S = np.concatenate([np.zeros_like(X[:1]), np.cumsum(X, axis=0)])
    idx = np.maximum(start, 0)[None]
    total = (np.take_along_axis(S, idx + size, axis=0)
             - np.take_along_axis(S, idx, axis=0))[0]

    return np.where(start >= 0, total / size, np.nan)


def monitor_changes(X: np.ndarray, est: dict, stability: dict, Delta_c: float,
                    delta_c: float, alpha: float = 0.05,
                    case: ChangeCase = "C1", covering: bool = True) -> dict:
    """
    Sequential certification of relevant changes after stabilization by
    Procedure 3.

    :param X: Time series of shape (n,) or (n, n_samples).
    :param est: Output of sequential_estimators.estimate.
    :param stability: Output of monitor_stability.
    :param Delta_c: Change tolerance Delta_c.
    :param delta_c: Minimal duration delta_c of relevant changes.
    :param alpha: Level alpha_c.
    :param case: Either 'C1' (e = d) or 'C2' (e = mu - b(t_hat)).
    :param covering: Whether, in case C1, the critical value (10) is replaced by
        its minimum with the covering critical value for windows of length
        delta_c. In case C2, the baseline is random and the covering bound does
        not apply.
    :return: Dictionary containing the studentized change signal 'T_c', the
        boolean array 'certified' of certified change windows, the start index
        'index' of the first certified change window, the alarm time 'v_hat'
        (inf if there is no alarm), the critical value, and the baseline.
    :raises ValueError: If case is neither 'C1' nor 'C2'.
    """
    X = np.asarray(X, dtype=float)
    n, first = est["n"], est["first"]
    size = window_size(n, delta_c)
    j, rho, baseline = (0 if est["mode"] == "lvl" else 1), 1, None

    if case == "C1":
        e, se = est["d"], est["se"]
    elif case == "C2":
        baseline = window_mean(X, np.asarray(stability["index"]), stability["size"])
        e, se, j, rho = est["level"] - baseline, est["se_level"], 0, 2
    else:
        raise ValueError(f"{case=} unknown.")

    T_c = (np.abs(e) - Delta_c) / (se * est["sigma"])
    threshold = critical_value(est["h"], (first + 1) / n, alpha, j, rho)
    if covering and case == "C1":
        threshold = min(threshold, covering_critical_value(n, delta_c, first, alpha))

    stop = np.where(np.isfinite(stability["u_hat"]), stability["index"]
                    + stability["size"] - 1, n)
    after = np.arange(n).reshape((-1,) + (1,) * (X.ndim - 1)) >= stop
    certified = after & (-forward_max(-T_c, size) > threshold)
    index, v_hat = first_certified(certified, size)

    return {"T_c": T_c, "certified": certified, "index": index, "v_hat": v_hat,
            "threshold": threshold, "baseline": baseline, "size": size}


def _sanity_check_sequential(seed: int = 123) -> None:
    """
    Run functional checks of the estimators and procedures.

    :param seed: Random seed used for reproducibility.
    :return: None.
    """
    rng = np.random.default_rng(seed)

    # 1. One-sided local quadratic estimators reproduce quadratic polynomials.
    n, h = 500, 0.1
    t = np.arange(1, n + 1) / n
    p = 1 + 2 * t - 3 * t ** 2
    first = int(n * h)
    level = causal_filter(p, local_quadratic_weights(n, h, 0))
    slope = causal_filter(p, local_quadratic_weights(n, h, 1))
    np.testing.assert_allclose(level[first:], p[first:], atol=1e-10)
    np.testing.assert_allclose(slope[first:], (2 - 6 * t)[first:], atol=1e-8)

    # 2. Window maxima and window sizes.
    np.testing.assert_array_equal(forward_max(np.arange(5.), 2),
                                  np.array([1., 2., 3., 4., np.inf]))
    assert window_size(100, 0.1) == 11

    # 3. Long-run variance: consistency, and second-order differences remove trends.
    n = 20_000
    X = rng.standard_normal((n, 4))
    trend = 300 * np.arange(1, n + 1)[:, None] / n
    lrv = np.nanmean(estimate(X, h=0.05, tau=0.2, m=20)["sigma"] ** 2)
    lrv1 = np.nanmean(estimate(X + trend, h=0.05, tau=0.2, m=20, order=1)["sigma"] ** 2)
    lrv2 = np.nanmean(estimate(X + trend, h=0.05, tau=0.2, m=20, order=2)["sigma"] ** 2)
    assert abs(lrv - 1) < 0.05 and abs(lrv2 - 1) < 0.05 and lrv1 > 1.5

    # 4. Thresholds of the spending function F(v) = alpha v / (1 + v).
    np.testing.assert_allclose(spending_threshold(np.array(1.), 0.05),
                               np.sqrt(2 * np.log(4 / 0.05)))

    # 5. Exposure clock: the second component follows after a gap of two points
    #    with the same sign, the third one after a sign change.
    E = np.isin(np.arange(20), [2, 3, 6, 7, 10])
    d = np.where(np.arange(20) < 8, 1., -1.)
    rate = kernel_constants(0)[1] / (2 * np.pi * 0.5 * 20)
    V = exposure_clock(E, d, 0.5)
    np.testing.assert_allclose(V[[2, 3, 6, 7, 10]],
                               [1, 1 + rate, 1 + 4 * rate, 1 + 5 * rate, 2 + 6 * rate])
    np.testing.assert_allclose(exposure_clock(E, d, 0.5, merge=False)[[6, 10]],
                               [2 + 2 * rate, 3 + 4 * rate])

    # 6. Procedures on a deterministic path: |d| = 5 before and 0 after i = 50.
    n, size = 100, window_size(100, 0.1)
    d = np.where(np.arange(n) < 50, 5., 0.)
    est = {"d": d, "level": d, "sigma": np.ones(n), "se": 1., "se_level": 1.,
           "first": 0, "n": n, "h": 0.05, "mode": "lvl"}
    res = monitor_stability(est, 1., 0.1, critical=0.5)
    assert res["index"] == 50 and np.isclose(res["u_hat"], (50 + size) / n)

    res2 = monitor_stability(est, 1., 0.1, procedure="localized", phi=0.5)
    assert res2["index"] == 50 and not res2["contact_set"].any()

    est_c = dict(est, d=np.where(np.arange(n) < 80, d, 10.))
    res_c = monitor_changes(np.zeros(n), est_c, monitor_stability(est_c, 1., 0.1,
                                                                 critical=0.5),
                            Delta_c=2., delta_c=0.05)
    assert res_c["index"] == 80
    assert np.isclose(res_c["v_hat"], (80 + window_size(n, 0.05)) / n)

    # 7. Constant signal: Procedures 1 and 2 certify the first possible window.
    n, delta = 1000, 0.2
    X = 0.1 * rng.standard_normal((n, 50))
    est = estimate(X, h=0.1, tau=0.1, m=10)
    for kwargs in ({}, {"calibration": "simulated", "n_sim": 200},
                   {"procedure": "localized"},
                   {"procedure": "localized", "calibration": "spending"}):
        res = monitor_stability(est, 1., delta, seed=seed, **kwargs)
        assert np.all(res["index"] == est["first"])

    print("All functional sanity checks passed.")


if __name__ == '__main__':
    _sanity_check_sequential()
