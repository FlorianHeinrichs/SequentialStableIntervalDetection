#
# data.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-10-16
# Author: Florian Heinrichs
#
# Data generation for the simulation study. The error processes and the
# standard deviation functions coincide with those of the retrospective study,
# but are evaluated on the grid i/n, i = 1, ..., n, and are reproducible
# through a random number generator.

import numpy as np
from scipy import signal

MEANS = ("lvl_vshape", "lvl_settling", "lvl_settle_change", "drv_settling",
         "drv_settle_change")
ERRORS = ("iid", "ar", "ma", "loc_stat")
SIGMAS = ("0", "1", "2", "3")


def time_grid(n: int) -> np.ndarray:
    """
    Observation times i/n, i = 1, ..., n.

    :param n: Number of observations.
    :return: Time grid as NumPy array.
    """
    return np.arange(1, n + 1) / n


def smootherstep(x: np.ndarray) -> np.ndarray:
    """
    Smooth step from 0 (x <= 0) to 1 (x >= 1) with two continuous derivatives.

    :param x: Points at which the step is evaluated.
    :return: Function values as NumPy array.
    """
    z = np.clip(x, 0, 1)
    return z ** 3 * (10 - 15 * z + 6 * z ** 2)


def smootherstep_derivative(x: np.ndarray) -> np.ndarray:
    """
    Derivative of smootherstep.

    :param x: Points at which the derivative is evaluated.
    :return: Function values as NumPy array.
    """
    z = np.clip(x, 0, 1)
    return 30 * z ** 2 * (1 - z) ** 2


def mean_function(mean: str, t: np.ndarray,
                  delta: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Mean functions of the simulation study and their signals, i.e., d = mu
    (reference g = 0) in the level case and d = mu' in the derivative case.

    - 'lvl_vshape': V-shaped mean with d_infty = 1, i.e., H_0 holds for
      Delta <= 1, and the contact set consists of two points with linear
      contacts (boundary case of Proposition 2 for Delta = 1).
    - 'lvl_settling': Exponential settling towards the reference, i.e., stable
      intervals exist for all Delta > 0 and u_0 depends on Delta.
    - 'lvl_settle_change': As 'lvl_settling', followed by a level shift of
      size 2 (smooth step on [0.6, 1]).
    - 'drv_settling': Fast decrease followed by slow convergence, with
      d_infty = 1, i.e., H_0 holds for Delta <= 1 (as in the retrospective study).
    - 'drv_settle_change': Saturation towards a constant level, followed by a
      level shift of size 1 (smooth step on [0.75, 0.95]), i.e., a temporary
      increase of the slope up to 9.4.

    :param mean: Name of the mean function.
    :param t: Time points in [0, 1].
    :param delta: Minimal duration of stable intervals.
    :return: Tuple containing mu(t) and d(t).
    :raises ValueError: If the mean function is unknown.
    """
    if mean == "lvl_vshape":
        mu = (t - 0.5) / (delta / 2)
        return mu, mu
    if mean in ("lvl_settling", "lvl_settle_change"):
        mu = 2 * np.exp(-t / 0.1)
        if mean == "lvl_settle_change":
            mu = mu + 2 * smootherstep((t - 0.6) / 0.4)
        return mu, mu
    if mean == "drv_settling":
        c, kappa = 0.1, 6.
        scale = c + (1 - c) * np.exp(-kappa * (1 - delta))
        mu = -c * t - (1 - c) * (1 - np.exp(-kappa * t)) / kappa
        d = -c - (1 - c) * np.exp(-kappa * t)
        return mu / scale, d / scale
    if mean == "drv_settle_change":
        mu = 1 - np.exp(-t / 0.3) + smootherstep((t - 0.75) / 0.2)
        d = np.exp(-t / 0.3) / 0.3 + smootherstep_derivative((t - 0.75) / 0.2) / 0.2
        return mu, d

    raise ValueError(f"{mean=} unknown.")


def sigma_function(sigma: str, t: np.ndarray) -> np.ndarray:
    """
    Standard deviation functions '0' (constant), '1' (increasing), '2'
    (non-monotonic) and '3' (step function).

    :param sigma: Name of the function.
    :param t: Time points in [0, 1].
    :return: Function values as NumPy array.
    :raises ValueError: If the function is unknown.
    """
    if sigma == "0":
        return np.full_like(t, 1 / 2)
    if sigma == "1":
        return 1 / 4 + t / 2
    if sigma == "2":
        return 1 / 2 - np.cos(2 * np.pi * t) / 4
    if sigma == "3":
        return np.where(t < 1 / 2, 1 / 4, 3 / 4)

    raise ValueError(f"{sigma=} unknown.")


def ar_errors(innovations: np.ndarray, a: float, burn_in: int = 100) -> np.ndarray:
    """
    AR(1) process with coefficient a, standardized to unit variance.

    :param innovations: Standardized innovations of shape (n + burn_in, n_samples).
    :param a: Autoregressive coefficient.
    :param burn_in: Number of discarded initial values.
    :return: AR(1) errors of shape (n, n_samples).
    """
    errors = signal.lfilter([1.], [1., -a], innovations, axis=0)[burn_in:]

    return errors * np.sqrt(1 - a ** 2)


def generate_errors(error: str, n: int, n_samples: int,
                    rng: np.random.Generator, burn_in: int = 100) -> np.ndarray:
    """
    Generate standardized errors, i.e., i.i.d. ('iid'), AR(1) ('ar'), MA(1) ('ma')
    or locally stationary errors ('loc_stat'), where the latter mix AR(1)
    processes with normal and uniform innovations with time-varying weights.

    :param error: Type of the errors.
    :param n: Number of observations.
    :param n_samples: Number of independent time series.
    :param rng: Random number generator.
    :param burn_in: Number of discarded initial values of AR processes.
    :return: Errors of shape (n, n_samples).
    :raises ValueError: If the type of errors is unknown.
    """
    if error == "iid":
        return rng.standard_normal((n, n_samples))
    if error == "ar":
        return ar_errors(rng.standard_normal((n + burn_in, n_samples)), 0.5, burn_in)
    if error == "ma":
        eta = rng.standard_normal((n + 1, n_samples))
        return (eta[1:] + 0.5 * eta[:-1]) / np.sqrt(1.25)
    if error == "loc_stat":
        normal = ar_errors(rng.standard_normal((n + burn_in, n_samples)), 0.5, burn_in)
        uniform = ar_errors(rng.uniform(-np.sqrt(3), np.sqrt(3),
                                        (n + burn_in, n_samples)), -0.5, burn_in)
        t = time_grid(n)[:, None]
        a = 1 / 2 - np.cos((1 - np.cos(np.pi * t)) / 2 * np.pi) / 2
        return np.sqrt(a) * normal + np.sqrt(1 - a) * uniform

    raise ValueError(f"{error=} unknown.")


def long_run_sd(error: str, sigma: str, t: np.ndarray, std: float = 1.) -> np.ndarray:
    """
    True local long-run standard deviation of std * sigma(t) * eps_t for the
    errors of generate_errors. The standardized AR(1) process with coefficient a
    has long-run variance (1 + a) / (1 - a), and the MA(1) process 1.8.

    :param error: Type of the errors, see generate_errors.
    :param sigma: Name of the standard deviation function, see sigma_function.
    :param t: Time points in [0, 1].
    :param std: Scale of the errors.
    :return: Long-run standard deviation at the time points.
    :raises ValueError: If the type of errors is unknown.
    """
    if error == "iid":
        lrv = np.ones_like(t)
    elif error == "ar":
        lrv = np.full_like(t, 3.)
    elif error == "ma":
        lrv = np.full_like(t, 1.8)
    elif error == "loc_stat":
        a = 1 / 2 - np.cos((1 - np.cos(np.pi * t)) / 2 * np.pi) / 2
        lrv = 3 * a + (1 - a) / 3
    else:
        raise ValueError(f"{error=} unknown.")

    return std * sigma_function(sigma, t) * np.sqrt(lrv)


def generate_data(mean: str, n: int, n_samples: int, delta: float, error: str,
                  sigma: str, std: float = 1., seed: int | None = None) -> np.ndarray:
    """
    Generate observations X_{i,n} = mu(i/n) + std * sigma(i/n) * eps_{i,n}.

    :param mean: Name of the mean function, see mean_function.
    :param n: Number of observations.
    :param n_samples: Number of independent time series.
    :param delta: Minimal duration of stable intervals.
    :param error: Type of the errors, see generate_errors.
    :param sigma: Name of the standard deviation function, see sigma_function.
    :param std: Scale of the errors.
    :param seed: Random seed.
    :return: Observations of shape (n, n_samples).
    """
    t = time_grid(n)
    errors = generate_errors(error, n, n_samples, np.random.default_rng(seed))

    return (mean_function(mean, t, delta)[0][:, None]
            + std * sigma_function(sigma, t)[:, None] * errors)
