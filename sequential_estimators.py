#
# estimators.py
#
# Project: Sequential Detection of Stable Intervals and Relevant Changes
# Date: 2026-10-16
# Author: Florian Heinrichs
#
# One-sided estimators of Section 3: local quadratic estimators of the mean
# function and its derivative, and a difference-based estimator of the local
# long-run variance. All functions operate along the first (time) axis, so
# that many time series can be processed at once.

from functools import lru_cache
from typing import Literal

import numpy as np
from scipy import signal
from scipy.integrate import trapezoid

SignalMode = Literal["lvl", "drv"]


def kernel(x: np.ndarray) -> np.ndarray:
    """
    Quartic kernel shifted to [-1, 0], i.e., K(x) = 15/8 {1 - (2x + 1)^2}^2.

    :param x: Points at which the kernel is evaluated.
    :return: Kernel values as NumPy array.
    """
    x = np.asarray(x, dtype=float)
    return np.where((x >= -1) & (x <= 0), 15 / 8 * (1 - (2 * x + 1) ** 2) ** 2, 0.)


@lru_cache
def kernel_constants(j: int, n_grid: int = 100_001) -> tuple[float, float]:
    """
    Calculate ||K_j^*||_2 and Lambda = ||(K_j^*)'||_2 / ||K_j^*||_2 for the
    equivalent kernel K_j^* of the one-sided local quadratic estimator.

    :param j: Order of the derivative, 0 (level) or 1 (derivative).
    :param n_grid: Number of grid points on [-1, 0] for numerical integration.
    :return: Tuple containing ||K_j^*||_2 and Lambda.
    """
    x = np.linspace(-1, 0, n_grid)
    k = kernel(x)
    design = np.vander(x, 3, increasing=True)
    S = trapezoid(design[:, :, None] * design[:, None, :] * k[:, None, None], x,
                  axis=0)
    k_star = design @ np.linalg.solve(S, np.eye(3)[j]) * k

    norm = np.sqrt(trapezoid(k_star ** 2, x))
    lam = np.sqrt(trapezoid(np.gradient(k_star, x) ** 2, x)) / norm

    return float(norm), float(lam)


def local_quadratic_weights(n: int, h: float, j: int = 0) -> np.ndarray:
    """
    Calculate the weights of the one-sided local quadratic estimator of the
    j-th derivative of the mean function. The estimator at s = i/n is given by
    sum_k weights[k] * X_{i-k,n}, k = 0, ..., floor(n h).

    :param n: Number of observations.
    :param h: Bandwidth on the [0, 1] scale.
    :param j: Order of the derivative, 0 (level) or 1 (derivative).
    :return: Weights as NumPy array of length floor(n h) + 1.
    :raises ValueError: If the bandwidth covers fewer than four observations.
    """
    size = int(np.floor(n * h + 1e-9)) + 1
    if size < 4:
        raise ValueError("The bandwidth must cover at least four observations.")

    x = -np.arange(size) / (n * h)
    k = kernel(x)
    design = np.vander(x, 3, increasing=True)

    return np.linalg.solve(design.T @ (k[:, None] * design), design.T * k)[j] / h ** j


def causal_filter(X: np.ndarray, weights: np.ndarray, first: int = 0) -> np.ndarray:
    """
    Apply the one-sided filter y_i = sum_k weights[k] * X_{i-k} along the time
    axis. Entries whose filter window is not completely available, i.e., with
    index smaller than first + len(weights) - 1, are set to NaN.

    :param X: Time series of shape (n,) or (n, n_samples). Entries before first
        are ignored, all other entries must be finite.
    :param weights: Filter weights.
    :param first: Index of the first available observation.
    :return: Filtered time series with the same shape as X.
    """
    X = np.array(X, dtype=float)
    X[:first] = 0
    y = signal.fftconvolve(X, weights.reshape((-1,) + (1,) * (X.ndim - 1)),
                           axes=0)[:len(X)]
    y[:first + len(weights) - 1] = np.nan

    return y


def long_run_variance(X: np.ndarray, m: int, tau: float, order: int = 1) -> np.ndarray:
    """
    One-sided difference-based estimator of the local long-run variance. For
    order=1, the pseudo-observations Q_i = (S_{i-2m+1,i-m} - S_{i-m+1,i})^2 / (2m),
    i > 2m, compare two adjacent past blocks of length m (Section 3). For
    order=2, Q_i = (S_{i-3m+1,i-2m} - 2 S_{i-2m+1,i-m} + S_{i-m+1,i})^2 / (6m)
    compares three blocks, which removes linear trends. The pseudo-observations
    are smoothed by a one-sided Nadaraya-Watson estimator with kernel K and
    bandwidth tau.

    :param X: Time series of shape (n,) or (n, n_samples).
    :param m: Block length m_n.
    :param tau: Bandwidth tau_n on the [0, 1] scale.
    :param order: Order of the differences of block sums, 1 or 2.
    :return: Estimated long-run variance with the shape of X, NaN where not
        available.
    """
    n = len(X)
    S = np.concatenate([np.zeros_like(X[:1]), np.cumsum(X, axis=0)])
    blocks = S[m:] - S[:-m]                      # blocks[i] = X[i] + ... + X[i + m - 1]
    coef = np.array({1: [1., -1.], 2: [1., -2., 1.]}[order])
    lag = order * m

    Q = np.zeros_like(X, dtype=float)
    Q[lag + m - 1:] = sum(c * blocks[k * m:len(blocks) - lag + k * m]
                          for k, c in enumerate(coef)) ** 2 / (m * coef @ coef)

    weights = kernel(-np.arange(int(np.floor(n * tau + 1e-9)) + 1) / (n * tau))

    return causal_filter(Q, weights / weights.sum(), first=lag + m - 1)


def first_index(n: int, h: float, tau: float, m: int, order: int = 1) -> int:
    """
    Index (0-based) of the first observation at which both the signal and the
    long-run variance can be estimated, i.e., of gamma_n on the grid.

    :param n: Number of observations.
    :param h: Bandwidth h_n of the local quadratic estimator on the [0, 1] scale.
    :param tau: Bandwidth tau_n of the long-run variance estimator.
    :param m: Block length m_n of the long-run variance estimator.
    :param order: Order of the differences in the long-run variance estimator.
    :return: Index of the first available estimate.
    """
    return max(int(np.floor(n * h + 1e-9)),
               (order + 1) * m - 1 + int(np.floor(n * tau + 1e-9)))


def estimate(X: np.ndarray, h: float, tau: float, m: int, mode: SignalMode = "lvl",
             g: float | np.ndarray = 0., order: int = 1) -> dict:
    """
    Calculate the one-sided estimators of the signal and of the local long-run
    standard deviation.

    :param X: Time series of shape (n,) or (n, n_samples).
    :param h: Bandwidth h_n of the local quadratic estimator on the [0, 1] scale.
    :param tau: Bandwidth tau_n of the long-run variance estimator.
    :param m: Block length m_n of the long-run variance estimator.
    :param mode: Either 'lvl' for d = mu - g or 'drv' for d = mu'.
    :param g: Known reference function in the level case, given as scalar or
        as array of length n.
    :param order: Order of the differences in the long-run variance estimator.
    :return: Dictionary containing the estimated signal 'd', the level
        estimator 'level', the long-run standard deviation 'sigma', the factors
        'se' and 'se_level', such that se * sigma and se_level * sigma are the
        standard deviations of the signal and level estimators (se equals
        ||K^*||_2 / r_n up to a relative error of order 1 / (n h_n)), the index
        'first' of the first available estimate, and the tuning parameters.
    :raises ValueError: If mode is neither 'lvl' nor 'drv'.
    """
    if mode not in ("lvl", "drv"):
        raise ValueError("mode must be either 'lvl' or 'drv'.")

    X = np.asarray(X, dtype=float)
    n = len(X)

    w_level = local_quadratic_weights(n, h, 0)
    w = w_level if mode == "lvl" else local_quadratic_weights(n, h, 1)
    level = causal_filter(X, w_level)

    if mode == "lvl":
        d = level - np.reshape(g, np.shape(g) + (1,) * (X.ndim - np.ndim(g)))
    else:
        d = causal_filter(X, w)

    sigma = np.sqrt(np.maximum(long_run_variance(X, m, tau, order), 1e-12))

    return {"d": d, "level": level, "sigma": sigma, "se": np.linalg.norm(w),
            "se_level": np.linalg.norm(w_level), "first": first_index(n, h, tau, m, order),
            "n": n, "h": h, "tau": tau, "m": m, "mode": mode}


def default_tuning(n: int, delta: float, order: int = 2) -> dict:
    """
    Default tuning parameters of Remark 6, h_n = tau_n = delta (n / 1000)^(-1/6) / 2
    and m_n = ceil(n^(1/3)). By default, the long-run variance is estimated from
    second-order differences of block sums, which are robust to linear trends.

    :param n: Number of observations.
    :param delta: Minimal duration of stable intervals on the [0, 1] scale.
    :param order: Order of the differences in the long-run variance estimator.
    :return: Dictionary containing h, tau, m and order.
    """
    h = delta * (n / 1000) ** (-1 / 6) / 2

    return {"h": h, "tau": h, "m": int(np.ceil(n ** (1 / 3))), "order": order}
