# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""A level that changes over time, for non-stationary y: a smoother of y (lowess or supsmu of
the greybox package, the Whittaker smoother of the local level model, or the centred moving
average of one period) or differences. It is added to the network and never enters the clocks."""

import math

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix

LEVELS = (None, "lowess", "supsmu", "whittaker", "ma", "diff")
LAMBDA_BOUNDS = (1e-4, 1e8)        # of the Whittaker smoother; at the upper bound the level is flat


def stl_window(period, n):
    """The trend window, in observations, of R's stl(s.window="periodic"): the next odd number
    from 1.5 periods (a little more for small n)."""
    window = max(3, math.ceil(1.5 * period / (1 - 1.5 / (10 * n + 1))))
    return window + 1 - window % 2


def _share(times, span):
    """span as a share of the observations, for the smoothers: the number of observations a
    span holds at the usual spacing (the median step), over n. Gaps in the times therefore do
    not narrow the window; without gaps this is span / (times[-1] - times[0]) * (n - 1) / n."""
    n = len(times)
    if n < 2:
        return 1.0
    return float(np.clip(span / np.median(np.diff(times)) / n, min(1.0, 3 / n), 1.0))


def smooth(method, t, y, span, lam=None, periods=()):
    """The level at the sorted distinct times: (times, level). span: width in units of t (the
    period with "ma"; not used by "whittaker"). lam: lambda of "whittaker", None for REML with
    the harmonics of the periods as fixed effects."""
    if method == "whittaker":
        times, level, _ = whittaker(t, y, lam, periods)
        return times, level
    if method == "ma":
        level, times, _ = smoother("ma", t, span)
        return times, level(np.asarray(y, dtype=float))
    try:
        from greybox import lowess, supsmu
    except ImportError as err:
        raise ImportError("level='lowess' and level='supsmu' need the greybox package: "
                          "pip install greybox") from err
    times, i = np.unique(t, return_inverse=True)
    mean, f = np.bincount(i, weights=y) / np.bincount(i), _share(times, span)
    if method == "lowess":     # iter=0: its robust weights would take seasonal peaks for outliers
        return times, lowess(times, mean, f=f, iter=0, delta=0.02 * span)["y"]
    return times, supsmu(times, mean, span=f)["y"]


# ------------------------------------------------------------ Whittaker (local level model)
def _counts(t, y):
    """Sorted distinct times, observations per time (NaN not counted), their means (0 where none)
    and the sum of squares within the times."""
    t, y = np.asarray(t, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    times, i = np.unique(t, return_inverse=True)
    seen = np.isfinite(y)
    w = np.bincount(i[seen], minlength=len(times)).astype(float)
    total = np.bincount(i[seen], weights=y[seen], minlength=len(times))
    mean = np.divide(total, w, out=np.zeros_like(total), where=w > 0)
    within = float(np.sum((y[seen] - mean[i[seen]]) ** 2))
    return times, w, mean, within


def _inverse_gaps(times):
    """1 / (gap between neighbouring times), the gaps in units of the usual step (the median),
    so that lambda does not depend on the units of t."""
    gaps = np.diff(times)
    return np.median(gaps) / gaps if len(gaps) else gaps


def _band(w, inv_gap, lam):
    """W + lambda D' G^-1 D in the upper banded form of scipy (row 0: above the diagonal)."""
    ab = np.zeros((2, len(w)))
    ab[1] = w + lam * (np.r_[0.0, inv_gap] + np.r_[inv_gap, 0.0])
    ab[0, 1:] = -lam * inv_gap
    return ab


def whittaker_solve(w, inv_gap, lam, R):
    """(W + lambda D' G^-1 D)^-1 R for a vector or the columns of a matrix R: one banded
    Cholesky factorisation, no recursion over time."""
    return cho_solve_banded((cholesky_banded(_band(w, inv_gap, lam)), False), R)


SEASONAL_HARMONICS = 12            # most harmonics per period among the fixed effects of REML


def seasonal_columns(times, w, periods):
    """The fixed effects of REML at the sorted distinct times: sines and cosines of harmonics
    1 ... min(12, m / 2) of every period m (m in usual steps; 12 harmonics of m = 24 are its
    whole seasonal pattern), fewer if more than (N - 3) / 2 columns, N the observations; the
    weighted mean taken out of every column (the level holds the constant) and the columns made
    orthonormal, those in the span of the others dropped."""
    N, step = w.sum(), float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    K = [min(SEASONAL_HARMONICS, int(p / step / 2)) for p in periods]
    while sum(K) and 2 * sum(K) > (N - 3) / 2:
        K = [max(k - 1, 0) for k in K]
    cols = [f(2 * math.pi * k * times / p) for p, kk in zip(periods, K)
            for k in range(1, kk + 1) for f in (np.sin, np.cos)]
    if not cols:
        return np.zeros((len(times), 0))
    Z = np.column_stack(cols)
    Z -= (w @ Z) / N
    _, d, Vt = np.linalg.svd(np.sqrt(w)[:, None] * Z, full_matrices=False)
    keep = d > 1e-8 * max(d.max(), 1e-300)
    return Z @ (Vt[keep].T / d[keep]) if keep.any() else np.zeros((len(times), 0))


def reml_criterion(log_lam, w, inv_gap, mean, within, Z=None):
    """-2 log restricted likelihood of the local level model with fixed effects Z (columns at
    the distinct times), up to a constant, sigma^2 profiled out (docs/details.md):
    (N - 1 - k) log(S / (N - 1 - k)) + log|A| + log|Z' M Z| - (n - 1) log lambda, with
    A = W + lambda D' G^-1 D, M = W - W A^-1 W, S the minimum over level and effects of the
    penalised sum of squares (with the squares within times), N the observations, n the
    distinct times and k the columns of Z."""
    lam = math.exp(log_lam)
    Z = np.zeros((len(w), 0)) if Z is None else Z
    c = cholesky_banded(_band(w, inv_gap, lam))
    R = np.column_stack([mean, Z])
    MR = w[:, None] * R - w[:, None] * cho_solve_banded((c, False), w[:, None] * R)
    G = R.T @ MR                                  # [y Z]' M [y Z]
    N, n, k = w.sum(), len(w), Z.shape[1]
    S, logdet = within + G[0, 0], 0.0
    if k:
        L = np.linalg.cholesky(G[1:, 1:])
        u = np.linalg.solve(L, G[1:, 0])
        S, logdet = S - u @ u, 2 * np.log(np.diag(L)).sum()
    return ((N - 1 - k) * math.log(max(S, 1e-300) / (N - 1 - k)) + 2 * np.log(c[1]).sum() + logdet
            - (n - 1) * log_lam)


def reml_lambda(w, inv_gap, mean, within, Z=None):
    """lambda by REML: a grid of 25 points over log lambda in LAMBDA_BOUNDS, then Brent's
    bounded search between the neighbours of the best grid point. lambda = the upper bound
    (a flat level) with fewer than three observed times or a constant y."""
    lo, hi = (math.log(b) for b in LAMBDA_BOUNDS)
    observed = w > 0
    k = 0 if Z is None else Z.shape[1]
    if observed.sum() < 3 or w.sum() - 1 - k < 1:
        return LAMBDA_BOUNDS[1]
    centre = w @ mean / w.sum()
    if within + w @ (mean - centre) ** 2 <= 1e-24 * max(1.0, w @ mean ** 2):
        return LAMBDA_BOUNDS[1]
    mean = np.where(observed, mean - centre, 0.0)         # exact: the smoother keeps constants
    f = lambda x: reml_criterion(x, w, inv_gap, mean, within, Z)  # noqa: E731
    grid = np.linspace(lo, hi, 25)
    values = [f(x) for x in grid]
    j = int(np.argmin(values))
    best = minimize_scalar(f, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, 24)]), method="bounded",
                           options={"xatol": 1e-4})
    return math.exp(best.x) if best.fun < values[j] else math.exp(grid[j])


def whittaker(t, y, lam=None, periods=()):
    """(times, level, lambda): the Whittaker smoother of the local level model at the sorted
    distinct times, which minimises sum_t w_t (y_t - l_t)^2 + lambda sum_t (l_t - l_{t-1})^2 / gap_t,
    w_t the observations at a time (0 for a time whose y are all NaN), the gaps in usual steps.
    It is the Kalman smoother of the random walk plus noise with lambda = var(noise) /
    var(level step), with a diffuse start. lam None: lambda by REML.
    With periods, the model has the harmonics of the periods as fixed effects
    (seasonal_columns): lambda is that of this model, and the level is the smoother of y less
    the fitted harmonics, so that a cycle in y is not taken for the level. Linear in y for a
    fixed lambda either way."""
    times, w, mean, within = _counts(t, y)
    inv_gap = _inverse_gaps(times)
    Z = seasonal_columns(times, w, periods) if len(periods) else np.zeros((len(times), 0))
    if lam is None:
        lam = reml_lambda(w, inv_gap, mean, within, Z)
    if len(times) == 1:
        return times, mean.copy(), float(lam)
    if Z.shape[1]:                                   # b = (Z' M Z)^-1 Z' M y, M = W - W A^-1 W
        c = cholesky_banded(_band(w, inv_gap, lam))
        R = np.column_stack([mean, Z])
        MR = w[:, None] * R - w[:, None] * cho_solve_banded((c, False), w[:, None] * R)
        G = R.T @ MR
        mean = mean - Z @ np.linalg.solve(G[1:, 1:], G[1:, 0])
        return times, cho_solve_banded((c, False), w * mean), float(lam)
    return times, whittaker_solve(w, inv_gap, lam, w * mean), float(lam)


def ma_matrix(n, m):
    """Sparse n x n matrix of the centred moving average of m observations (2 x m for even m,
    as in classical decomposition). Where it is not available, the mean of the first or of the
    last m observations; with fewer than m + 1 (even m) or m (odd m) observations, the mean."""
    m, h = max(1, int(m)), max(1, int(m)) // 2
    if n < 2 * h + 1:
        return csr_matrix(np.full((n, n), 1.0 / n))
    weights = np.full(2 * h + 1, 1.0 / m)
    if m % 2 == 0:
        weights[[0, -1]] = 0.5 / m
    centre = np.arange(h, n - h)
    ends = np.r_[np.arange(h), np.arange(n - h, n)]
    starts = np.where(ends < h, 0, n - m)
    rows = np.r_[np.repeat(centre, 2 * h + 1), np.repeat(ends, m)]
    cols = np.r_[(centre[:, None] + np.arange(-h, h + 1)).ravel(), (starts[:, None] + np.arange(m)).ravel()]
    values = np.r_[np.tile(weights, len(centre)), np.full(len(ends) * m, 1.0 / m)]
    return csr_matrix((values, (rows, cols)), (n, n))


def lowess_matrices(times, span):
    """Sparse A, B: B @ (A @ y) is smooth("lowess", times, y, span) at the sorted distinct times.
    Without robust weights, lowess is linear in y: Cleveland's local lines at some of the times
    (A), and straight lines between these (B)."""
    n, delta = len(times), 0.02 * span
    k = max(2, min(n, int(_share(times, span) * n + 1e-7)))
    at, i = [], 0
    while True:
        at.append(i)
        if i == n - 1:
            break
        i = max(i + 1, int(np.searchsorted(times, times[i] + delta, side="right")) - 1)
    rows, cols, values, left = [], [], [], 0
    for r, i in enumerate(at):
        while left + k < n and times[i] - times[left] > times[left + k] - times[i]:
            left += 1
        h = max(times[i] - times[left], times[left + k - 1] - times[i])
        j = np.arange(left, max(left + k, int(np.searchsorted(times, times[i] + h, side="right"))))
        x = np.abs(times[j] - times[i])
        w = np.where(x > 0.999 * h, 0.0, np.where(x > 0.001 * h, (1 - (x / h) ** 3) ** 3, 1.0))
        w /= w.sum()
        centre = w @ times[j]
        spread = w @ (times[j] - centre) ** 2
        if math.sqrt(spread) > 0.001 * (times[-1] - times[0]):
            w *= 1 + (times[i] - centre) / spread * (times[j] - centre)
        rows.append(np.full(len(j), r))
        cols.append(j)
        values.append(w)
    A = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (len(at), n))
    r = np.clip(np.searchsorted(at, np.arange(n), side="right") - 1, 0, max(len(at) - 2, 0))
    a, b = times[np.array(at)[r]], times[np.array(at)[np.minimum(r + 1, len(at) - 1)]]
    s = np.where(b > a, (times - a) / np.where(b > a, b - a, 1.0), 0.0)
    B = csr_matrix((np.r_[1 - s, s], (np.tile(np.arange(n), 2), np.r_[r, np.minimum(r + 1, len(at) - 1)])), (n, len(at)))
    return A, B


def smoother(method, t, span, lam=None):
    """A function that gives the level of a vector, or of every column of a matrix, at the
    sorted distinct times, and these times with the place of every t among them. With
    "whittaker", lam (a number) is lambda; with "ma", span is the period."""
    times, i = np.unique(t, return_inverse=True)
    mean = csr_matrix((1 / np.bincount(i)[i], (i, np.arange(len(t)))), (len(times), len(t)))
    if method == "lowess":
        A, B = lowess_matrices(times, span)
        A = (A @ mean).tocsr()
        return (lambda Z: B @ (A @ Z)), times, i
    if method == "ma":
        step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
        M = (ma_matrix(len(times), max(1, round(span / step))) @ mean).tocsr()
        return (lambda Z: M @ Z), times, i
    if method == "whittaker":
        if lam is None:
            raise ValueError("the Whittaker smoother as a matrix needs lambda")
        w, inv_gap = np.bincount(i).astype(float), _inverse_gaps(times)
        if len(times) == 1:
            return (lambda Z: mean @ Z), times, i
        sums = csr_matrix((np.ones(len(t)), (i, np.arange(len(t)))), (len(times), len(t)))
        return (lambda Z: whittaker_solve(w, inv_gap, lam, sums @ Z)), times, i

    def level(Z):
        if Z.ndim == 1:
            return smooth(method, t, Z, span)[1]
        return np.column_stack([smooth(method, t, z, span)[1] for z in Z.T]) if Z.shape[1] else np.zeros((len(times), 0))
    return level, times, i


def neighbours(t):
    """Pairs of observations one time step apart: (rows, rows before them)."""
    order = np.argsort(t, kind="stable")
    gaps = np.diff(t[order])
    if len(gaps) == 0 or np.any(gaps <= 0):
        raise ValueError("level='diff' needs distinct times")
    step = np.median(gaps)
    ok = np.abs(gaps - step) < 0.01 * step
    if not ok.any():
        raise ValueError("level='diff' needs observations one time step apart")
    return order[1:][ok], order[:-1][ok]


def last_before(t, times, values):
    """The value at the latest of the sorted times before t; NaN if there is none."""
    i = np.searchsorted(times, t - 1e-6 * np.diff(times).min()) - 1
    return np.where(i >= 0, values[np.maximum(i, 0)], np.nan)
