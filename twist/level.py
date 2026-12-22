# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""A level that changes over time, for non-stationary y: a smoother of y (lowess or supsmu of
the greybox package, the Whittaker smoother of the local level model, or the centred moving
average of one period) or differences. It is added to the network and never enters the clocks."""

import hashlib
import math
from collections import OrderedDict

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.sparse import csr_matrix

# the public `smoother` of TwistTS and TwistGlobal -> the (method, trend) pair of the internals;
# "twist" has no smoother: a + b t and a trend clock in the network (twist/search.py, trend_clock)
# "theta" (0.31.0): SES with half the GLS drift in single-source-of-error form; "theta_msoe" the
# Whittaker local level with drift (the "theta" of 0.30.x and before)
SMOOTHERS = {None: (None, None), "theta": ("ses", "theta"), "ses": ("ses", None),
          "theta_msoe": ("whittaker", "theta"), "drift": ("whittaker", "drift"),
          "local": ("whittaker", "local"), "whittaker": ("whittaker", None), "lowess": ("lowess", None),
          "supsmu": ("supsmu", None), "ma": ("ma", None), "rw": ("diff", None),
          "twist": ("twist", None)}


def resolve_level(smoother, exclude=()):
    """(method, trend) of the public smoother; ValueError listing the accepted values otherwise."""
    if smoother not in SMOOTHERS or smoother in exclude:
        accepted = [k for k in SMOOTHERS if k not in exclude]
        raise ValueError("smoother must be one of " + ", ".join(map(repr, accepted)) + f"; got {smoother!r}")
    return SMOOTHERS[smoother]


def public_level(method, trend):
    """The public smoother of a (method, trend) pair."""
    return next(k for k, v in SMOOTHERS.items() if v == (method, trend))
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


_svd_cache = OrderedDict()


def _harmonics(periods, N, step):
    """The numbers of harmonics of seasonal_columns."""
    cap = int(min(periods, default=0) / step / 2)
    K = [min(cap, int(p / step / 2)) for p in periods]
    while sum(K) and 2 * sum(K) > (N - 3) / 2:
        K = [max(k - 1, 0) for k in K]
    return K


def _sinusoids(times, periods, N, step):
    """The sines and cosines of seasonal_columns as they are, neither centred nor orthonormal."""
    cols = [f(2 * math.pi * k * times / p) for p, kk in zip(periods, _harmonics(periods, N, step))
            for k in range(1, kk + 1) for f in (np.sin, np.cos)]
    return np.column_stack(cols) if cols else np.zeros((len(times), 0))


def seasonal_columns(times, w, periods):
    """The fixed effects of REML at the sorted distinct times: sines and cosines of harmonics
    1 ... min(floor(m_1 / 2), m_j / 2) of every period m_j, m_1 the shortest period (all in usual
    steps; floor(m_1 / 2) harmonics are the whole pattern of the shortest cycle), fewer if more
    than (N - 3) / 2 columns, N the observations; the weighted mean taken out of every column
    (the level holds the constant) and the columns made orthonormal, those in the span of the
    others dropped. Until 0.30.x the cap was 12 for every period (AC2, 2026-12-22: m_1 / 2)."""
    N, step = w.sum(), float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    Z = _sinusoids(times, periods, N, step)
    if not Z.shape[1]:
        return Z
    Z -= (w @ Z) / N
    h = hashlib.blake2b(digest_size=20)          # the SVD is kept: harmonics="auto" asks often
    for a in (times, w, Z):
        h.update(repr(a.shape).encode())
        h.update(np.ascontiguousarray(a).view(np.uint8))
    key = h.digest()
    if key not in _svd_cache:
        _, d, Vt = np.linalg.svd(np.sqrt(w)[:, None] * Z, full_matrices=False)
        _svd_cache[key] = d, Vt
        if len(_svd_cache) > GRID_CACHE:
            _svd_cache.popitem(last=False)
    _svd_cache.move_to_end(key)
    d, Vt = _svd_cache[key]
    keep = d > 1e-8 * max(d.max(), 1e-300)
    return Z @ (Vt[keep].T / d[keep]) if keep.any() else np.zeros((len(times), 0))


def reml_criterion(log_lam, w, inv_gap, mean, within, Z=None):
    """-2 log restricted likelihood of the local level model with fixed effects Z (columns at
    the distinct times), up to a constant, sigma^2 profiled out (docs/details.md):
    (N - 1 - k) log(S / (N - 1 - k)) + log|A| + log|Z' M Z| - (n - 1) log lambda, with
    A = W + lambda D' G^-1 D, M = W - W A^-1 W, S the minimum over level and effects of the
    penalised sum of squares (with the squares within times), N the observations, n the
    distinct times and k the columns of Z."""
    Z = np.zeros((len(w), 0)) if Z is None else Z
    return _Criterion(w, inv_gap, mean, within, Z)(log_lam)


class _Criterion:
    """reml_criterion for one (w, gaps, y, Z) at any log lambda, with the same arithmetic.
    [y Z] and W [y Z] are formed once. What does not depend on y (the Cholesky factor of A,
    log|A|, the Cholesky factor of Z' M Z) is kept in cache, a dict by log lambda shared by the
    calls with the same w, gaps and Z: there only the column of y is solved, the other columns
    of the product [y Z]' M [y Z] are zeros (the product keeps its shape, so its column of y
    is the same number for number) and the rest comes from the cache."""

    def __init__(self, w, inv_gap, mean, within, Z, cache=None):
        self.w, self.inv_gap, self.within, self.Z, self.cache = w, inv_gap, within, Z, cache
        self.R = np.column_stack([mean, Z])
        self.WR = w[:, None] * self.R

    def __call__(self, log_lam):
        lam, w, R, WR = math.exp(log_lam), self.w, self.R, self.WR
        N, n, k = w.sum(), len(w), self.Z.shape[1]
        kept = None if self.cache is None else self.cache.get(log_lam)
        c = cholesky_banded(_band(w, self.inv_gap, lam))
        if kept is None:
            MR = WR - w[:, None] * cho_solve_banded((c, False), WR)
            G = R.T @ MR                              # [y Z]' M [y Z]
            L = np.linalg.cholesky(G[1:, 1:]) if k else None
            kept = (2 * np.log(c[1]).sum(), L, 2 * np.log(np.diag(L)).sum() if k else 0.0)
            if self.cache is not None:
                self.cache[log_lam] = kept
        else:
            MR = np.zeros_like(R)
            MR[:, 0] = WR[:, 0] - w * cho_solve_banded((c, False), WR[:, 0])
            G = R.T @ MR
        logdet_a, L, logdet = kept
        S = self.within + G[0, 0]
        if k:
            u = np.linalg.solve(L, G[1:, 0])
            S = S - u @ u
        return ((N - 1 - k) * math.log(max(S, 1e-300) / (N - 1 - k)) + logdet_a + logdet
                - (n - 1) * log_lam)


GRID_CACHE = 64                    # (w, gaps, Z) whose grid of reml_lambda is kept
_grid_cache = OrderedDict()


def _cached_grid(w, inv_gap, Z):
    """The cache of _Criterion for these w, gaps and Z (by their bytes), the least recently
    used dropped beyond GRID_CACHE."""
    h = hashlib.blake2b(digest_size=20)
    for a in (w, inv_gap, Z):
        a = np.ascontiguousarray(a, dtype=float)
        h.update(repr(a.shape).encode())
        h.update(a.view(np.uint8))
    key = h.digest()
    if key in _grid_cache:
        _grid_cache.move_to_end(key)
    else:
        _grid_cache[key] = {}
        if len(_grid_cache) > GRID_CACHE:
            _grid_cache.popitem(last=False)
    return _grid_cache[key]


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
    Z = np.zeros((len(w), 0)) if Z is None else Z
    f = _Criterion(w, inv_gap, mean, within, Z)              # what the grid points share is kept
    grid = np.linspace(lo, hi, 25)
    on_grid = _Criterion(w, inv_gap, mean, within, Z, _cached_grid(w, inv_gap, Z))
    values = [on_grid(x) for x in grid]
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


# ------------------------------------------------------------ Whittaker with a trend
TRENDS = (None, "drift", "theta", "local")
LOCAL_GRID = 7                     # points per axis of the coarse grid of trend="local"


def _drift_column(times, w):
    """The time in usual steps from the first time (the cumulative gaps of the penalty),
    less its weighted mean: the fixed effect of the drift."""
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    tau = (times - times[0]) / step
    return tau - w @ tau / max(w.sum(), 1e-300)


def _gls(w, R, solve):
    """G = R' M R with M = W - W A^-1 W, solve(B) = A^-1 B (A the smoother's matrix, W on the
    levels): the moments of the fixed effects with the level integrated out."""
    WR = w[:, None] * R
    return R.T @ WR - WR.T @ solve(WR)


def _profile(G):
    """(S without the squares within times, log|F' M F|) from G = [y F]' M [y F]."""
    S, logdet = G[0, 0], 0.0
    if G.shape[0] > 1:
        L = np.linalg.cholesky(G[1:, 1:])
        u = np.linalg.solve(L, G[1:, 0])
        S, logdet = S - u @ u, 2 * np.log(np.diag(L)).sum()
    return S, logdet


def _llt_band(w, gap, lam1, lam2):
    """The matrix A = H' W H + P of the local linear trend model in the upper banded form of
    scipy (two bands above the diagonal), the states interleaved as (l_1, b_1, l_2, b_2, ...):
    P/sigma^2 the precision of the disturbances eta_t = l_t - l_{t-1} - g_t b_{t-1} (variance
    sigma^2 g_t / lam1) and zeta_t = b_t - b_{t-1} (variance sigma^2 g_t / lam2), g_t the gap in
    usual steps; W the observations per time on the levels."""
    n = len(w)
    D, off1, off2 = np.zeros(2 * n), np.zeros(2 * n - 1), np.zeros(2 * n - 2)
    D[0::2] = w
    if n > 1:
        a, c, k = lam1 / gap, lam2 / gap, 2 * np.arange(n - 1)   # k: l_{t-1}; k + 1: b_{t-1}
        np.add.at(D, k, a)
        np.add.at(D, k + 1, a * gap ** 2 + c)
        np.add.at(D, k + 2, a)
        np.add.at(D, k + 3, c)
        off1[k] += a * gap
        off1[k + 1] -= a * gap
        off2[k] -= a
        off2[k + 1] -= c
    ab = np.zeros((3, 2 * n))
    ab[0, 2:], ab[1, 1:], ab[2] = off2, off1, D
    return ab


def _llt_factor(w, gap, lam1, lam2):
    """(Cholesky factor, solve(B) = the level rows of A^-1 H' B for B at the levels)."""
    c = cholesky_banded(_llt_band(w, gap, lam1, lam2))

    def solve(B):
        full = np.zeros((2 * len(w),) + B.shape[1:])
        full[0::2] = B
        return cho_solve_banded((c, False), full)
    return c, solve


def llt_criterion(log_lam1, log_lam2, w, gap, mean, within, Z):
    """-2 log restricted likelihood of the local linear trend model with fixed effects Z, up to
    the constant of reml_criterion, sigma^2 profiled out: (N - 2 - k) log(S / (N - 2 - k)) +
    log|A| + log|Z' M Z| - (n - 1)(log lam1 + log lam2) + sum_t log g_t. The first level and
    slope are diffuse (flat). The last term makes it comparable with reml_criterion of the drift
    model (Z and the drift column), which is its limit as lam2 goes to infinity."""
    lam1, lam2 = math.exp(log_lam1), math.exp(log_lam2)
    c, solve = _llt_factor(w, gap, lam1, lam2)
    R = np.column_stack([mean, Z])
    G = _gls(w, R, lambda B: solve(B)[0::2])
    N, n, k = w.sum(), len(w), Z.shape[1]
    S, logdet = _profile(G)
    S += within
    return ((N - 2 - k) * math.log(max(S, 1e-300) / (N - 2 - k)) + 2 * np.log(c[2]).sum() + logdet
            - (n - 1) * (log_lam1 + log_lam2) + np.log(gap).sum())


def _centred(w, mean, within):
    """mean less its weighted mean where observed; None if y is constant."""
    centre = w @ mean / w.sum()
    if within + w @ (mean - centre) ** 2 <= 1e-24 * max(1.0, w @ mean ** 2):
        return None
    return np.where(w > 0, mean - centre, 0.0)


def reml_local(w, gap, mean, within, Z, tau):
    """(lam1, lam2) of the local linear trend model by REML. A coarse grid of LOCAL_GRID x
    LOCAL_GRID points over (log lam1, log lam2) in LAMBDA_BOUNDS^2, and the boundary lam2 =
    infinity (no slope changes: the local level model with drift, reml_criterion with the drift
    column) at the same lam1; then a bounded Nelder-Mead from the best interior point within its
    neighbouring grid cells, and Brent's search over lam1 on the boundary from its best point;
    the better of the two. Fewer than four observed times, too few observations or a constant
    y: (upper bound, infinity), a straight line."""
    lo, hi = (math.log(b) for b in LAMBDA_BOUNDS)
    k = Z.shape[1]
    centred = _centred(w, mean, within) if (w > 0).sum() >= 4 and w.sum() - 3 - k >= 1 else None
    if centred is None:
        return LAMBDA_BOUNDS[1], math.inf
    F = np.column_stack([Z, tau])
    inner = lambda x: llt_criterion(x[0], x[1], w, gap, centred, within, Z)  # noqa: E731
    edge = lambda x: reml_criterion(x, w, 1 / gap, centred, within, F)  # noqa: E731
    grid = np.linspace(lo, hi, LOCAL_GRID)
    values = np.array([[inner((a, b)) for b in grid] for a in grid])
    edges = np.array([edge(a) for a in grid])
    i, j = np.unravel_index(np.argmin(values), values.shape)
    h = grid[1] - grid[0]
    box = [(max(grid[i] - h, lo), min(grid[i] + h, hi)), (max(grid[j] - h, lo), min(grid[j] + h, hi))]
    best = minimize(inner, [grid[i], grid[j]], method="Nelder-Mead", bounds=box,
                    options={"xatol": 1e-3, "fatol": 1e-6, "maxfev": 80})
    x2, f2 = (best.x, best.fun) if best.fun < values[i, j] else ((grid[i], grid[j]), values[i, j])
    e = int(np.argmin(edges))
    line = minimize_scalar(edge, bounds=(grid[max(e - 1, 0)], grid[min(e + 1, LOCAL_GRID - 1)]),
                           method="bounded", options={"xatol": 1e-4})
    x1, f1 = (line.x, line.fun) if line.fun < edges[e] else (grid[e], edges[e])
    if f1 <= f2:
        return math.exp(x1), math.inf
    return math.exp(x2[0]), math.exp(x2[1])


def _drift_level(w, inv_gap, mean, lam, Z, tau):
    """(level, drift per usual step) of the local level model with drift and fixed effects Z:
    the GLS coefficients of [Z, tau], the smoother of y less them, plus the drift line."""
    c = cholesky_banded(_band(w, inv_gap, lam))
    solve = lambda B: cho_solve_banded((c, False), B)  # noqa: E731
    F = np.column_stack([Z, tau])
    G = _gls(w, np.column_stack([mean, F]), solve)
    b = np.linalg.solve(G[1:, 1:], G[1:, 0])
    rest = mean - F @ b
    return solve(w * rest) + tau * b[-1], float(b[-1])


def _llt_level(w, gap, mean, lam1, lam2, Z):
    """(level, last slope per usual step) of the local linear trend model with fixed effects Z:
    the GLS coefficients of Z, then the state smoother of y less them."""
    _, solve = _llt_factor(w, gap, lam1, lam2)
    if Z.shape[1]:
        G = _gls(w, np.column_stack([mean, Z]), lambda B: solve(B)[0::2])
        mean = mean - Z @ np.linalg.solve(G[1:, 1:], G[1:, 0])
    x = solve(w * mean)
    return x[0::2], float(x[-1])


def whittaker_trend(t, y, trend, lam=None, periods=()):
    """(times, level, record) of the Whittaker level with a trend, at the sorted distinct times.
    trend "drift" and "theta": the local level model with drift (the time a fixed effect beside
    the harmonics, its GLS coefficient the drift); "local": the local linear trend model (Harvey
    1989), the states (level, slope) smoothed in one banded solve. lam: lambda (drift, theta) or
    (lam1, lam2) (local; lam2 = inf is the drift model), None for REML with the harmonics of the
    periods as fixed effects. record: lambda (lam1), lambda2 (local), trend, and slope, the
    slope per unit of t that the forecasts carry from the last level: the drift, half of it
    (theta) or the smoothed slope at the last time (local). Linear in y for fixed lambdas."""
    if trend not in TRENDS[1:]:
        raise ValueError("trend must be None, 'drift', 'theta' or 'local'")
    times, w, mean, within = _counts(t, y)
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    inv_gap = _inverse_gaps(times)
    Z = seasonal_columns(times, w, periods) if len(periods) else np.zeros((len(times), 0))
    tau = _drift_column(times, w)
    if trend == "local":
        lam1, lam2 = reml_local(w, 1 / inv_gap, mean, within, Z, tau) if lam is None else map(float, lam)
    else:
        lam1, lam2 = (reml_lambda(w, inv_gap, mean, within, np.column_stack([Z, tau]))
                      if lam is None else float(lam)), math.inf
    record = {"lambda": float(lam1), "trend": trend}
    if trend == "local":
        record["lambda2"] = float(lam2)
    if (w > 0).sum() < 2:                                 # no slope can be told
        level = np.full(len(times), w @ mean / max(w.sum(), 1e-300))
        return times, level, {**record, "slope": 0.0}
    if math.isinf(lam2):
        level, slope = _drift_level(w, inv_gap, mean, lam1, Z, tau)
    else:
        level, slope = _llt_level(w, 1 / inv_gap, mean, lam1, lam2, Z)
    record["slope"] = slope / step * (0.5 if trend == "theta" else 1.0)
    return times, level, record


def fit_level(t, y, trend=None, lam=None, periods=()):
    """(times, level, record) of level="whittaker": record holds lambda, and with a trend also
    trend, lambda2 (local) and slope (per unit of t, for the forecasts). The last LEVEL_CACHE
    results are kept by their inputs (harmonics="auto" smooths the same y more than once)."""
    t, y = (np.ascontiguousarray(v, dtype=float).ravel() for v in (t, y))
    h = hashlib.blake2b(digest_size=20)
    for a in (t, y):
        h.update(repr(a.shape).encode())
        h.update(a.view(np.uint8))
    key = (h.digest(), trend, None if lam is None else repr(lam), repr(tuple(map(float, periods))))
    if key in _level_cache:
        _level_cache.move_to_end(key)
    else:
        if trend is None:
            times, level, lam_ = whittaker(t, y, lam, periods)
            _level_cache[key] = times, level, {"lambda": lam_}
        else:
            _level_cache[key] = whittaker_trend(t, y, trend, lam, periods)
        if len(_level_cache) > LEVEL_CACHE:
            _level_cache.popitem(last=False)
    times, level, record = _level_cache[key]
    return times.copy(), level.copy(), dict(record)


LEVEL_CACHE = 64
_level_cache = OrderedDict()


# ------------------------------------------------------------ SES (theta in SSOE form)
BASIS_CACHE = 8                    # samples whose first-pass columns are kept (_first_pass)
ALPHA_BOUNDS = (1e-4, 1 - 1e-4)    # of the smoothing parameter of smoother="ses"


def _observed(t):
    """(sorted distinct times, place of every t among them, step, tau) for smoother="ses": tau is
    the time in usual steps (the median step) from the first time. ValueError for repeated times.
    Gaps need nothing: at a time without an observation there is no error, so the level net of
    the drift line does not move, and SES runs over the observed times only, the drift column
    being the time itself (missing values of y, dropped by fit, leave such gaps)."""
    t = np.asarray(t, dtype=float).ravel()
    times, i = np.unique(t, return_inverse=True)
    if len(times) < len(t):
        raise ValueError("smoother='ses' and 'theta' need distinct times (one observation per time)")
    if len(times) < 3:
        raise ValueError("smoother='ses' and 'theta' need at least three observations")
    step = float(np.median(np.diff(times)))
    return times, i.ravel(), step, (times - times[0]) / step


def first_pass_columns(t, periods):
    """The regressors of smoother "ses" and "theta" before the warps are learned (the first
    smoothing of y, and the levels of the search of harmonics="auto"), at the rows of t (distinct
    times): the fixed effects of the REML (seasonal_columns: harmonics 1 ... min(floor(m_1 / 2),
    m_j / 2) of every period m_j, m_1 the shortest period). The level must not take cycles that the network has not learned yet; the model's
    own unwarped columns miss the warped shape, and a causal filter would carry the rest of the
    cycle into the level with a lag."""
    times, i = np.unique(np.asarray(t, dtype=float).ravel(), return_inverse=True)
    return seasonal_columns(times, np.ones(len(times)), periods)[i.ravel()]


def _ses_parts(alpha, Z):
    """One-step predictions by SES with alpha of every column of Z from a start of zero, and the
    weight (1 - alpha)^t of the start: p_t = (1 - alpha) p_{t-1} + alpha z_{t-1}, p_0 = l0."""
    P = lfilter([0.0, alpha], [1.0, alpha - 1.0], Z, axis=0)
    return P, np.exp(math.log1p(-alpha) * np.arange(len(Z)))


def _regular(times, step):
    """Whether the distinct times are evenly spaced (no gaps), to rounding."""
    return bool(np.all(np.abs(np.diff(times) - step) <= 1e-9 * step))


_basis_cache = OrderedDict()


def _first_pass(t, periods, trend):
    """(first_pass_columns(t, periods), basis), kept: harmonics="auto" asks again for the same
    times. The basis makes the profile over alpha cheap (_ses_mse, _ses_line). A linear filter
    turns a sinusoid into a sinusoid of the same frequency plus a multiple of the start-up term
    g = (1 - alpha)^t, a constant into g and the time tau into a constant plus a multiple of g. On
    evenly spaced times the filtered regressors with g therefore span the same space as g with
    fixed columns, whatever alpha: the sines and cosines Z themselves, and with a trend also the
    constant. basis: (Q, to, Z, frequencies), Q an orthonormal basis of these columns, `to` its
    coefficients to those of the columns, frequencies per step in radians of the pairs of Z (the
    constant left out); None with gaps, where SES skips times and this fails."""
    t = np.asarray(t, dtype=float).ravel()
    key = hashlib.blake2b(t.tobytes(), digest_size=20).digest(), tuple(periods), trend
    if key not in _basis_cache:
        H, times = first_pass_columns(t, periods), np.unique(t)
        step, basis = float(np.median(np.diff(times))) if len(times) > 1 else 1.0, None
        if len(times) == len(t) and _regular(times, step):
            Z = _sinusoids(times, periods, len(times), step)
            f = np.array([2 * math.pi * k * step / p for p, kk in zip(periods, _harmonics(periods, len(times), step))
                          for k in range(1, kk + 1)])
            A = np.column_stack([np.ones(len(times)), Z]) if trend else Z
            Q, to = A, np.zeros((0, 0))
            if A.shape[1]:
                U, d, Vt = np.linalg.svd(A, full_matrices=False)
                keep = d > 1e-8 * d.max()
                Q, to = U[:, keep], Vt[keep].T / d[keep]
            basis = Q, to, Z, f
        _basis_cache[key] = H, basis
        if len(_basis_cache) > BASIS_CACHE:
            _basis_cache.popitem(last=False)
    _basis_cache.move_to_end(key)
    return _basis_cache[key]


def _ses_project(alpha, z, Q):
    """(one-step errors, coefficients of Q and of g) of the regression of the filtered z on Q
    and the start-up term g."""
    P, g = _ses_parts(alpha, z)
    e = z - P
    q, qg = Q.T @ e, Q.T @ g
    e, rest = e - Q @ q, g - Q @ qg
    size = rest @ rest
    b = (rest @ e) / size if size > 1e-20 else 0.0        # 0: g in the span of Q
    return e - rest * b, q - qg * b, b


def _ses_mse(alpha, z, Q):
    """The one-step MSE of _ses_solve from the basis of _first_pass: only z is filtered."""
    return float(np.mean(_ses_project(alpha, z, Q)[0] ** 2))


def _ses_line(alpha, z, basis, trend):
    """(one-step errors, l0, drift, seasonal part H b) of _ses_solve from the basis: the filter
    multiplies the sinusoid of frequency f by T(f) = (1 - e^-if) / (1 - (1 - alpha) e^-if), and
    the time has errors 1 / alpha, so the coefficients after the filter are divided by these."""
    Q, to, Z, f = basis
    e, q, _ = _ses_project(alpha, z, Q)
    b = to @ q
    drift, b = (alpha * b[0], b[1:]) if trend else (0.0, b)
    back = np.exp(-1j * f)
    pair = (b[1::2] - 1j * b[0::2]) * (1 - (1 - alpha) * back) / (1 - back)    # b_c cos + b_s sin = Re((b_c - i b_s) e^ift)
    b = np.column_stack([-pair.imag, pair.real]).ravel()
    season = Z @ b
    season -= season.mean()
    net = z - season - drift * np.arange(len(z))
    P, g = _ses_parts(alpha, net)
    return e, float(g @ (net - P) / (g @ g)), drift, season


def _ses_solve(alpha, z, F):
    """ETS(A,N,N) with regressors F (the drift column tau among them) at a given alpha: the
    one-step errors e = (I - S)(z - F b) - (1 - alpha)^t l0 are linear in (l0, b), whose least
    squares solution is the exact maximum likelihood estimate given alpha (SSOE: the errors are
    the innovations). (one-step errors, l0, b)."""
    P, g = _ses_parts(alpha, np.column_stack([z, F]))
    E = np.column_stack([z, F]) - P
    A = np.column_stack([g, E[:, 1:]])
    coef = np.linalg.lstsq(A, E[:, 0], rcond=None)[0]
    return E[:, 0] - A @ coef, coef[0], coef[1:]


def _ses_level(alpha, w, l0):
    """The filtered levels l_t = (1 - alpha) l_{t-1} + alpha w_t, l_{-1} = l0, of a vector or of
    every column of a matrix (no loop in Python: one linear filter)."""
    g = (1 - alpha) ** np.arange(1, len(w) + 1)
    return lfilter([alpha], [1.0, alpha - 1.0], w, axis=0) + np.multiply.outer(g, l0)


def ses_fit(t, y, trend=None, H=None, alpha=None, periods=None):
    """(times, level, record) of smoother="ses" (trend None) and "theta" (trend "theta"): ETS(A,N,N)
    with regressors (Hyndman et al. 2008), y_t = l_{t-1} + H_t b + e_t, l_t = l_{t-1} + alpha e_t;
    with trend "theta" also d tau_t, tau_t the time in steps, which is SES with drift d (theta in
    single-source-of-error form, Hyndman and Billah 2003, IJF 19(2)). For a given alpha the
    one-step errors are linear in (l0, d, b): y, tau and the columns of H are filtered once and
    solved by least squares (the GLS of the drift and of b under the model); alpha minimises the
    one-step MSE (Brent, bounded). The level at t_i is the filtered level of y - tau d - H b plus
    tau_i d; the forecasts carry half the drift (theta), none without a trend. H: the model's own
    harmonic columns (rows as t), none by default. periods, instead of H: the columns of
    first_pass_columns, whose MSE costs one filter of y for every alpha (_ses_mse). alpha: given (then not estimated). record:
    alpha, mse, with the trend also trend, drift and slope per unit of t (slope = drift / 2)."""
    times, i, step, tau = _observed(t)
    y = np.asarray(y, dtype=float).ravel()
    order = np.empty(len(times), dtype=int)
    order[i] = np.arange(len(y))
    if trend not in (None, "theta"):
        raise ValueError("trend of smoother='ses' must be None or 'theta'")
    H, basis = _first_pass(t, periods, trend) if periods is not None else (H, None)
    H = np.zeros((len(y), 0)) if H is None else np.asarray(H, dtype=float).reshape(len(y), -1)
    F = np.column_stack([tau[:, None] if trend else np.zeros((len(y), 0)), H[order]])
    z = y[order]
    if alpha is None:
        def mse(a):
            return float(np.mean(_ses_solve(a, z, F)[0] ** 2)) if basis is None else _ses_mse(a, z, basis[0])
        alpha = minimize_scalar(mse, bounds=ALPHA_BOUNDS, method="bounded", options={"xatol": 1e-6}).x
    alpha = float(alpha)
    if basis is None:
        e, l0, b = _ses_solve(alpha, z, F)
        d = float(b[0]) if trend else 0.0
        net = z - F @ b
    else:
        e, l0, d, season = _ses_line(alpha, z, basis, trend)
        net = z - season - tau * d
    level = _ses_level(alpha, net, l0) + tau * d
    record = {"alpha": alpha, "mse": float(np.mean(e ** 2))}
    if trend:
        record.update(trend=trend, drift=d / step, slope=0.5 * d / step)
    return times, level, record


def ses_smoother(t, alpha, trend=None):
    """The linear map of smoother("ses", t, None, alpha, trend): the level at the sorted distinct
    times of a vector or of every column of a matrix with alpha held, l0 (and with trend "theta"
    the drift) solved for each (no other regressors), and its slope (attribute, half the drift
    per unit of t; 0 without a trend). (I - S) is then (1 - alpha) times the one-step errors less
    their projection on the start (and drift) columns, so fitting (I - S) y on (I - S) Z is the
    ETS(A,N,N) regression with Z among the regressors at this alpha (Frisch-Waugh-Lovell)."""
    times, i, step, tau = _observed(t)
    P, g = _ses_parts(alpha, tau)
    A = np.column_stack([g, tau - P]) if trend else g[:, None]
    pinv = np.linalg.pinv(A)

    def parts(Z):
        z = np.empty_like(np.asarray(Z, dtype=float))
        z[i] = Z
        coef = pinv @ (z - _ses_parts(alpha, z)[0])
        return z, coef[0], (coef[1] if trend else np.zeros(np.shape(z)[1:]))

    def level(Z):
        z, l0, d = parts(Z)
        return _ses_level(alpha, z - np.multiply.outer(tau, d), l0) + np.multiply.outer(tau, d)
    level.slope = lambda Z: 0.5 * parts(Z)[2] / step
    return level


def extend(t, times, values, slope=0.0):
    """The level at t: interpolated inside the sample, flat before it, and after it the last
    level plus slope * (t - last time)."""
    t = np.asarray(t, dtype=float)
    out = np.interp(t, times, values)
    if slope:
        out = out + slope * np.maximum(t - times[-1], 0.0)
    return out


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


def smoother(method, t, span, lam=None, trend=None):
    """A function that gives the level of a vector, or of every column of a matrix, at the
    sorted distinct times, and these times with the place of every t among them. With
    "whittaker", lam (a number) is lambda; with "ma", span is the period. With "whittaker" and a
    trend, lam is lambda (drift, theta) or (lam1, lam2) (local), and the function has an
    attribute slope: the slope per unit of t that the forecasts carry, of a vector or of every
    column (whittaker_trend without fixed effects). Linear in Z."""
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
    if method == "ses":
        if lam is None:
            raise ValueError("the SES smoother as a matrix needs alpha")
        return ses_smoother(t, float(lam), trend), times, i
    if method == "whittaker":
        if lam is None:
            raise ValueError("the Whittaker smoother as a matrix needs lambda")
        if trend is not None:
            return trend_smoother(t, lam, trend), times, i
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


def trend_smoother(t, lam, trend):
    """The linear map of smoother("whittaker", t, None, lam, trend): the level at the sorted
    distinct times of a vector or of the columns of a matrix, and its slope (attribute)."""
    if trend not in TRENDS[1:]:
        raise ValueError("trend must be None, 'drift', 'theta' or 'local'")
    times, i = np.unique(t, return_inverse=True)
    w = np.bincount(i).astype(float)
    sums = csr_matrix((np.ones(len(t)), (i, np.arange(len(t)))), (len(times), len(t)))
    n = len(times)
    step = float(np.median(np.diff(times))) if n > 1 else 1.0
    share = (0.5 if trend == "theta" else 1.0) / step
    lam1, lam2 = (tuple(map(float, lam)) if trend == "local" else (float(lam), math.inf))
    if n < 2:
        level = lambda Z: (sums @ Z) / w[:, None] if np.ndim(Z) > 1 else (sums @ Z) / w  # noqa: E731
        level.slope = lambda Z: np.zeros(np.shape(Z)[1:])  # noqa: E731
        return level
    inv_gap = _inverse_gaps(times)
    if math.isinf(lam2):                       # drift: level = s - g (u - tau), s = A^-1 W m
        tau = _drift_column(times, w)
        c = cholesky_banded(_band(w, inv_gap, lam1))
        u = cho_solve_banded((c, False), w * tau)
        q = (w * tau) @ (tau - u)

        def parts(Z):
            m = sums @ Z
            s = cho_solve_banded((c, False), m)
            g = (w * tau) @ (m / (w[:, None] if m.ndim > 1 else w) - s) / q
            return s, g

        def level(Z):
            s, g = parts(Z)
            return s - np.multiply.outer(u - tau, g)
        level.slope = lambda Z: parts(Z)[1] * share
        return level
    _, solve = _llt_factor(w, 1 / inv_gap, lam1, lam2)
    level = lambda Z: solve(sums @ Z)[0::2]  # noqa: E731
    level.slope = lambda Z: solve(sums @ Z)[-1] * share
    return level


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
