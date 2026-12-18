# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""A level that changes over time, for non-stationary y: a smoother of y (lowess or supsmu of
the greybox package) or differences. It is added to the network and never enters the clocks."""

import math

import numpy as np
from scipy.sparse import csr_matrix

LEVELS = (None, "lowess", "supsmu", "diff")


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


def smooth(method, t, y, span):
    """The level at the sorted distinct times: (times, level). span: width in units of t."""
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


def smoother(method, t, span):
    """A function that gives the level of a vector, or of every column of a matrix, at the
    sorted distinct times, and these times with the place of every t among them."""
    times, i = np.unique(t, return_inverse=True)
    mean = csr_matrix((1 / np.bincount(i)[i], (i, np.arange(len(t)))), (len(times), len(t)))
    if method == "lowess":
        A, B = lowess_matrices(times, span)
        A = (A @ mean).tocsr()
        return (lambda Z: B @ (A @ Z)), times, i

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
