# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""A level that changes over time, for non-stationary y: a smoother of y (lowess or supsmu of
the greybox package) or differences. It is added to the network and never enters the clocks."""

import math

import numpy as np

LEVELS = (None, "lowess", "supsmu", "diff")


def stl_window(period, n):
    """The trend window, in observations, of R's stl(s.window="periodic"): the next odd number
    from 1.5 periods (a little more for small n)."""
    window = max(3, math.ceil(1.5 * period / (1 - 1.5 / (10 * n + 1))))
    return window + 1 - window % 2


def smooth(method, t, y, span):
    """The level at the sorted distinct times: (times, level). span: width in units of t."""
    try:
        from greybox import lowess, supsmu
    except ImportError as err:
        raise ImportError("level='lowess' and level='supsmu' need the greybox package: "
                          "pip install greybox") from err
    times, i = np.unique(t, return_inverse=True)
    mean = np.bincount(i, weights=y) / np.bincount(i)
    n = len(times)
    f = float(np.clip(span / (times[-1] - times[0]) * (n - 1) / n, min(1.0, 3 / n), 1.0))
    if method == "lowess":     # iter=0: its robust weights would take seasonal peaks for outliers
        return times, lowess(times, mean, f=f, iter=0, delta=0.02 * span)["y"]
    return times, supsmu(times, mean, span=f)["y"]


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
