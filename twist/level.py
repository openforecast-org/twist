# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""A level that changes over time, for non-stationary y: a smoother of y (lowess or supsmu of
the greybox package) or differences. It is added to the network and never enters the clocks."""

import math

import numpy as np

LEVELS = (None, "lowess", "supsmu", "diff")
# Width of the window in cycles of the longest period.
WIDTH = {"lowess": 1.75, "supsmu": 1.0}


def on_grid(tau, y, max_grid=2 ** 22):
    """y on a regular grid over the sample with the median gap as its step: the mean of the
    observations nearest to each grid point, and the mean of y where there are none. Regularly
    sampled data come back unchanged, in time order."""
    gaps = np.diff(np.unique(tau))
    n = min(int(round((tau.max() - tau.min()) / np.median(gaps))) + 1, max_grid)
    i = np.rint((tau - tau.min()) / (tau.max() - tau.min()) * (n - 1)).astype(int)
    count = np.bincount(i, minlength=n)
    return np.where(count > 0, np.bincount(i, weights=y, minlength=n) / np.maximum(count, 1), y.mean())


def longest_cycle(t, y, min_cycles=3, min_period=3.5, chance=0.002):
    """Period of the longest cycle that stands out in y, in units of t, or None.

    A cycle is a peak in the periodogram of the differences of y (tapered), where a random walk
    is flat, that is far above the median power at the frequencies around it: in noise, the
    largest peak would pass with a chance of `chance` if that median were known; since it is
    estimated, the chance is about 5% (1000 observations or more). The cycle has to be repeated
    at least min_cycles times in the sample, and to last min_period time steps: in a window of
    two or three observations the level would copy the data."""
    if len(np.unique(t)) < 16:
        return None
    z = on_grid(t, y)
    d = np.diff(z)
    d = (d - d.mean()) * np.hanning(len(d))
    power = np.abs(np.fft.rfft(d)) ** 2
    last = len(power) - 1
    limit = math.log(last / chance)
    for k in range(min_cycles, min(last, int(len(d) / min_period) + 1)):
        if power[k] < power[k - 1] or power[k] < power[k + 1]:
            continue
        w = max(12, k // 4)
        around = np.r_[power[max(1, k - w):max(1, k - 2)], power[k + 3:k + w + 1]]
        if len(around) and power[k] > limit * np.median(around) / math.log(2):
            a, b, c = np.sqrt(power[k - 1:k + 2])                # the peak between the bins
            shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
            return (t.max() - t.min()) / (len(z) - 1) * len(d) / (k + shift)
    return None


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
