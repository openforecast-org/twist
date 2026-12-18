# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Features in TwistTS: y = level + cycles + features, the features as units grown as in
Twist(hidden="auto") next to the waves of the cycles, their number chosen by rolling origin."""

import numpy as np

from .growth import MOST, PATIENCE, Units
from .layers import angles
from .level import neighbours, smoother

ORIGINS = 4
EPS, RIDGE = 0.01, 1e-4            # as in Twist


class Joint:
    """Level, cycles and feature units on one sample. cycles: the sines and cosines of the cycles,
    whose warps are fixed here; only their coefficients are solved, with those of the units.

    A level that is smoothed out of y first would take slow effects of the features with it. So
    y, the waves of the units and the cycles all go through the same smoother S, and the rests
    are fitted to each other: (I - S) y on (I - S) Z. The level is S (y - Z b). This is the
    estimator of partially linear models of Robinson (1988, Econometrica) and Speckman (1988,
    JRSS B). The smoothers are linear here; whittaker with lam, its lambda, held fixed (and its
    trend: the level and its slope, which the forecasts carry, are linear in y).
    Differences take the place of I - S with "diff"."""

    def __init__(self, t, y, X, cycles, ridge, level, span, lam=None, trend=None):
        self.y, self.method, self.span, self.lam, self.end = y, level, span, lam, np.argmax(t)
        self.last, self.slope = t[self.end], lambda z: 0.0
        self.lo, self.hi = X.min(0), X.max(0)
        if level is None:
            change = lambda Z: Z  # noqa: E731
        elif level == "diff":
            now, before = neighbours(t)
            change = lambda Z: Z[now] - Z[before]  # noqa: E731
        else:
            self.smooth, self.times, row = smoother(level, t, span, lam, trend)
            self.slope = getattr(self.smooth, "slope", self.slope)
            change = lambda Z: Z - self.smooth(Z)[row]  # noqa: E731
        self.units = Units(self.encode(X), change(y), RIDGE, cycles, ridge, change)

    def encode(self, X):
        return angles(X, self.lo, self.hi, EPS)

    def effects(self, X=None, cycles=None):
        """Cycles and features, without intercept and level; on the sample by default."""
        u = self.units
        _, c, e = u.coefficients()
        x, cycles = (u.x, u.extra) if X is None else (self.encode(X), cycles)
        return u.waves(u.phases(u.theta, x)) @ c + cycles @ e

    def forecast(self, t, X, cycles):
        f, rest = self.effects(X, cycles), self.y - self.effects()
        if self.method is None:
            return f + self.units.coefficients()[0]
        if self.method == "diff":
            return f + rest[self.end]
        return f + self.smooth(rest)[-1] + self.slope(rest) * (t - self.last)


def choose_number(t, y, X, cycles, ridge, level, span_of, longest, lam=None, trend=None):
    """Rolling-origin MSE for 0, 1, 2, ... units. Four origins, a tenth of the sample apart;
    the horizon is the longest cycle, or a tenth of the sample if shorter."""
    step = float(np.median(np.diff(np.unique(t))))
    stop = t.max() + step                                   # the first time after the sample
    tenth = (stop - t.min()) / 10
    ahead = max(min(longest, tenth), step)
    parts = []
    for k in reversed(range(ORIGINS)):
        end = stop - ahead - k * max(tenth, step) - 0.5 * step
        use, test = t < end, (t >= end) & (t < end + ahead)
        if use.sum() > 10 and test.any():
            parts.append((Joint(t[use], y[use], X[use], cycles[use], ridge, level, span_of(t[use], y[use]), lam,
                                trend), test))
    if not parts:
        return [np.nan]
    mse = []
    while True:
        mse.append(float(np.mean([np.mean((p.forecast(t[i], X[i], cycles[i]) - y[i]) ** 2) for p, i in parts])))
        if len(mse) - 1 - int(np.argmin(mse)) >= PATIENCE or len(mse) > MOST:
            return mse
        for p, _ in parts:
            p.units.grow()
