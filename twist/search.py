# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""SeasonalTwist(harmonics="auto"): harmonics and cross terms chosen by rolling-origin validation.

Terms are added one at a time, that which lowers the in-sample MSE most first. This is done in two
ways: "warped" looks for the next term with the warps trained so far, "plain" without warps (they
are trained afterwards), because a warp trained with too few harmonics can bend to imitate the
missing ones. The way and the number of terms with the lowest MSE over the origins are used."""

import itertools
import math

import numpy as np
from scipy.optimize import least_squares

from .level import neighbours

ORIGINS, PATIENCE, MOST, STARTS = 4, 4, 20, 10


def _positions(t, m):
    """Positions in the cycles, from 0 to 1. Rounded: the same place gets the same number in
    every cycle."""
    return np.round(np.remainder(t[:, None], m) / m, 12) % 1.0


def _clocks(theta, u, warp):
    """Warped positions for theta = (shifts as shares of the periods, logs of the shapes)."""
    phi, log_shape = np.split(theta, 2)
    shape = np.exp(log_shape)
    u = np.remainder(u + phi, 1.0)
    if warp == "power":
        return u ** shape
    return 0.5 + np.arctan2(-shape * np.cos(math.pi * u), np.sin(math.pi * u)) / math.pi


def _waves(clocks, N):
    g = 2 * math.pi * clocks @ N.T
    return np.hstack([np.sin(g), np.cos(g)])


def _head(X, y, share, ridge):
    """Intercept and coefficients by ridge least squares (as twist.layers.ridge_head), the rows
    weighted by their shares of the observations."""
    mean, ym = share @ X, share @ y
    Z = (X - mean) * np.sqrt(share)[:, None]
    power = (share @ X ** 2).reshape(2, -1).sum(0)          # 1, or less for differences
    c = np.linalg.solve(Z.T @ Z + ridge * np.diag(np.tile(power, 2)), Z.T @ ((y - ym) * np.sqrt(share)))
    return ym - mean @ c, c


class Path:
    """Growing models on one sample. level(z): the level of z.

    All terms repeat with the cycles, so observations at the same position in every cycle are
    replaced by their mean with their share as its weight. The least squares solution is the
    same, and hourly data with a weekly cycle come down to 168 rows. With level="diff", the rows
    are changes, and so are the waves; level is not used."""

    def __init__(self, t, y, model, level, plain, theta=None):
        self.raw, self.level, self.plain, self.end = y, level, plain, np.argmax(t)
        self.m = np.array(model.periods)
        self.C, self.last = len(self.m), t[[self.end]]
        u, self.diff = _positions(t, self.m), model.level == "diff"
        if self.diff:
            now, before = neighbours(t)
            u, y = np.hstack([u[now], u[before]]), y[now] - y[before]
        else:
            y = y - level(y)
        self.u, self.row, count = np.unique(u, axis=0, return_inverse=True, return_counts=True)
        self.row = self.row.ravel()
        self.count, self.share = count, count / len(y)
        self.y = self.means(y)
        self.warp, self.ridge = model.warp, model.ridge
        self.step = float(np.median(np.diff(np.unique(t))))
        self.straight = np.zeros(2 * self.C)
        self.trained = model.fix_exponents is not True
        self.terms = [list(r) for r in np.eye(self.C, dtype=int).tolist()]
        self.terms += [r for r in model.fixed_terms if r not in self.terms]
        if theta is None:
            rng = np.random.default_rng(model.seed)
            q = np.column_stack([np.arange(STARTS)] + [rng.permutation(STARTS) for _ in self.m[1:]])
            shape = math.log(0.5) if self.warp == "tan" else 0.0
            theta = [np.r_[(r + 0.5) / STARTS, np.full(self.C, shape)] for r in q]
        else:
            theta = [theta]
        self.train(theta)

    def waves(self, theta, terms, warp=None):
        """Sines and cosines of the terms at the rows of the sample, or their changes."""
        N, parts = np.array(terms, dtype=float), np.split(self.u, 2, axis=1) if self.diff else [self.u]
        X = [_waves(_clocks(theta, u, warp or self.warp), N) for u in parts]
        return X[0] - X[1] if self.diff else X[0]

    def means(self, z):
        return np.bincount(self.row, weights=z) / self.count

    def train(self, starts):
        root = np.sqrt(self.share)

        def errors(theta):
            X = self.waves(theta, self.terms)
            c0, c = _head(X, self.y, self.share, self.ridge)
            return (self.y - c0 - X @ c) * root
        if not self.trained:
            self.theta = self.straight
            return
        wide = np.r_[np.full(self.C, np.inf), np.full(self.C, math.log(10.0))]
        fits = [least_squares(errors, s, bounds=(-wide, wide), max_nfev=50, ftol=1e-7, xtol=1e-7)
                for s in starts]
        self.theta = min(fits, key=lambda f: f.cost).x

    def candidates(self):
        """Harmonics up to two above the highest one of a clock and below half its observations
        per cycle, and cross terms of two clocks with multipliers 1 and 2."""
        for c in range(self.C):
            have = {r[c] for r in self.terms if sum(v != 0 for v in r) == 1 and r[c]}
            for n in range(1, max(have) + 3):
                if n not in have and 2 * n * self.step < self.m[c]:
                    yield [n if i == c else 0 for i in range(self.C)]
        for i, j in itertools.combinations(range(self.C), 2):
            for a, b in itertools.product((1, 2), (1, -1, 2, -2)):
                r = [0] * self.C
                r[i], r[j] = a, b
                if r not in self.terms:
                    yield r

    def grow(self):
        """Adds the term that explains most of what is left. False if there is none."""
        rows = list(self.candidates())
        if not rows:
            return False
        clock = (self.straight, "power") if self.plain else (self.theta, self.warp)
        X = np.column_stack([np.ones(len(self.u)), self.waves(clock[0], self.terms, clock[1])])
        root = np.sqrt(self.share)
        Q = np.linalg.qr(X * root[:, None])[0]
        rest = self.y * root - Q @ (Q.T @ (self.y * root))
        new = self.waves(clock[0], rows, clock[1]) * root[:, None]
        size = np.linalg.norm(new, axis=0)
        new = new - Q @ (Q.T @ new)
        gain = []
        for k in range(len(rows)):
            pair = [k, k + len(rows)]                        # what is in the model already is left out
            U, s, _ = np.linalg.svd(new[:, pair], full_matrices=False)
            gain.append(np.sum((U[:, s > 1e-3 * np.linalg.norm(size[pair])].T @ rest) ** 2))
        self.terms.append(rows[int(np.argmax(gain))])
        self.train([self.theta] + ([np.r_[self.theta[:self.C], np.zeros(self.C)]] if self.plain else []))
        return True

    def forecast(self, t):
        """The level is smoothed and the head solved once more, as in SeasonalTwist.fit."""
        N, X = np.array(self.terms, dtype=float), self.waves(self.theta, self.terms)
        new, last = (_waves(_clocks(self.theta, _positions(z, self.m), self.warp), N) for z in (t, self.last))
        c0, c = _head(X, self.y, self.share, self.ridge)
        if self.diff:
            return self.raw[self.end] + (new - last) @ c
        level = self.level(self.raw - c0 - (X @ c)[self.row])
        c0, c = _head(X, self.means(self.raw - level), self.share, self.ridge)
        return level[self.end] + c0 + new @ c


def choose_terms(model, t, y, level_of):
    """(the path at the chosen size on the whole sample, record). level_of(t, z): the level of z
    at the times t."""
    longest, step = max(model.periods), float(np.median(np.diff(np.unique(t))))
    stop = t.max() + step                                   # the first time after the sample
    by = min(longest, (stop - t.min() - 3 * longest) / (ORIGINS - 1))
    kinds = [False, True] if model.fix_exponents is not True else [True]

    def new(rows, plain, before):
        return Path(t[rows], y[rows], model, lambda z: level_of(t[rows], z), plain,
                    None if before is None else before.theta)
    if by < step:                                           # too short: the smallest model
        path = new(slice(None), False, None)
        return path, {"mse": None, "reason": "fewer than three of the longest cycles"}
    ends = [stop - longest - k * by for k in reversed(range(ORIGINS))]
    ends = [e for e in ends if np.any((t >= e - 0.5 * step) & (t < e + longest - 0.5 * step))]   # gaps
    starts, first = [], None
    for e in ends:                  # every origin starts from the warps of the one before it
        first = new(t < e - 0.5 * step, False, first)
        starts.append(first)
    record = {}
    for plain in kinds:
        paths = [new(t < e - 0.5 * step, plain, s) for e, s in zip(ends, starts)]
        tests = [(t >= e - 0.5 * step) & (t < e + longest - 0.5 * step) for e in ends]
        mse = []
        while True:
            mse.append(float(np.mean([np.mean((p.forecast(t[i]) - y[i]) ** 2) for p, i in zip(paths, tests)])))
            if len(mse) - 1 - int(np.argmin(mse)) >= PATIENCE or len(mse) > MOST:
                break
            if not all([p.grow() for p in paths]):
                break
        record["plain" if plain else "warped"] = mse
    kind = min(record, key=lambda k: min(record[k]))
    path = new(slice(None), kind == "plain", starts[-1])
    for _ in range(int(np.argmin(record[kind]))):
        path.grow()
    return path, {"mse": record, "kind": kind}
