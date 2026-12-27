# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Twist(hidden="auto"): one hidden layer grown unit by unit, with the number of units chosen by
cross-validation.

A new unit starts as the pattern that explains most of the residuals: a wave in one feature or in
two of them. Then all units are trained again by Levenberg-Marquardt, the head solved for every
value of the other parameters (variable projection). In NumPy, as the models are small."""

import itertools
import math

import numpy as np

from .layers import angles

FOLDS, PATIENCE, MOST = 5, 4, 30
BEND = math.log(10.0)                # exponents stay in [0.1, 10]


class Units:
    """Phases g = A z^d with z = x w / A and A = sum w, for inputs x in (0, 1] (two angles per
    feature, see Twist). theta: one row per unit, the weights w >= 0 and log d.

    For TwistTS: extra are columns with linear coefficients next to the units, with a ridge of
    their own, and change is a linear map of columns (what a smoother leaves of them, or
    differences), through which the waves and these columns go; y has been through it."""

    def __init__(self, x, y, ridge, extra=None, extra_ridge=0.0, change=lambda Z: Z):
        self.x, self.ridge, self.change = x, ridge, change
        self.extra = np.zeros((len(x), 0)) if extra is None else extra
        self.fixed, self.extra_ridge = self.change(self.extra), extra_ridge
        self.most = math.pi * len(y)                     # as many half waves as observations
        self.theta = np.zeros((0, x.shape[1] + 1))
        self.mean, self.sd = y.mean(), y.std() or 1.0
        self.y = (y - self.mean) / self.sd
        self.solve()

    @staticmethod
    def phases(theta, x, slopes=False):
        w, d = theta[:, :-1], np.exp(theta[:, -1])
        A = np.maximum(w.sum(1), 1e-12)
        z = np.maximum(x @ w.T / A, 1e-300)
        p = z ** d
        if not slopes:
            return A * p
        b = d * p / z                                    # d g / d w_i = z^d + d z^(d-1) (x_i - z)
        return A * p, [np.column_stack([p[:, [k]] + b[:, [k]] * (x - z[:, [k]]), A[k] * d[k] * p[:, k] * np.log(z[:, k])])
                       for k in range(len(theta))]

    @staticmethod
    def waves(g):
        return np.hstack([np.sin(g), np.cos(g)])

    def solve(self, theta=None, slopes=False):
        """Solves the head. Returns n * (mse + ridge |c|^2) and the residuals, or with slopes the
        matrices of a Gauss-Newton step (Kaufman's approximation)."""
        g = self.phases(self.theta if theta is None else theta, self.x, slopes)
        g, dg = g if slopes else (g, None)
        W = self.waves(g)
        Z = np.hstack([self.change(W), self.fixed])
        n, m, ym = len(Z), Z.mean(0), self.y.mean()
        Z, y = Z - m, self.y - ym
        ridge = np.r_[np.full(W.shape[1], self.ridge), np.full(self.fixed.shape[1], self.extra_ridge)]
        L = np.linalg.cholesky(Z.T @ Z + n * np.diag(ridge))
        half = np.linalg.solve(L, Z.T @ y)
        c = np.linalg.solve(L.T, half)
        r = y - Z @ c
        loss = y @ y - half @ half
        if not slopes:
            self.c, self.c0 = c, ym - m @ c
            return loss, r
        K = len(g[0])
        a, e = c[:K], c[K:2 * K]
        D = self.change(np.hstack([(a[k] * W[:, [K + k]] - e[k] * W[:, [k]]) * dg[k] for k in range(K)]))
        D -= D.mean(0)
        B = np.linalg.solve(L, Z.T @ D)
        return loss, D.T @ D - B.T @ B, D.T @ r

    def train(self, steps=40):
        damp, q = 1e-3, self.theta.shape[1]
        weight = np.tile(np.arange(q) < q - 1, len(self.theta))
        for _ in range(steps):
            loss, JJ, Jr = self.solve(self.theta, True)
            v = self.theta.ravel()
            size = np.sqrt(np.maximum(np.diag(JJ), 0))
            free = (size > 1e-7) & ~(weight & (v <= 0) & (Jr < 0))     # weights held at zero
            if not free.any():
                break
            s = size[free]
            JJ, Jr = JJ[np.ix_(free, free)] / np.outer(s, s), Jr[free] / s
            while damp < 1e8:
                step = np.zeros(len(v))
                step[free] = np.linalg.solve(JJ + damp * np.eye(len(s)), Jr) / s
                new = np.where(weight, np.clip(v + step, 0, self.most), np.clip(v + step, -BEND, BEND))
                new = new.reshape(self.theta.shape)
                better = self.solve(new)[0]
                if better < loss:
                    break
                damp *= 4
            else:
                break
            self.theta, damp = new, max(damp / 5, 1e-9)
            if loss - better < 1e-5 * loss:
                break
        self.solve()

    def patterns(self):
        """Candidate units: waves in the angle of a feature, some of them bent, and in the angles
        of two features, added or subtracted (the mirrored angle)."""
        F, rows = self.x.shape[1] // 2, []

        def add(d, *parts):
            row = np.zeros(2 * F + 1)
            for f, k in parts:
                row[2 * f + (k < 0)] = abs(k) * math.pi
            row[-1] = math.log(d)
            rows.append(row)
        for f, d, k in itertools.product(range(F), (0.5, 1.0, 2.0), (0.5, 1, 1.5, 2, 3, 4, 6)):
            add(d, (f, k))
        for (f, h), a, b in itertools.product(itertools.combinations(range(F), 2), (1, 2), (1, -1, 2, -2)):
            add(1.0, (f, a), (h, b))
        return np.array(rows)

    def grow(self):
        """Adds the pattern that explains most of the residuals and trains all units."""
        new = self.patterns()
        K, n = len(new), len(self.y)
        now = self.change(self.waves(self.phases(self.theta, self.x)))
        Q = np.linalg.qr(np.column_stack([np.ones(n), self.fixed, now]))[0]
        r = self.y - Q @ (Q.T @ self.y)
        V = self.change(self.waves(self.phases(new, self.x)))
        size = np.linalg.norm(V, axis=0).reshape(2, K).T
        V = V - Q @ (Q.T @ V)
        # the gain of each pair, by Gram-Schmidt; what is in the model already adds nothing
        s, c = V[:, :K], V[:, K:]
        ss, cr, sr = (s ** 2).sum(0), r @ c, r @ s
        ok = ss > (1e-2 * size[:, 0]) ** 2
        b = np.where(ok, (s * c).sum(0) / np.where(ok, ss, 1), 0)
        rest = (c ** 2).sum(0) - b ** 2 * ss
        gain = np.where(ok, sr ** 2 / np.where(ok, ss, 1), 0)
        ok = rest > (1e-2 * size[:, 1]) ** 2
        gain = gain + np.where(ok, (cr - b * sr) ** 2 / np.where(ok, rest, 1), 0)
        self.theta = np.vstack([self.theta, new[int(np.argmax(gain))]])
        self.train()

    def coefficients(self):
        """In the units of y: the intercept, the units' sines and cosines, and the extra columns."""
        K = 2 * len(self.theta)
        return self.mean + self.sd * self.c0, self.sd * self.c[:K], self.sd * self.c[K:]

    def predict(self, x, extra=None):
        c0, c, e = self.coefficients()
        return c0 + self.waves(self.phases(self.theta, x)) @ c + (0.0 if extra is None else extra @ e)


def choose_units(x, y, ridge, eps, seed):
    """Returns the units grown on the whole sample and the cross-validation MSE for 0, 1, 2, ...
    units. Every fold is encoded with the minima and maxima of its own training rows."""
    n = len(y)
    fold = np.random.default_rng(seed).permutation(n) % min(FOLDS, n)
    parts = []
    for k in range(fold.max() + 1):
        use, out = fold != k, fold == k
        lo, hi = x[use].min(0), x[use].max(0)
        parts.append((Units(angles(x[use], lo, hi, eps), y[use], ridge), angles(x[out], lo, hi, eps), y[out]))
    mse = []
    while True:
        mse.append(sum(float(np.sum((u.predict(v) - z) ** 2)) for u, v, z in parts) / n)
        if len(mse) - 1 - int(np.argmin(mse)) >= PATIENCE or len(mse) > MOST:
            break
        for u, _, _ in parts:
            u.grow()
    units = Units(angles(x, x.min(0), x.max(0), eps), y, ridge)
    for _ in range(int(np.argmin(mse))):
        units.grow()
    return units, mse
