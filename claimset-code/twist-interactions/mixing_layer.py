# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Prototype outside the package: a second layer for TwistTS that mixes the signals of the first and bends the sum.

  layer 1  x_i: sines and cosines of the harmonics ORDERS of every warped clock, the signals that Full multiplies
  layer 2  node = g(s), s = sum_i w_i x_i
           square: g(s) = s ** 2, |w| = 1 (the weight in the head takes the scale, so the length of w is not
           identified). No offset: (s + b) ** 2 differs from s ** 2 by columns that are in the head.
           power: g(s) = (1 + s) ** d. As in the first layer of Twist, z = 1 + s is 2 x a weighted mean, with positive
           weights p that add up to 1 (a softmax), of the two positive inputs (1 + x_i) / 2 and (1 - x_i) / 2 of every
           signal; so w_i = p_i - p_-i and sum |w_i| <= 1. d in [0.1, 10], p from 1e-9, as in TwistNet.limit_.
           d = 1: 1 + s, in the head already. d = 2: 1 + 2 s + s ** 2, one square node.
  head     sines and cosines of the terms of Basic and of all signals, and the nodes; ridge as in the package.

The objective is that of second_layer.py: mean squared one-step error at the alpha of Basic plus the ridge, head
and level solved for every value of the weights; Levenberg-Marquardt with exact slopes, the same tolerance and limit.

A new node starts at an eigenvector of M = sum_t q_t x_t x_t', q the errors of the model so far passed back through
the filter of the level: w'Mw is the inner product of those errors with the filtered column (w'x) ** 2.
"""
import time

import numpy as np

import second_layer as sl

BEND, LEAST, FLOOR = np.log(10.0), np.log(1e-9), 1e-300    # as TwistNet.limit_ and safe_power
FLOOR_HITS = [0]


def safe_power(z, d):
    """twist.layers.safe_power: z ** d with a counted floor under z."""
    FLOOR_HITS[0] += int((z < FLOOR).sum())
    return np.exp(d * np.log(np.maximum(z, FLOOR)))


def softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


class Layer:
    """kind: 'square' (a row of V: w) or 'power' (a row of V: 2 p free numbers of the softmax, then log d); phi, s: the
    shifts and log shapes of layer 1."""

    def __init__(self, kind, V, phi, s):
        self.kind, self.V, self.phi, self.s = kind, np.array(V, dtype=float), np.array(phi, dtype=float), np.array(s, dtype=float)
        if len(self.V) and kind == "square":
            self.V /= np.linalg.norm(self.V, axis=1, keepdims=True)
        elif len(self.V):
            a = self.V[:, :-1]
            a -= a.max(1, keepdims=True)
            a -= np.log(np.exp(a).sum(1, keepdims=True))
            self.V[:, :-1], self.V[:, -1] = np.maximum(a, LEAST), np.clip(self.V[:, -1], -BEND, BEND)

    def weights(self):
        """w of every node."""
        if self.kind == "square" or not len(self.V):
            return self.V
        P = np.array([softmax(v[:-1]) for v in self.V])
        q = P.shape[1] // 2
        return P[:, :q] - P[:, q:]

    def exponents(self):
        return np.exp(self.V[:, -1])

    def moved(self, step, both):
        J, C = self.V.size, len(self.phi)
        phi, s = (self.phi + step[J:J + C], np.clip(self.s + step[J + C:], -sl.WIDE, sl.WIDE)) if both else (self.phi, self.s)
        return Layer(self.kind, self.V + step[:J].reshape(self.V.shape), phi, s)


def power_row(w, d):
    """The row of V of a power node with the weights w (sum |w_i| < 1) and the exponent d."""
    spare = (1 - np.abs(w).sum()) / (2 * len(w))
    return np.r_[np.log(np.maximum(w, 0) + spare), np.log(np.maximum(-w, 0) + spare), np.log(d)]


class Model:
    """The layers over one series (second_layer.Series). orders: harmonics of every clock among the signals;
    signals: 'all' or 'own' (only those that Basic has: then d = 1 is exactly Basic)."""

    def __init__(self, x, orders, signals="all"):
        self.x, C = x, x.C
        single = [tuple(m if i == c else 0 for i in range(C)) for c, h in enumerate(orders) for m in h]
        self.inputs = [r for r in single if signals == "all" or r in x.terms]
        self.terms = list(x.terms) + [r for r in self.inputs if r not in x.terms]
        self.at = np.array([[2 * self.terms.index(r), 2 * self.terms.index(r) + 1] for r in self.inputs]).ravel()
        self.p = len(self.at)

    def start(self, kind="square"):
        return Layer(kind, np.zeros((0, self.p if kind == "square" else 2 * self.p + 1)), self.x.start.phi, self.x.start.s)

    def head(self, th, part=slice(None)):
        return self.x.rows(self.x.waves(sl.Layers(th.phi, th.s), self.terms, part))

    def nodes(self, th, X):
        """(values of the nodes, their slopes by s)."""
        if not len(th.V):
            return np.zeros((0, X.shape[1])), np.zeros((0, X.shape[1]))
        S = th.weights() @ X
        if th.kind == "square":
            return S ** 2, 2 * S
        d, z = th.exponents()[:, None], np.maximum(1 + S, 0.0)
        g = safe_power(z, d)
        return g, d * g / np.maximum(z, FLOOR)

    def columns(self, th):
        """All columns of the head at all times: pairs, then the nodes."""
        W = self.head(th)
        return np.vstack([W, self.nodes(th, W[self.at])[0]])


def sizes(G, single):
    """Ridge weights: sums over a sine and its cosine, as sl.pair_size; twice the mean square for a node."""
    d = np.diag(G)[1:]
    own = len(d) - single
    return np.r_[np.repeat(d[:own].reshape(-1, 2).sum(1), 2), 2 * d[own:]]


class Training:
    """The objective of the nodes, and with both=True of the shifts and shapes of layer 1 too."""

    def __init__(self, model, both=False):
        self.m, self.both, x = model, both, model.x
        self.n, self.part = x.n, slice(0, x.n)
        g = np.exp(np.log1p(-x.alpha) * np.arange(x.n))
        self.Q = np.linalg.qr(np.stack([g, sl.filtered(x.alpha, np.arange(x.n, dtype=float))[0]]).T)[0].T
        self.y = self.through(x.y[None, :x.n])
        if not both:
            self.W = model.head(x.start, self.part)
            self.E = np.vstack([self.y, self.through(self.W)])
            self.G = self.E @ self.E.T / self.n

    def through(self, W):
        E = sl.filtered(self.m.x.alpha, W)[0]
        return E - (E @ self.Q.T) @ self.Q

    def state(self, th):
        W = self.m.head(th, self.part) if self.both else self.W
        E = np.vstack([self.y, self.through(W)]) if self.both else self.E
        G = E @ E.T / self.n if self.both else self.G
        g, dg = self.m.nodes(th, W[self.m.at])
        Z = self.through(g)
        B = Z @ E.T / self.n
        G = np.block([[G, B.T], [B, Z @ Z.T / self.n]])
        size = sizes(G, len(Z))
        c = sl.solve(G, size)
        z = np.r_[1.0, -c]
        mse = float(z @ G @ z)
        return {"th": th, "W": W, "E": E, "Z": Z, "G": G, "size": size, "c": c, "dg": dg, "g": g, "mse": mse,
                "f": mse + sl.RIDGE * float(size @ c ** 2)}

    def errors(self, st):
        c, own = st["c"], len(st["E"]) - 1
        return st["E"][0] - c[:own] @ st["E"][1:] - c[own:] @ st["Z"]

    def slopes(self, st):
        """Filtered change of the fit with every free number, the weights of the head held."""
        th, X, own, out = st["th"], st["W"][self.m.at], len(st["W"]), []
        slope = st["c"][own:, None] * st["dg"]
        for j, v in enumerate(slope):
            if th.kind == "square":
                out.append(v * X)
            else:
                P = softmax(th.V[j, :-1])[:, None]
                s, z = th.weights()[j] @ X, None
                out.append(np.vstack([P[:len(X)] * (v * (X - s)), P[len(X):] * (v * (-X - s))]))
                z = np.maximum(1 + s, FLOOR)
                out.append((st["c"][own + j] * th.exponents()[j] * st["g"][j] * np.log(z))[None])
        if self.both:
            out.append(self.by_clocks(st, slope))
        return self.through(np.vstack(out))

    def by_clocks(self, st, slope):
        x, th, W = self.m.x, st["th"], st["W"]
        by_signal = np.repeat(st["c"][:len(W), None], self.n, axis=1)
        if len(slope):
            by_signal[self.m.at] += th.weights().T @ slope
        turn = by_signal[0::2] * W[1::2] - by_signal[1::2] * W[0::2]            # by the angle of every term
        turn = np.array(self.m.terms, dtype=float).T @ turn                     # by the angle of every clock
        shift, shape = [], []
        for c in range(x.C):
            u, r = np.exp(2j * np.pi * (x.u[c, self.part] + th.phi[c])), np.tanh(th.s[c] / 2)
            shift.append(2 * np.pi * sl.angle_by_angle(u, r) * turn[c])
            shape.append((1 - r ** 2) * (np.conj(u) / (1 + r * np.conj(u))).imag * turn[c])
        return np.array(shift + shape)

    def normal(self, st):
        """(slopes' inner products with the errors, Gauss-Newton matrix), the head's columns taken out."""
        F, A = self.slopes(st), np.vstack([st["E"], st["Z"]])
        FE = F @ A.T / self.n
        M = st["G"][1:, 1:] + sl.RIDGE * np.diag(st["size"])
        return FE @ np.r_[1.0, -st["c"]], F @ F.T / self.n - FE[:, 1:] @ np.linalg.solve(M, FE[:, 1:].T)

    def descend(self, th, limit):
        """As second_layer.Training.descend."""
        st, lam, steps, stop = self.state(th), 1e-3, 0, "limit"
        if not self.both and not len(th.V):
            return {"th": th, "f": st["f"], "mse": st["mse"], "steps": 0, "stop": "nothing to train"}
        while steps < limit:
            g, J = self.normal(st)
            scale, new = np.maximum(np.diag(J), 1e-12 * st["f"]), None
            while lam < 1e8:
                trial = self.state(st["th"].moved(np.linalg.solve(J + lam * np.diag(scale), g), self.both))
                if trial["f"] < st["f"]:
                    new = trial
                    break
                lam *= 10
            if new is None:
                stop = "no step"
                break
            steps, gain, st, lam = steps + 1, st["f"] - new["f"], new, max(lam / 10, 1e-9)
            if gain < sl.TOL * st["f"]:
                stop = "tolerance"
                break
        return {"th": st["th"], "f": st["f"], "mse": st["mse"], "steps": steps, "stop": stop}

    def directions(self, th):
        """Unit eigenvectors of M (see above) with the largest and the smallest eigenvalue."""
        st = self.state(th)
        q = sl.filtered(self.m.x.alpha, self.errors(st)[None, ::-1])[0][0, ::-1]
        X = st["W"][self.m.at]
        v = np.linalg.eigh((X * q) @ X.T)[1]
        return v[:, -1], v[:, 0]


def grow(model, kind, most, limit, rng):
    """([runs with 1 node, with 2, ...], CPU seconds of each). Four starts for each number: the best model so far and a
    new node at either eigenvector or at a random direction; and all nodes at random directions. Above three nodes (a
    diagnostic) only the first two. The exponents start at 2 (eigenvectors) and 1/2 (random): at 1 every node is in the
    head. sum |w_i| starts at 1/2."""
    problem, best, out, seconds = Training(model), model.start(kind), [], []

    def row(w, d):
        return w / np.linalg.norm(w) if kind == "square" else power_row(0.5 * w / np.abs(w).sum(), d)
    for k in range(1, most + 1):
        tic = time.process_time()
        up, down = problem.directions(best)
        R = rng.standard_normal((k + 1, model.p))
        starts = [np.vstack([best.V, row(w, d)]) for w, d in ((up, 2.0), (down, 2.0), (R[0], 0.5))]
        starts.append(np.array([row(w, 0.5) for w in R[1:]]))
        runs = [problem.descend(Layer(kind, V, best.phi, best.s), limit) for V in (starts if k <= 3 else starts[:2])]
        out.append(runs)
        seconds.append(time.process_time() - tic)
        best = min(runs, key=lambda r: r["f"])["th"]
    return out, seconds


class Windows(sl.Windows):
    """second_layer.Windows with nodes among the columns."""

    def forecast(self, use, four=(), single=0):
        if not single:
            return super().forecast(use, four)
        on, h, out = np.r_[0, np.asarray(use) + 1], np.arange(1, self.H + 1), []
        for (lo, o), G, last, slope in zip(self.windows, self.G, self.last, self.slope):
            G = G[np.ix_(on, on)]
            c = sl.solve(G, sizes(G, single))
            z = np.r_[1.0, -c]
            out.append(last[on] @ z + (slope[on] @ z) * h + c @ self.W[np.ix_(use, np.arange(o, o + self.H))])
        return np.array(out)
