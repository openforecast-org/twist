# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Rules for the square second layer (mixing_layer.py): which harmonics feed it, and how its nodes start.

HARMONICS of every clock among the signals x of layer 2, and in the products of Full. Clocks from short to long.
  cap        shortest cycle: n < m / 2, m observations per cycle (the bound of the search of the package); a longer
             cycle: n <= half its ratio to the next shorter one. A higher harmonic of the long cycle is as fast as a
             wave around the first harmonic of the shorter one, so it is an interaction and belongs to layer 2.
             Hourly 11, 3, 26; daily 3, 26; with a month (24, 168, 730.5, 8766) 11, 3, 2, 6.
  fixed      day 4, week 3, month 2, year 2; daily data: week 3, year 2
  auto       cap, and within it: for the clocks of Basic, the harmonics that harmonics="auto" chose for them on the
             training sample. For the year, which Basic lacks and the search of the package refuses with three cycles or
             fewer (all hourly samples here), the same kind of search on the unwarped yearly clock, on all data sets:
             from the first harmonic, add the one that lowers the training objective most (up to two above the
             highest one), stop 4 terms after the lowest error over the rolling origins of the study inside the
             training sample, keep the number with the lowest error. The first harmonic always stays, as there.
  spectrum   cap, and within it a harmonic whose periodogram ordinate is more than 10 times the median of its 40
             nearest neighbours; for pure noise the chance is 2 ** -10, about 0.001, whatever its level there. The
             series: first differences of the training sample, cut at its start to whole weeks (so that day and week
             do not leak). The neighbours: whole numbers of steps 1 / N from the harmonic (N: length), above 0 and
             below 1/2, and at least 0.9 / N away from every harmonic within the cap of any clock. A clock with no such
             harmonic keeps its first one.

START FROM FULL: the weights of the products of Full, fitted on the training sample, are a symmetric matrix B with an
empty diagonal block for every clock: the products add up to x'Bx. Node j starts at the eigenvector of B with the j-th
largest absolute eigenvalue; one descent, nothing random.
"""
import time

import numpy as np

import mixing_layer as ml
import second_layer as sl
import simulate_layers as new

FIXED = {"hourly": ((1, 2, 3, 4), (1, 2, 3), (1, 2)), "daily": ((1, 2, 3), (1, 2)), "four": ((1, 2, 3, 4), (1, 2, 3), (1, 2), (1, 2))}
CLEAR, NEAR, APART, PATIENCE = 10.0, 40, 0.9, 4


def caps(lags):
    """Largest harmonic of every clock, periods in observations, from short to long."""
    return [int(np.ceil(lags[0] / 2)) - 1] + [int(b / a / 2) for a, b in zip(lags[:-1], lags[1:])]


def auto_orders(x, cv, H):
    top, out = caps(x.lags), []
    for c in range(x.C - 1):
        own = {r[c] for r in x.terms if sum(v != 0 for v in r) == 1 and 0 < r[c] <= top[c]}
        out.append(tuple(sorted(own | {1})))
    return (*out, year_orders(x, top[-1], cv, H))


def year_orders(x, top, cv, H):
    rows = x.terms + [(0,) * (x.C - 1) + (m,) for m in range(1, top + 1)]
    W, own = x.columns(x.start, rows), len(x.terms)
    problem = sl.Training(x, rows, x.start, ())
    solver, pair = sl.Windows(x.alpha, x.y, W, cv, H), lambda ks: np.array([[2 * k, 2 * k + 1] for k in ks]).ravel()

    def error(have):
        fc = solver.forecast(pair([*range(own), *(own + m - 1 for m in have)]))
        return float(np.mean([(x.y[o:o + H] - f) ** 2 for (_, o), f in zip(cv, fc)]))

    def objective(have):
        on = np.r_[0, pair([*range(own), *(own + m - 1 for m in have)]) + 1]
        G = problem.G[np.ix_(on, on)]
        size = sl.pair_size(G)
        c = sl.solve(G, size)
        z = np.r_[1.0, -c]
        return float(z @ G @ z) + sl.RIDGE * float(size @ c ** 2)
    path = [[1]]
    errors = [error(path[0])]
    while len(errors) - 1 - int(np.argmin(errors)) < PATIENCE:
        more = [m for m in range(1, min(max(path[-1]) + 2, top) + 1) if m not in path[-1]]
        if not more:
            break
        path.append(path[-1] + [min(more, key=lambda m: objective(path[-1] + [m]))])
        errors.append(error(path[-1]))
    return tuple(sorted(path[int(np.argmin(errors))]))


def spectrum_orders(y, lags, week):
    """(orders, ratios of the ordinates to the median of their neighbours). week: observations in a week."""
    d = np.diff(np.asarray(y)[len(y) % week:])
    top, N, t = caps(lags), len(d), np.arange(len(d))
    every = np.array([m / p for p, h in zip(lags, top) for m in range(1, h + 1)])
    out, ratios, step = [], [], np.r_[np.arange(0, N // 2), np.arange(-(N // 2), 0)]
    for p, h in zip(lags, top):
        r = []
        for m in range(1, h + 1):
            P = np.abs(np.fft.fft((d - d.mean()) * np.exp(-2j * np.pi * m / p * t))) ** 2
            order = np.argsort(np.abs(step), kind="stable")[1:20 * NEAR + 1]
            f = m / p + step[order] / N
            free = (f > 0.5 / N) & (f < 0.5) & (np.abs(f[:, None] - every).min(1) >= APART / N)
            r.append(float(P[0] / np.median(P[order[free][:NEAR]])))
        ratios.append(r)
        out.append(tuple(m for m, v in enumerate(r, 1) if v > CLEAR) or (1,))
    return tuple(out), ratios


def form_of_full(model, orders, F, four):
    """(B, weights) of Full on the training sample: Basic's terms and the products F."""
    T, own = ml.Training(model), 2 * len(model.x.terms)
    E = np.vstack([T.E[:1 + own], T.through(F[:, :T.n])])
    G = E @ E.T / T.n
    c = sl.solve(G, sl.sizes_with_products(G, four))[own:]
    at, first = [], 0
    for h in orders:                                # rows of fa_rows: sines of all harmonics, then cosines
        at.append(np.r_[first + 2 * np.arange(len(h)), first + 2 * np.arange(len(h)) + 1])
        first += 2 * len(h)
    B, done = np.zeros((first, first)), 0
    for i in range(len(orders)):
        for j in range(i + 1, len(orders)):
            k = len(at[i]) * len(at[j])
            B[np.ix_(at[i], at[j])] = c[done:done + k].reshape(len(at[i]), len(at[j])) / 2
            done += k
    return B + B.T


def leading(B, J):
    """(J eigenvectors with the largest absolute eigenvalues, as rows; all absolute eigenvalues, falling)."""
    v, U = np.linalg.eigh(B)
    order = np.argsort(-np.abs(v), kind="stable")
    return U[:, order[:J]].T, np.abs(v[order])


class Rule:
    """All fits of one rule on one series."""

    def __init__(self, x, freq, orders, limit):
        tic = time.process_time()
        self.x, self.orders, self.limit = x, orders, limit
        self.model = ml.Model(x, orders)
        self.F, self.four = new.fa_rows(x, freq, orders)
        self.layers, self.cpu, self.steps, self.stop, self.f, self.runs = {}, {}, {}, {}, {}, {}
        self.B = form_of_full(self.model, orders, self.F, self.four)
        self.cpu["Full"] = self.cpu["Full+"] = time.process_time() - tic
        self.f["Basic+"] = ml.Training(self.model).state(self.model.start())["f"]
        self.layers["Basic+"] = self.model.start()

    def keep(self, name, run, cpu):
        self.layers[name], self.cpu[name], self.f[name] = run["th"], cpu, run["f"]
        self.steps[name], self.stop[name] = run["steps"], run["stop"] == "limit"

    def grow(self, most, seed):
        runs, seconds = ml.grow(self.model, "square", most, self.limit, np.random.default_rng([*seed, False]), most)
        for k, r in enumerate(runs, 1):
            self.keep(f"Square {k}", min(r, key=lambda v: v["f"]), sum(seconds[:k]))
            self.runs[k] = r

    def from_full(self, sizes):
        for J in sizes:
            tic = time.process_time()
            V = leading(self.B, J)[0]
            r = ml.Training(self.model).descend(ml.Layer("square", V, self.x.start.phi, self.x.start.s), self.limit)
            self.keep(f"Square {J} from Full", r, self.cpu["Full"] + time.process_time() - tic)

    def by_origins(self, cv, H, top=3):
        """The earlier rule: 0 to `top` nodes, the lowest error over rolling origins inside the training sample."""
        tic, errors = time.process_time(), []
        path = ["Basic+"] + [f"Square {k}" for k in range(1, top + 1)]
        for a in path:
            W = self.model.columns(self.layers[a])
            fc = ml.Windows(self.x.alpha, self.x.y, W, cv, H).forecast(np.arange(len(W)), (), len(self.layers[a].V))
            errors.append(float(np.mean([(self.x.y[o:o + H] - f) ** 2 for (_, o), f in zip(cv, fc)])))
        k = int(np.argmin(errors))
        self.layers["Square-auto"], self.f["Square-auto"] = self.layers[path[k]], self.f[path[k]]
        self.stop["Square-auto"], self.steps["Square-auto"] = self.stop.get(path[k], False), self.steps.get(path[k], 0)
        self.cpu["Square-auto"] = self.cpu[path[-1]] + time.process_time() - tic
        return k

    def forecasts(self, windows, H, average, products=True):
        """({arm: forecasts of the windows}, {arm: [head columns, trained numbers beyond Basic]}). "average J" for the
        sizes `average`: the mean of the forecasts of the starts; (J, i): start i."""
        x, m, own, plain = self.x, self.model, 2 * len(self.x.terms), 2 * len(self.model.terms)
        head, use, size = m.head(x.start), {}, {}
        W, top = [head], plain
        if products:
            W.append(self.F)
            full = np.arange(plain, plain + len(self.F))
            use = {"Basic": (np.arange(own), (), 0), "Full": (np.r_[:own, full], self.four, 0), "Full+": (np.r_[:plain, full], self.four, 0)}
            top += len(self.F)
        every = {**self.layers, **{(J, i): r["th"] for J in average for i, r in enumerate(self.runs[J])}}
        for a, th in every.items():
            Z = m.nodes(th, head[m.at])[0]
            W.append(Z)
            use[a] = (np.r_[:plain, top:top + len(Z)].astype(int), (), len(Z))
            top += len(Z)
        solver = ml.Windows(x.alpha, x.y, np.vstack(W), windows, H)
        out = {a: solver.forecast(*u) for a, u in use.items()}
        for a, u in use.items():
            if isinstance(a, str):
                size[a] = [len(u[0]), u[2] * (m.p - 1)]
        for J in average:
            a = f"Square {J} average"
            out[a], n = np.mean([out[J, i] for i in range(len(self.runs[J]))], axis=0), len(self.runs[J])
            size[a], self.cpu[a], self.stop[a] = [n * v for v in size[f"Square {J}"]], self.cpu[f"Square {J}"], any(r["stop"] == "limit" for r in self.runs[J])
        return out, size
