# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Prototype outside the package: a second layer of warps for TwistTS, and a season-dependent shape.

CLOCKS. From 0.38.0 the package counts a clock from the other side of the cycle: psi' = atan(k tan psi),
psi = pi (t + t0) / m. The study keeps the form of the recorded runs, w(u) = 1/2 + atan(k tan(pi (u - 1/2))) / pi with
u = (t + shift) / m: the same function when shift = t0 + m / 2 (package_shifts below). Only terms whose multipliers
add up to an odd number change sign, so fits, forecasts and seeds of the recorded runs stay valid.

Starts from an ordinary fit of TwistTS (arm A): its clocks, terms and smoothing parameter alpha. A yearly clock
(shift 0, k = 1) is added. e^(2 pi i w), w the tan warp of u with shape k, is the Moebius map (z + r) / (1 + r z) of
z = e^(2 pi i u) with r = (k - 1) / (k + 1), so all waves are products of powers of unit complex numbers.

  layer 1  z_c: warped clocks c (shift phi_c as a share of the period, log shape s_c). In arm K the log shape of a
           short clock is s_c + sum_b (B cos 2 pi w_b + C sin 2 pi w_b), b the longer clocks as fitted in A.
  layer 2  node (a, b, na, nb, H): zeta = z_a^na z_b^nb, warped to (zeta + r) / (1 + conj(r) zeta), powers 1..H.
           r real: a shape only (kappa, as agreed). r complex: a shape and a location (kappa and phi of the warp;
           then (kappa, phi) and (1/kappa, phi + 1/2), the same function, are the same r, and kappa = 1 is no
           special point). Parameters: S = log kappa times (cos, sin) of the location.
  head     sines and cosines of all waves, ridge as in the package.

OBJECTIVE. Mean squared one-step error at the alpha of A plus the ridge, the weights solved for every value of the
shapes. The values of the level of A cannot be kept: they hold what A misses (rank_one_prototype.py, LEVEL).
Minimised by Levenberg-Marquardt with exact slopes (variable projection), log shapes within +-log 10 and the relative
tolerance 1e-7, both as in twist/search.py.
"""
from math import gcd

import numpy as np
from scipy.signal import lfilter

RIDGE, WIDE, TOL, MOST_STEPS = 1e-6, np.log(10.0), 1e-7, 50
PATIENCE, MOST = 4, 20                                  # as twist/search.py
STOPS = []                                              # why every descent ended: "limit", "tolerance", "no step"


def filtered(alpha, W):
    """(one-step errors, one-step predictions) of SES from a start of zero, for every row."""
    P = lfilter([0.0, alpha], [1.0, alpha - 1.0], W, axis=-1)
    return W - P, P


def moebius(z, r):
    return (z + r) / (1 + np.conj(r) * z)


def package_shifts(t0, m):
    """The shifts of the clocks here, as shares of the periods, for t0 of the package (0.38.0 and later)."""
    return np.asarray(t0) / np.asarray(m) + 0.5


def angle_by_angle(z, r):
    """Derivative of the angle of moebius(z, r) with respect to the angle of z."""
    return (1 - np.abs(r) ** 2) / np.abs(1 + np.conj(r) * z) ** 2


def r_of(S):
    """r of S = log kappa x (cos, sin), and its derivatives with respect to the two numbers."""
    q = np.hypot(*S)
    f = 0.5 if q < 1e-6 else np.tanh(q / 2) / q
    g = 0.0 if q < 1e-6 else ((1 - np.tanh(q / 2) ** 2) / 2 - f) / q ** 2
    s = complex(*S)
    return f * s, (f + g * S[0] * s, 1j * f + g * S[1] * s)


def powers(z, n):
    return z ** int(n) if n >= 0 else np.conj(z) ** int(-n)


def solve(G, size):
    """Ridge weights from the Gram matrix of (y, columns); size: ridge weight of every column."""
    return np.linalg.solve(G[1:, 1:] + RIDGE * np.diag(size), G[1:, 0])


def pair_size(G):
    """The ridge weights of twist.layers.wave_power: mean squares of sine and cosine added."""
    return np.repeat(np.diag(G)[1:].reshape(-1, 2).sum(1), 2)


class Layers:
    """Values of all parameters: phi, s (per clock), mod (clock -> {longer clock: 2 numbers}), nodes and S."""

    def __init__(self, phi, s, nodes=(), S=None, mod=None):
        self.phi, self.s = np.array(phi, dtype=float), np.array(s, dtype=float)
        self.nodes, self.S = list(nodes), np.zeros((len(nodes), 2)) if S is None else np.array(S, dtype=float)
        self.mod = {} if mod is None else {k: np.array(v, dtype=float) for k, v in mod.items()}

    def copy(self):
        return Layers(self.phi, self.s, self.nodes, self.S, self.mod)

    def get(self, name):
        kind, i, j = name
        return self.phi[i] if kind == "phi" else self.s[i] if kind == "s" else self.S[i, j] if kind == "S" else self.mod[i, j[0]][j[1]]

    def add(self, names, step):
        """The parameters `names` moved by step, log shapes kept within +-log 10."""
        new = self.copy()
        for (kind, i, j), d in zip(names, step):
            if kind == "phi":
                new.phi[i] += d
            elif kind == "s":
                new.s[i] = np.clip(new.s[i] + d, -WIDE, WIDE)
            elif kind == "S":
                new.S[i, j] = np.clip(new.S[i, j] + d, -WIDE, WIDE)
            else:
                new.mod[i, j[0]][j[1]] = np.clip(new.mod[i, j[0]][j[1]] + d, -WIDE, WIDE)
        return new


class Series:
    """One series: y, times t, training length n, and the ordinary fit. year: harmonics of the yearly clock."""

    def __init__(self, y, t, n, lags, params, year=2):
        self.y, self.n, self.lags = np.asarray(y, dtype=float), n, lags
        self.alpha = float(params["level"]["alpha"])
        C, own = len(lags), len(params["m"])
        self.C = C
        phi, s = np.zeros(C), np.zeros(C)
        phi[:own], s[:own] = package_shifts(params["t0"], params["m"]), np.log(params["k"])
        self.start = Layers(phi, s)
        self.terms = [tuple(r) + (0,) * (C - own) for r in np.asarray(params["N"]).astype(int).tolist()]
        self.year = [(0,) * (C - 1) + (m,) for m in range(1, year + 1)]
        self.u = np.stack([np.remainder(t, p) / p for p in lags])
        self.angles = [np.angle(z) for z in self.clocks(self.start)]        # of the clocks of A: the modulators

    # ------------------------------------------------------------------ waves
    def shape(self, th, c, part=slice(None)):
        L = th.s[c]
        for (i, b), v in th.mod.items():
            if i == c:
                L = L + v[0] * np.cos(self.angles[b][part]) + v[1] * np.sin(self.angles[b][part])
        return L

    def clocks(self, th, part=slice(None)):
        return [moebius(np.exp(2j * np.pi * (self.u[c, part] + th.phi[c])), np.tanh(self.shape(th, c, part) / 2))
                for c in range(self.C)]

    def waves(self, th, terms, part=slice(None), nodes=None):
        """Complex rows: the terms, then the powers of the nodes (all, or those listed)."""
        z = self.clocks(th, part)
        out = [np.prod([powers(z[c], n) for c, n in enumerate(row) if n], axis=0) for row in terms]
        for j in range(len(th.nodes)) if nodes is None else nodes:
            a, b, na, nb, H = th.nodes[j]
            v = moebius(powers(z[a], na) * powers(z[b], nb), r_of(th.S[j])[0])
            out += list(np.cumprod(np.broadcast_to(v, (H, len(v))), axis=0))
        return np.array(out)

    @staticmethod
    def rows(W):
        """Real rows: sine, cosine of every complex row."""
        return np.stack([W.imag, W.real], axis=1).reshape(-1, W.shape[-1])

    def columns(self, th, terms):
        return self.rows(self.waves(th, terms))

    # ------------------------------------------------------------------ training
    def objective(self, th, terms, free=()):
        return Training(self, terms, th, free).state(th)["f"]

    def train(self, starts, terms, free):
        """The best of the starts; the runs in the order of the starts."""
        problem = Training(self, terms, starts[0], free)
        runs = [problem.descend(th) for th in starts]
        return min(runs, key=lambda r: r["f"]), runs

    # ------------------------------------------------------------------ growth
    def grow(self, th, terms, free_of, candidates, cv):
        """Nodes added one at a time. free_of(j): names of the parameters of node j. cv(th): mean squared
        error over rolling origins. Returns the layers of every size and their errors."""
        path, errors = [th], [cv(th)]
        store = {}
        while len(errors) - 1 - int(np.argmin(errors)) < PATIENCE and len(path) <= MOST:
            now, free = path[-1], [x for j in range(len(path[-1].nodes)) for x in free_of(j)]
            problem = Training(self, terms, now, free)
            rows = [c for c in candidates(now.nodes) if c not in now.nodes]
            if not rows:
                break
            for c in rows:
                if c not in store:
                    flat = Layers(now.phi, now.s, [c])
                    store[c] = problem.project(filtered(self.alpha, self.rows(self.waves(flat, [], slice(0, self.n)))) [0])
            gains = problem.gains(now, [store[c] for c in rows])
            new = Layers(now.phi, now.s, now.nodes + [rows[int(np.argmax(gains))]], np.vstack([now.S, np.zeros(2)]))
            first = Training(self, terms, new, free_of(len(new.nodes) - 1)).descend(new)["th"]
            free = free + list(free_of(len(new.nodes) - 1))
            path.append(Training(self, terms, first, free).descend(first)["th"])
            errors.append(cv(path[-1]))
        return path, errors


class Training:
    """The objective of the parameters `free` (names); waves that none of them moves are filtered once."""

    def __init__(self, series, terms, th, free):
        self.x, self.free, self.part = series, list(free), slice(0, series.n)
        moved = {i for kind, i, _ in free if kind != "S"}
        node = {i for kind, i, _ in free if kind == "S"} | {j for j, v in enumerate(th.nodes) if moved & set(v[:2])}
        self.terms = [r for r in terms if any(r[c] for c in moved)]
        fixed = [r for r in terms if r not in self.terms]
        self.nodes, still = sorted(node), [j for j in range(len(th.nodes)) if j not in node]
        n, a = series.n, series.alpha
        g = np.exp(np.log1p(-a) * np.arange(n))
        self.Q = np.linalg.qr(np.stack([g, filtered(a, np.arange(n, dtype=float))[0]]).T)[0].T
        W = series.y[None, :n]
        if fixed or still:
            W = np.vstack([W, series.rows(series.waves(th, fixed, self.part, still))])
        self.E = self.project(filtered(a, W)[0])
        self.G = self.E @ self.E.T / n
        self.th = th

    def project(self, E):
        return E - (E @ self.Q.T) @ self.Q

    def state(self, th):
        W = self.x.waves(th, self.terms, self.part, self.nodes)
        if len(W):
            Z = self.project(filtered(self.x.alpha, self.x.rows(W))[0])
            B, D = Z @ self.E.T / self.x.n, Z @ Z.T / self.x.n
            G = np.block([[self.G, B.T], [B, D]])
        else:
            Z, G = np.zeros((0, self.x.n)), self.G
        size = pair_size(G)
        c = solve(G, size)
        z = np.r_[1.0, -c]
        mse = float(z @ G @ z)
        return {"th": th, "W": W, "Z": Z, "G": G, "size": size, "c": c, "mse": mse, "f": mse + RIDGE * float(size @ c ** 2)}

    def slopes(self, st):
        """Filtered change of the fit with every free parameter, weights held."""
        x, th, part = self.x, st["th"], self.part
        c = st["c"][len(self.G) - 1:].reshape(-1, 2)
        B = c[:, :1] * st["W"].real - c[:, 1:] * st["W"].imag               # by the angle of every wave
        by_clock, by_node, at = [0.0] * x.C, {}, len(self.terms)
        for row, v in zip(self.terms, B):
            for i, m in enumerate(row):
                if m:
                    by_clock[i] = by_clock[i] + m * v
        z = x.clocks(th, part)
        for j in self.nodes:
            a, b, na, nb, H = th.nodes[j]
            v = np.arange(1, H + 1) @ B[at:at + H]
            at += H
            zeta, (r, dr) = powers(z[a], na) * powers(z[b], nb), r_of(th.S[j])
            by_node[j] = [2 * (d * np.conj(zeta) / (1 + r * np.conj(zeta))).imag * v for d in dr]
            v = v * angle_by_angle(zeta, r)
            by_clock[a], by_clock[b] = by_clock[a] + na * v, by_clock[b] + nb * v
        out, seen = [], {}
        for kind, i, j in self.free:
            if kind == "S":
                out.append(by_node[i][j])
                continue
            if i not in seen:
                u, r = np.exp(2j * np.pi * (x.u[i, part] + th.phi[i])), np.tanh(x.shape(th, i, part) / 2)
                seen[i] = (2 * np.pi * angle_by_angle(u, r) * by_clock[i],
                           (1 - r ** 2) * (np.conj(u) / (1 + r * np.conj(u))).imag * by_clock[i])
            d = seen[i][0 if kind == "phi" else 1]
            if kind == "mod":
                d = d * (np.cos, np.sin)[j[1]](x.angles[j[0]][part])
            out.append(d)
        return self.project(filtered(x.alpha, np.array(out))[0])

    def inverse_rows(self, st, F):
        """(F E', what is left of F F' after the columns of the model are taken out)."""
        n = self.x.n
        FE = np.hstack([F @ self.E.T, F @ st["Z"].T]) / n
        M = st["G"][1:, 1:] + RIDGE * np.diag(st["size"])
        return FE, F @ F.T / n - FE[:, 1:] @ np.linalg.solve(M, FE[:, 1:].T)

    def descend(self, th):
        st, lam, steps, stop = self.state(th), 1e-3, 0, "limit"
        while self.free and steps < MOST_STEPS:
            FE, J = self.inverse_rows(st, self.slopes(st))
            g = FE @ np.r_[1.0, -st["c"]]
            scale, new = np.maximum(np.diag(J), 1e-12 * st["f"]), None
            while lam < 1e8:
                trial = self.state(st["th"].add(self.free, np.linalg.solve(J + lam * np.diag(scale), g)))
                if trial["f"] < st["f"]:
                    new = trial
                    break
                lam *= 10
            if new is None:
                stop = "no step"
                break
            steps, gain, st, lam = steps + 1, st["f"] - new["f"], new, max(lam / 10, 1e-9)
            if gain < TOL * st["f"]:
                stop = "tolerance"
                break
        if self.free:
            STOPS.append(stop)
        return {"th": st["th"], "f": st["f"], "mse": st["mse"], "steps": steps}

    def slope(self, th):
        """Size of the gradient, free of units: the largest absolute correlation-like ratio g_i / sqrt(J_ii f) of the
        errors and the change of the fit with a parameter; 0 at a minimum. A log shape on its bound that is pushed
        outwards does not count."""
        if not self.free:
            return 0.0
        st = self.state(th)
        FE, J = self.inverse_rows(st, self.slopes(st))
        g, now = FE @ np.r_[1.0, -st["c"]], np.array([th.get(v) for v in self.free])
        held = np.array([v[0] != "phi" for v in self.free]) & (np.abs(now) >= WIDE) & (g * now > 0)
        return float(np.max(np.where(held, 0.0, np.abs(g)) / np.sqrt(np.maximum(np.diag(J), 1e-12 * st["f"]) * st["f"])))

    def gains(self, th, blocks):
        """Drop in the objective when a block of filtered, projected rows is added, shapes held."""
        st, sizes = self.state(th), np.cumsum([0] + [len(b) for b in blocks])
        F = np.vstack(blocks)
        FE, J = self.inverse_rows(st, F)
        b, size = FE @ np.r_[1.0, -st["c"]], np.repeat((np.sum(F ** 2, axis=1) / self.x.n).reshape(-1, 2).sum(1), 2)
        out = []
        for lo, hi in zip(sizes[:-1], sizes[1:]):
            s = slice(lo, hi)
            out.append(float(b[s] @ np.linalg.solve(J[s, s] + RIDGE * np.diag(size[s]), b[s])))
        return out


# -------------------------------------------------------------------------------- forecasts from many windows
class Windows:
    """Weights and forecasts of many sets of columns on many windows [lo, o), shapes and alpha held. The same
    solve as Solver.window of simulate.py; the rows are filtered once and the Gram matrix is summed over pieces."""

    def __init__(self, alpha, y, W, windows, H):
        self.alpha, self.W, self.windows, self.H, self.N = alpha, W, windows, H, len(y)
        a, stop = alpha, max(o for _, o in windows)
        E, P = filtered(a, np.vstack([y, W]))
        cuts = sorted({x for w in windows for x in w})
        piece = {(p, q): E[:, p:q] @ E[:, p:q].T for p, q in zip(cuts[:-1], cuts[1:])}
        longest = max(o - lo for lo, o in windows)
        g = np.exp(np.log1p(-a) * np.arange(longest + 1))
        tau, before = filtered(a, np.arange(longest + 1, dtype=float))
        self.G, self.last, self.slope = [], [], []
        for lo, o in windows:
            m = o - lo
            G = sum(v for (p, q), v in piece.items() if p >= lo and q <= o)
            A, p0 = np.stack([g[:m], tau[:m]]), P[:, lo]
            h = E[:, lo:o] @ g[:m]
            G = G + np.outer(p0, h) + np.outer(h, p0) + np.outer(p0, p0) * (g[:m] @ g[:m])   # the start at lo is zero
            EA = E[:, lo:o] @ A.T + np.outer(p0, A @ A[0])
            l0, d = np.linalg.solve(A @ A.T, EA.T)
            self.G.append((G - EA @ np.vstack([l0, d])) / m)
            end = (1 - a) * P[:, o - 1] + a * np.concatenate([[y[o - 1]], W[:, o - 1]]) - g[m] * p0
            self.last.append(end + g[m] * l0 + d * (m - 1 - before[m]))
            self.slope.append(0.5 * d)

    def forecast(self, use, four=()):
        """Forecasts (windows x H) of the columns `use`; four: those that come in products of four."""
        on, h, out = np.r_[0, np.asarray(use) + 1], np.arange(1, self.H + 1), []
        for (lo, o), G, last, slope in zip(self.windows, self.G, self.last, self.slope):
            G = G[np.ix_(on, on)]
            c = solve(G, pair_size(G) if not len(four) else sizes_with_products(G, four))
            z = np.r_[1.0, -c]
            out.append(last[on] @ z + (slope[on] @ z) * h + c @ self.W[np.ix_(use, np.arange(o, o + self.H))])
        return np.array(out)


def sizes_with_products(G, four):
    """Ridge weights when the last columns are blocks of products (I, J): as Solver of simulate.py."""
    d = np.diag(G)[1:]
    own = len(d) - sum(4 * i * j for i, j in four)
    out, at = [np.repeat(d[:own].reshape(-1, 2).sum(1), 2)], own
    for I, J in four:
        v = d[at:at + 4 * I * J].reshape(2, I, 2, J).sum((0, 2)) / 2
        out.append(np.tile(v, (2, 2)).ravel())
        at += 4 * I * J
    return np.concatenate(out)
