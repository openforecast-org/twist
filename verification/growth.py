# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Can a one-layer Twist grow unit by unit, with rolling origins choosing the number of units,
instead of unit_penalty?

A new unit starts as the pattern (exponent 1) that explains most of the residuals: a cycle in
time, a wave in the angle of a feature, a cycle whose phase moves with a feature, or a wave in two
features. Then all units are trained again by Levenberg-Marquardt with the head solved (variable
projection). The number of units has the lowest MSE over 4 rolling origins, each forecasting the
next tenth of the sample; growth stops after 4 units without an improvement.
In the first run, this stopped at 4 units at two origins of "time-y": the fifth was slow, less than
two cycles in the sample, extrapolated badly, and stayed in every larger network. Since then the
network is also grown without such slow units, and the rolling origins choose between the two ways.
Because of that change, the comparison is repeated on five new simulated series ("new-..."), 10
draws each, against the penalty with 10 restarts. There, a cycle with a rising frequency
("new-speed") was missed in 3 of 10 draws, because every unit started with exponent 1. Since then
cycles are also looked for in warped time, t^d with d of 0.5, 0.7, 1.4 and 2, and the new series
have 10 more draws ("fresh"), not looked at before.
Series and origins of network_size.py, and "shift" of the experiment with the skip connection.
Fixed in advance: it replaces unit_penalty if its holdout RMSE relative to one layer of 16 with the
penalty is at most 1.00 in geometric mean over the eight series and at most 1.10 on each, and the same on
the new series. Reported
too: the number of units kept in noise without any pattern (1000 observations, one feature).

Usage:  nice -n 19 python verification/growth.py run WORKERS | summary SKIP_JSON      (run resumes)
"""
import itertools
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import network_size as N  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from twist.level import on_grid  # noqa: E402

FILE = os.path.join(HERE, "results", "growth.json")
CASES = N.CASES + ["shift"]
NEW = ["new-drift", "new-product", "new-features", "new-speed", "new-sharp"]
NOISE = {"noise": 0.0, "noise-ar": 0.8}
ORIGINS, PATIENCE, MOST, SHIFT = 4, 4, 30, 0.02


def data(case, o=0):
    if case in NOISE:
        rng = np.random.default_rng([o, len(case)])
        e = rng.normal(size=1100)
        for i in range(1, 1100):
            e[i] = NOISE[case] * e[i - 1] + math.sqrt(1 - NOISE[case] ** 2) * e[i]
        return np.column_stack([rng.uniform(-1, 1, 1100), np.arange(1100.0)]), e, 100
    if case == "shift":
        rng = np.random.default_rng(5)
        t, x = np.arange(1100.0), rng.uniform(-1, 1, 1100)
        return np.column_stack([x, t]), np.sin(2 * np.pi * t / 24 + 2 * x ** 2) + 0.2 * rng.normal(size=1100), 100
    if case in NEW:
        rng = np.random.default_rng([o, 100 + NEW.index(case)])
        t, x = np.arange(1100.0), rng.uniform(-1, 1, (1100, 2))
        e, day, week = 0.4 * rng.normal(size=1100), 2 * np.pi * t / 24, 2 * np.pi * t / 168
        if case == "new-drift":           # cycles on a slowly changing level
            w = np.convolve(np.cumsum(rng.normal(size=1500)), np.ones(401) / 401, "valid")
            return t[:, None], np.sin(day) + 0.5 * np.sin(week + 1) + (w - w.mean()) / w.std() + e, 100
        if case == "new-product":         # a feature scales the cycle
            return np.column_stack([x[:, 0], t]), (1 + x[:, 0]) * np.sin(day) + 0.5 * np.sin(week) + e, 100
        if case == "new-features":        # non-linear effects of the features, hardly any time
            return np.column_stack([x, t]), 2 * x[:, 0] ** 2 + np.tanh(3 * x[:, 1]) + 0.3 * np.sin(day) + e, 100
        if case == "new-speed":           # the frequency rises over time
            return t[:, None], np.sin(2 * np.pi * 15 * ((t + 20) / 1100) ** 1.4) + 0.5 * np.sin(day / 2) + e, 100
        y = sum(a * np.sin(k * day + k) for k, a in enumerate((1, 0.5, 0.4, 0.3, 0.3), 1)) + 0.5 * np.sin(week)
        return t[:, None], y + e, 100
    return N.data(case)


class Net:
    """One layer: g = A z^d, z = (sum_i w_i x_i + w_t (tau + s) / (1 + s)) / A, A = sum w.
    theta: per unit the weights w >= 0 (2 per feature, 1 for time), log d, log s."""

    def __init__(self, X, y, slow=True, ridge=1e-4):
        self.slow = slow               # may units start with less than two cycles in the sample?
        self.lo, self.hi = X.min(0), X.max(0)
        self.x, self.tau = self.encode(X)
        self.mean, self.sd = y.mean(), y.std()
        self.y, self.ridge = (y - self.mean) / self.sd, ridge
        self.q = self.x.shape[1] + 3
        self.theta = np.zeros((0, self.q))
        self.solve()

    def encode(self, X):
        u = (X - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        a = np.arccos(np.clip(0.99 * (2 * u[:, :-1] - 1), -0.99, 0.99)) / math.pi
        return np.stack([a, 1 - a], 2).reshape(len(X), -1), u[:, -1]

    def phases(self, theta, x, tau, slopes=False):
        g, dg = [], []
        for r in theta:
            w, d, s = r[:-2], math.exp(r[-2]), math.exp(r[-1])
            A, T = max(w.sum(), 1e-12), (tau + s) / (1 + s)
            z = np.maximum((x @ w[:-1] + w[-1] * T) / A, 1e-300)
            p = z ** d
            g.append(A * p)
            if slopes:
                b = d * p / z
                f = np.column_stack([x, T])
                dg.append(np.column_stack([p[:, None] + b[:, None] * (f - z[:, None]), A * d * p * np.log(z),
                                           b * w[-1] * s * (1 - tau) / (1 + s) ** 2]))
        g = np.array(g).T if g else np.zeros((len(tau), 0))
        return (g, dg) if slopes else g

    @staticmethod
    def waves(g):
        return np.hstack([np.sin(g), np.cos(g)])

    def solve(self, theta=None, slopes=False):
        """Head, residuals and the objective n * (mse + ridge |c|^2); with slopes, also J'J, J'r."""
        theta = self.theta if theta is None else theta
        g = self.phases(theta, self.x, self.tau, slopes)
        g, dg = g if slopes else (g, None)
        W = self.waves(g)
        m, n = W.mean(0), len(W)
        Z, yc = W - m, self.y - self.y.mean()
        L = np.linalg.cholesky(Z.T @ Z + n * self.ridge * np.eye(Z.shape[1]))
        half = np.linalg.solve(L, Z.T @ yc)
        c = np.linalg.solve(L.T, half)
        r = yc - Z @ c
        if not slopes:
            self.c, self.c0 = c, self.y.mean() - m @ c
            return yc @ yc - half @ half, r
        a, e = np.split(c, 2)
        D = np.hstack([(a[k] * W[:, k + len(a)] - e[k] * W[:, k])[:, None] * dg[k] for k in range(len(a))])
        D -= D.mean(0)
        B = np.linalg.solve(L, Z.T @ D)
        return yc @ yc - half @ half, D.T @ D - B.T @ B, D.T @ r            # (I - H) D, H the ridge hat

    def clip(self, theta):
        theta = theta.reshape(-1, self.q).copy()
        theta[:, :-2] = np.clip(theta[:, :-2], 0, 2 * math.pi * len(self.y))
        theta[:, -2] = np.clip(theta[:, -2], math.log(0.1), math.log(10))
        theta[:, -1] = np.clip(theta[:, -1], math.log(1e-4), math.log(10))
        return theta

    def train(self, steps=40):
        damp = 1e-3
        for _ in range(steps):
            f, JJ, Jr = self.solve(self.theta, True)
            v = self.theta.ravel()
            small = np.tile(np.arange(self.q) < self.q - 2, len(self.theta)) & (v <= 0) & (Jr < 0)
            free = ~small & (np.diag(JJ) > 1e-14)                # weights held at zero stay there
            size = np.sqrt(np.diag(JJ)[free])
            JJ, Jr = JJ[np.ix_(free, free)] / np.outer(size, size), Jr[free] / size
            while damp < 1e8:
                step = np.zeros(len(v))
                step[free] = np.linalg.solve(JJ + damp * np.eye(len(Jr)), Jr) / size
                new = self.clip(v + step)
                better = self.solve(new)[0]
                if better < f:
                    break
                damp *= 4
            else:
                break
            self.theta, damp = new, max(damp / 5, 1e-9)
            if f - better < 1e-5 * f:
                break
        self.solve()

    def patterns(self, r):
        """Candidate units: cycles in time or in warped time, and patterns of the features."""
        F, span = (self.q - 3) // 2, 1 + SHIFT

        def peaks_of(tau):
            """Cycles over the sample at the five largest periodogram peaks."""
            z = on_grid(tau, r, 2 * len(r))
            n = len(z)
            p = np.abs(np.fft.rfft(z - z.mean())) ** 2
            k = np.arange(1, len(p))
            k = k[(p[k] > p[k - 1]) & (p[k] >= np.append(p[k[1:]], -np.inf))]
            return [j * (n - 1) / n for j in k[np.argsort(-p[k])[:5]]]

        def unit(cycles=0.0, d=1.0, **angle):
            w = np.zeros(self.q)
            w[self.q - 3] = 2 * math.pi * cycles * span
            for f, k in angle.items():                  # k > 0: the angle, k < 0: its mirror
                w[2 * int(f[1:]) + (k < 0)] = abs(k) * math.pi
            w[-2:] = math.log(d), math.log(SHIFT)
            return w
        peaks = [c for c in peaks_of(self.tau) if self.slow or c >= 2]
        for d in (0.5, 0.7, 1.4, 2.0):                      # g = 2 pi c T^d is c cycles in T^d
            first = (SHIFT / span) ** d
            warped = (((self.tau + SHIFT) / span) ** d - first) / (1 - first)
            yield from (unit(c / (1 - first) / span, d) for c in peaks_of(warped) if self.slow or c >= 2)
        yield from (unit(c) for c in peaks + ([0.25, 0.5, 0.75, 1.0, 1.5] if self.slow else []))
        for f in range(F):
            yield from (unit(**{f"f{f}": k}) for k in (0.5, 1, 1.5, 2, 3, 4, 6))
        have = [w[self.q - 3] / span / 2 / math.pi for w in self.theta if w[self.q - 3] > math.pi]
        for c, f, k in itertools.product(sorted(set(np.round(peaks + have, 2))), range(F), (1, -1, 2, -2)):
            yield unit(c, **{f"f{f}": k})
        for f, h in itertools.combinations(range(F), 2):
            yield from (unit(**{f"f{f}": a, f"f{h}": b}) for a, b in itertools.product((1, 2), (1, -1, 2, -2)))

    def grow(self):
        r = self.solve()[1]
        new = np.array(list(self.patterns(r)))
        if not len(new):
            return
        W, V = (self.waves(self.phases(th, self.x, self.tau)) for th in (self.theta, new))
        Q = np.linalg.qr(np.column_stack([np.ones(len(r)), W]))[0]
        size = np.linalg.norm(V, axis=0)
        V = V - Q @ (Q.T @ V)
        r = r - Q @ (Q.T @ r)
        K = len(new)
        U, s, _ = np.linalg.svd(V.T.reshape(2, K, -1).transpose(1, 2, 0), full_matrices=False)
        gain = np.sum(np.where(s > 1e-2 * size[:K, None], np.einsum("knj,n->kj", U, r), 0) ** 2, axis=1)
        self.theta = np.vstack([self.theta, new[int(np.argmax(gain))]])
        self.train()

    def predict(self, X):
        return self.mean + self.sd * (self.c0 + self.waves(self.phases(self.theta, *self.encode(X))) @ self.c)


def fit(X, y):
    n = len(y)
    h = max(1, round(0.1 * n))
    ends = [n - k * h for k in range(ORIGINS, 0, -1)]
    found = {slow: path(X, y, ends, h, slow) for slow in (True, False)}
    slow = min(found, key=lambda k: min(found[k]))
    net = Net(X, y, slow)
    for _ in range(int(np.argmin(found[slow]))):
        net.grow()
    return net, found[slow]


def path(X, y, ends, h, slow):
    """Mean validation MSE for 0, 1, 2, ... units."""
    nets = [Net(X[:e], y[:e], slow) for e in ends]
    mse = []
    while True:
        mse.append(float(np.mean([np.mean((m.predict(X[e:e + h]) - y[e:e + h]) ** 2) for m, e in zip(nets, ends)])))
        if len(mse) - 1 - int(np.argmin(mse)) >= PATIENCE or len(mse) > MOST:
            return mse
        for m in nets:
            m.grow()


def job(spec):
    case, o, r = spec                  # r: a restart with the penalty, or None
    X, y, h = data(case, o)
    n, a = (1000, 0) if case in NOISE or case in NEW else (len(y) - N.ORIGINS * h, o * h)
    tic = time.time()
    if r is not None:
        m = N.A.OneRestart(hidden=(16,), n_restarts=1, seed=r, optimizer="rprop", unit_penalty=1.0)
        m.fit(X[:n], y[:n], time=X.shape[1] - 1)
        e = (m.predict(X[n:]) - y[n:]) / np.std(y[:n])
        return {"case": case, "o": o, "r": r, "objective": m.diagnostics_["objective_standardised"], "holdout": float(np.sqrt(np.mean(e ** 2))),
                "units": int(m.report()["units_on"].sum()), "fit": float(np.sqrt(m.diagnostics_["mse"]) / np.std(y[:n]))}
    m, mse = fit(X[a:a + n], y[a:a + n])
    e = (m.predict(X[a + n:a + n + h]) - y[a + n:a + n + h]) / np.std(y[a:a + n])
    return {"case": case, "o": o, "r": None, "slow": m.slow, "holdout": float(np.sqrt(np.mean(e ** 2))), "units": len(m.theta), "mse": mse,
            "fit": float(np.sqrt(np.mean(((m.predict(X[a:a + n]) - y[a:a + n]) / np.std(y[a:a + n])) ** 2))),
            "seconds": time.time() - tic, "theta": m.theta.round(4).tolist()}


def all_jobs():
    return ([(c, o, None) for c in CASES for o in range(N.ORIGINS)] + [(c, o, None) for c in NOISE for o in range(40)]
            + [(c, o, r) for c in NEW for o in range(20) for r in [None, *range(10)]])


def run(workers):
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["o"], q["r"]) for q in res}
    with Pool(workers) as pool:
        for x in pool.imap_unordered(job, [j for j in all_jobs() if j not in done], chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary(skip_file):
    """skip_file: skip.json of the branch "skip", with the fits that have the penalty."""
    res = json.load(open(FILE))
    q = {(r["case"], r["o"]): r for r in res if r["r"] is None}
    old = {}
    for r in json.load(open(skip_file)) + [dict(r, arm="16") for r in res if r["r"] is not None]:
        k = r["case"], r["o"], r["arm"]
        if k not in old or r["objective"] < old[k]["objective"]:
            old[k] = r
    rel = {}
    print("| series | penalty, 16 units | grown | grown to penalty (worst origin) | units: penalty | grown | in-sample, grown to penalty | seconds |\n" + "|---" * 8 + "|")
    for c, O in [(c, range(N.ORIGINS)) for c in CASES] + [(c, range(10)) for c in NEW] + [(c, range(10, 20)) for c in NEW]:
        name = c + (" fresh" if O[0] else "")
        p = [old[c, o, "16"] for o in O]
        p = dict(zip(O, p))
        rel[name] = [q[c, o]["holdout"] / p[o]["holdout"] for o in O]
        print(f"| {name} | {N.gm([x['holdout'] for x in p.values()]):.3f} | {N.gm([q[c, o]['holdout'] for o in O]):.3f} | {N.gm(rel[name]):.3f} "
              f"({max(rel[name]):.2f}) | " + " ".join(str(x["units"]) for x in p.values()) + " | " + " ".join(str(q[c, o]["units"]) for o in O)
              + f" | {N.gm([q[c, o]['fit'] / p[o]['fit'] for o in O]):.3f} | {np.mean([q[c, o]['seconds'] for o in O]):.0f} |")
    for name, cases in (("eight", N.CASES), ("new", NEW), ("fresh", [c + " fresh" for c in NEW])):
        v = [N.gm(rel[c]) for c in cases]
        print(f"mean over the {name} series {N.gm(v):.3f}, worst {max(v):.3f}")
    for c in NOISE:
        u = [q[c, o]["units"] for o in range(40)]
        print(f"{c}: no unit in {u.count(0)}/40, mean units {np.mean(u):.1f}, holdout {np.mean([q[c, o]['holdout'] for o in range(40)]):.3f}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary(sys.argv[2])
