# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Validation of init="auto" in Twist with features and a regular time index: the periodogram
start (the new default) against init="spread" (the former one), with the same seeds.

Simulated (the last tenth held out; x is the one feature):
  year     8760 hours, daily sine + 0.5 x + noise, x an AR(1) unrelated to the time of day;
  warped   90 days hourly, daily sin(2 pi u^1.8) + 0.5 cos(4 pi u^1.8) + 0.5 x + noise;
  xdaily   90 days hourly, as year, but x itself has a daily cycle (half its variance);
  slow     300 points, sin(2 pi 3 tau^1.5) + 0.5 x + noise: 3 bending cycles;
  trend    300 points, 2 tau + 0.5 x + noise: no cycle at all;
  gen2     the noise-free 4-2 network of self_recovery.py (a feature and time), no holdout.
Networks (16, 8), the default, except gen2 (4, 2).
Taylor's half-hourly demand (3696 points, 336 held out), on levels and first differences,
networks (16, 8) and (50,) (about the 49 terms of the matched cut-off K = 7):
  lag      feature: the (differenced) demand one week earlier (so 336 fewer points);
  calendar features: position in the day and position in the week;
  time     time alone, where both versions use the periodogram start (for reference).
Restart r is a separate job: seed r, start r.

Usage:  python verification/auto_start.py run | summary
"""
import json
import math
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (os.path.join(HERE, "..", "experiments", "taylor"), HERE, os.path.join(HERE, "..")):
    sys.path.insert(0, d)
from twist import Twist  # noqa: E402
import self_recovery  # noqa: E402

FILE = os.path.join(HERE, "results", "auto_start.json")
SIM = ["year", "warped", "xdaily", "slow", "trend", "gen2"]
SD = {"year": 0.3, "warped": 0.3, "xdaily": 0.3, "slow": 0.1, "trend": 0.1}
TAYLOR = [(d, g, h) for d in ("lag", "calendar") for g in ("y", "dy") for h in ((16, 8), (50,))]
ARMS, R_SIM, R_TAYLOR = ["spread", "auto"], 20, 10


class OneRestart(Twist):
    """Restart `seed` of a fit with seed 0, on its own."""
    def _build(self, rng, prep, restart=0):
        return super()._build(rng, prep, restart=self.seed)


def ar1(rng, n, phi=0.9):
    x, e = np.zeros(n), rng.normal(size=n) * math.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def simulate(name):
    """X (feature, time), y, number of training rows."""
    if name == "gen2":
        params, X, cols, hidden = self_recovery.general_truth(name)
        y = Twist(hidden=hidden, sharing=None).set_params(params, **cols).predict(X)
        return X, y, len(y)
    rng = np.random.default_rng(77)
    n = {"year": 8760, "warped": 2160, "xdaily": 2160, "slow": 300, "trend": 300}[name]
    N = n + n // 10
    t, x, u = np.arange(float(N)), ar1(rng, N), (np.arange(N) % 24) / 24
    if name == "xdaily":
        x = (x + math.sqrt(2) * np.sin(2 * np.pi * t / 24 + 2)) / math.sqrt(2)
    s = {"year": np.sin(2 * np.pi * t / 24 + 0.7), "xdaily": np.sin(2 * np.pi * t / 24 + 0.7),
         "warped": np.sin(2 * np.pi * u ** 1.8) + 0.5 * np.cos(4 * np.pi * u ** 1.8),
         "slow": np.sin(2 * np.pi * 3 * (t / n) ** 1.5), "trend": 2 * t / n}[name]
    return np.column_stack([x, t]), s + 0.5 * x + SD[name] * rng.normal(size=N), n


def job(spec):
    torch.set_num_threads(1)
    case, arm, r = spec
    tic = time.time()
    if case in SIM:
        X, y, n = simulate(case)
        m = OneRestart(hidden=(4, 2) if case == "gen2" else (16, 8), n_restarts=1, seed=r, init=arm)
        m.fit(X[:n], y[:n], time=1)
        hold = float(np.mean((y[n:] - m.predict(X[n:])) ** 2)) if n < len(y) else None
        return {"case": case, "arm": arm, "r": r, "mse": float(m.diagnostics_["mse"]), "holdout": hold,
                "init": m.init_used_, "seconds": time.time() - tic}
    import run_taylor as T
    design, target, hidden = case
    x, xx = T.load()
    series = x if target == "y" else np.diff(x, prepend=np.nan)      # by time 0..n-1
    info = {}

    def inputs(t):
        if design == "time":
            return t[:, None]
        if design == "calendar":
            return np.column_stack([t % T.DAY, t % T.WEEK, t])
        return np.column_stack([series[(t - T.WEEK).astype(int)], t])

    def fit(t, y, tn):
        keep = t > T.WEEK if design == "lag" else np.ones(len(t), bool)
        X = inputs(t[keep])
        m = OneRestart(hidden=tuple(hidden), n_restarts=1, seed=r, init=arm).fit(X, y[keep], time=X.shape[1] - 1)
        info.update(mse=float(m.diagnostics_["mse"]), init=m.init_used_)
        return np.full(len(t), np.nan), m.predict(inputs(tn))
    _, fc = T.forecast_on(target, fit, x)
    return {"case": list(case), "arm": arm, "r": r, "holdout": float(T.rmse(fc, xx)),
            "seconds": time.time() - tic, **info}


def run():
    jobs = [(c, a, r) for c in SIM for a in ARMS for r in range(R_SIM)]
    jobs += [(c, a, r) for c in TAYLOR for a in ARMS for r in range(R_TAYLOR)]
    jobs += [(("time", g, h), "auto", r) for g in ("y", "dy") for h in ((16, 8), (50,)) for r in range(R_TAYLOR)]
    res = []
    with Pool(28) as pool:
        for x in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(x)
            json.dump(res, open(FILE, "w"), indent=1)


def summary():
    res = json.load(open(FILE))
    print("Simulated. Fits = restarts with MSE below 1.15 x noise variance (gen2: below 1e-4 var y)")
    print("| case | start | restarts that fit | best MSE / noise | its holdout MSE / noise | median MSE / noise |")
    print("|---|---|---|---|---|---|")
    for c in SIM:
        noise = SD[c] ** 2 if c in SD else float(np.var(simulate(c)[1]))
        bar = 1.15 if c in SD else 1e-4
        for a in ARMS:
            x = [q for q in res if q["case"] == c and q["arm"] == a]
            if x:
                b = min(x, key=lambda q: q["mse"])
                h = "" if b["holdout"] is None else f"{b['holdout'] / noise:.3g}"
                print(f"| {c} | {a} | {sum(q['mse'] < bar * noise for q in x)}/{len(x)} | {b['mse'] / noise:.4g} | "
                      f"{h} | {np.median([q['mse'] for q in x]) / noise:.4g} |")
    print("\nTaylor. Holdout RMSE in MW; the best restart is the one with the lowest training MSE")
    print("| inputs | target | network | start | in-sample RMSE, best | holdout RMSE of best | holdout RMSE over restarts: median (range) |")
    print("|---|---|---|---|---|---|---|")
    keys = [k for k in TAYLOR] + [("time", g, h) for g in ("y", "dy") for h in ((16, 8), (50,))]
    for c in keys:
        for a in ARMS:
            x = [q for q in res if q["case"] == [c[0], c[1], list(c[2])] and q["arm"] == a]
            if x:
                b, h = min(x, key=lambda q: q["mse"]), [q["holdout"] for q in x]
                print(f"| {c[0]} | {c[1]} | {c[2]} | {a} | {math.sqrt(b['mse']):.0f} | {b['holdout']:.0f} | "
                      f"{np.median(h):.0f} ({min(h):.0f} to {max(h):.0f}) |")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else summary()
