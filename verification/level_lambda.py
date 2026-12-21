# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Does the REML lambda of the Whittaker level of TwistTS (default smoother "theta") undersmooth
when the errors are positively autocorrelated (Opsomer, Wang & Yang 2001)? Simulated data only.

Design (fixed in advance): hourly, two years (n = 17532, t = 0 ... n - 1), cycles of 24, 168
and 8766 hours with 2, 1 and 3 harmonics of fixed amplitudes and phases (SEASON below); level
(i) constant 10, (ii) Gaussian random walk from 10 with step sd 0.05 (noise sd 1, so the
lambda of the local level model is 1 / 0.05^2 = 400); errors (a) white noise N(0, 1),
(b) AR(1) with phi = 0.9 and marginal variance 1 (innovation sd sqrt(1 - 0.81), stationary
start). 10 series per cell, seeds SeedSequence([MASTER, cell, rep]).
Fit: TwistTS(periods=(24, 168, 8766), harmonics=[2, 1, 3]), every other setting default
(seed 0). REML runs twice in a fit (on y, then on y less the network); both are recorded, the
second is level_["lambda"], the one the forecasts use. Bounds: twist.level.LAMBDA_BOUNDS.
edf: tr((I + lambda D'D)^-1) of the random-walk smoother at that lambda (no gaps, unit
weights), exact by the tridiagonal recursions; it does not count the fixed effects (the
harmonics and the drift) that REML and the level estimate beside it.

Usage:  nice -n 19 python verification/level_lambda.py run | summary      (run resumes)
"""
import json
import math
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import twist  # noqa: E402
import twist.ts as ts  # noqa: E402
from twist import TwistTS  # noqa: E402
from twist.level import LAMBDA_BOUNDS  # noqa: E402

FILE = os.path.join(HERE, "results", "level_lambda.json")
MD = os.path.join(HERE, "results", "level_lambda.md")
MASTER = 20261221
N, REPS, PHI, ETA_SD, LEVEL0 = 17532, 10, 0.9, 0.05, 10.0
PERIODS, HARMONICS = (24, 168, 8766), [2, 1, 3]
# (period, harmonic, amplitude, phase in radians): sum of a * sin(2 pi k t / m + phase)
SEASON = [(24, 1, 3.0, 0.3), (24, 2, 1.5, 1.1),
          (168, 1, 1.5, 0.7),
          (8766, 1, 4.0, 0.2), (8766, 2, 2.0, 1.4), (8766, 3, 1.0, 2.5)]
CELLS = [("constant", "white"), ("constant", "ar1"), ("walk", "white"), ("walk", "ar1")]
REF_LAMBDA = 1 / ETA_SD ** 2


def seasonal(t):
    return sum(a * np.sin(2 * math.pi * k * t / m + p) for m, k, a, p in SEASON)


def simulate(c, rep):
    """(t, y, true level, true seasonal part, seed entropy) of series rep of cell c."""
    level_kind, error_kind = CELLS[c]
    entropy = [MASTER, c, rep]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    t = np.arange(N, dtype=float)
    level = (np.full(N, LEVEL0) if level_kind == "constant"
             else LEVEL0 + np.cumsum(np.r_[0.0, rng.normal(0, ETA_SD, N - 1)]))
    if error_kind == "white":
        e = rng.normal(0, 1, N)
    else:
        u = rng.normal(0, math.sqrt(1 - PHI ** 2), N)
        e = np.empty(N)
        e[0] = rng.normal(0, 1)
        for i in range(1, N):
            e[i] = PHI * e[i - 1] + u[i]
    s = seasonal(t)
    return t, level + s + e, level, s, entropy


def edf(lam, n=N):
    """tr((I + lam D'D)^-1), D the first differences: diagonal of the inverse of a tridiagonal
    matrix from its forward and backward pivots."""
    a = 1 + lam * (np.r_[0.0, np.ones(n - 1)] + np.r_[np.ones(n - 1), 0.0])
    f, b = np.empty(n), np.empty(n)
    f[0], b[-1] = a[0], a[-1]
    for i in range(1, n):
        f[i] = a[i] - lam ** 2 / f[i - 1]
    for i in range(n - 2, -1, -1):
        b[i] = a[i] - lam ** 2 / b[i + 1]
    return float(np.sum(1 / (f + b - a)))


def at_bound(lam):
    return next((name for name, v in zip(("lower", "upper"), LAMBDA_BOUNDS)
                 if abs(math.log(lam) - math.log(v)) < 1e-3), None)


def fit_one(c, rep):
    t, y, level, s, entropy = simulate(c, rep)
    calls, original = [], ts.fit_level

    def logged(*a, **k):
        out = original(*a, **k)
        calls.append(out[2]["lambda"])
        return out
    ts.fit_level = logged
    try:
        start = time.perf_counter()
        m = TwistTS(periods=PERIODS, harmonics=HARMONICS).fit(t, y)
        seconds = time.perf_counter() - start
    finally:
        ts.fit_level = original
    lam = m.level_["lambda"]
    assert lam == calls[-1]
    fitted_level = np.interp(t, m.level_["t"], m.level_["values"])
    fitted_season = m.predict(t) - fitted_level
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
    return {"cell": c, "level": CELLS[c][0], "errors": CELLS[c][1], "rep": rep, "seed": entropy,
            "lambda": lam, "lambda_calls": calls, "bound": at_bound(lam), "edf": edf(lam),
            "rmse_level": rmse(fitted_level, level), "rmse_season": rmse(fitted_season, s),
            "rmse_signal": rmse(fitted_level + fitted_season, level + s),
            "season_offset": float(np.mean(fitted_season - s)), "seconds": seconds}


def run():
    done = json.load(open(FILE)) if os.path.exists(FILE) else []
    have = {(r["cell"], r["rep"]) for r in done}
    for c in range(len(CELLS)):
        for rep in range(REPS):
            if (c, rep) in have:
                continue
            done.append(fit_one(c, rep))
            r = done[-1]
            print(c, rep, f"lambda={r['lambda']:.3g} rmse_level={r['rmse_level']:.3f} "
                  f"{r['seconds']:.0f}s", flush=True)
            json.dump(done, open(FILE, "w"), indent=1)


def summary():
    rows = json.load(open(FILE))
    g = lambda v: f"{v:.3g}"  # noqa: E731
    lines = ["# REML lambda of the theta level under autocorrelated errors (simulated)", "",
             f"twist {twist.__version__}, `verification/level_lambda.py` (design in its docstring). "
             f"n = {N} hourly, periods {PERIODS}, harmonics {HARMONICS}, noise marginal sd 1, "
             f"random-walk step sd {ETA_SD}, AR(1) phi = {PHI}. Seeds SeedSequence([{MASTER}, cell, rep]). "
             f"Lambda bounds {LAMBDA_BOUNDS}; reference lambda of the walk cells "
             f"sigma_eps^2 / sigma_eta^2 = {REF_LAMBDA:g} (marginal variance of the errors; "
             "for AR(1) errors the local level model is misspecified and this is only a reference). "
             "Lambda: the final REML (second pass, used for forecasts); the first pass (on y) in "
             "the JSON. edf: of the random-walk smoother alone at that lambda (n = 1 is flat, n is "
             "interpolation). RMSE of the fitted level and seasonal part (network) against the "
             "true ones; offset: mean of fitted minus true seasonal part (a constant the two parts "
             "can trade). Median [min, max] over 10 series.", "",
             "| level | errors | lambda | first-pass lambda | bound hits | edf | RMSE level | "
             "RMSE seasonal | offset | RMSE level+seasonal | ref lambda | fit s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, (lk, ek) in enumerate(CELLS):
        r = [x for x in rows if x["cell"] == c]
        if not r:
            continue

        def mr(key, f=g):
            v = np.array([x[key] if not callable(key) else key(x) for x in r], dtype=float)
            return f"{f(np.median(v))} [{f(v.min())}, {f(v.max())}]"
        hits = sum(x["bound"] is not None for x in r)
        kinds = ",".join(sorted({x["bound"] for x in r if x["bound"]}))
        lines.append(f"| {lk} | {ek} | {mr('lambda')} | {mr(lambda x: x['lambda_calls'][0])} | "
                     f"{hits}/{len(r)}{' (' + kinds + ')' if kinds else ''} | {mr('edf')} | "
                     f"{mr('rmse_level')} | {mr('rmse_season')} | {mr('season_offset')} | "
                     f"{mr('rmse_signal')} | {g(REF_LAMBDA) if lk == 'walk' else '-'} | "
                     f"{mr('seconds', lambda v: f'{v:.0f}')} |")
    open(MD, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
