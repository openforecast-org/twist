# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Checks of faults in Twist that every restart shares, and of the ridge on the head.

gaps    the series warped and xdaily of auto_start.py with one row missing, 20% of the rows
        missing, or a clock change (an hour twice, later one missing); "spread" is what 0.6.0
        fell back to, "auto" the start computed on a grid that tolerates gaps.
layers  Taylor's demand on time alone, networks (16, 8) and (32, 16): "all" phases start at a
        periodogram frequency of their own, or "half" of them (as next to features). The
        0.6.0 start, with the frequencies mixed, is in auto_start.json for (16, 8).
ridge   1e-6 (the default in 0.6.0), 1e-5, 1e-4, 1e-3. Rule fixed in advance: the largest ridge whose
        median in-sample RMSE is at most 2% above that of 1e-6 in every case. Also the
        holdout RMSE of the mean and of the median of the ten forecasts.
Ten restarts each, as separate jobs (seed r, start r). RMSE in units of the series' sd;
Taylor in differences is scored on the differences.

Usage:  python verification/design_checks.py run | summary
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import auto_start as A  # noqa: E402

FILE = os.path.join(HERE, "results", "design_checks.json")
R = 10
RIDGES = [1e-6, 1e-5, 1e-4, 1e-3]
RIDGE_CASES = [("warped", (16, 8)), ("xdaily", (16, 8)), ("slow", (16, 8)), ("trend", (16, 8)),
               ("lag-dy", (16, 8)), ("time-y", (16, 8)), ("time-y", (50,))]


class Half(A.OneRestart):
    def _n_time_units(self, n_feat):
        return min(self.hidden) // 2


def data(case):
    """X (time last), y, number of training rows."""
    if case in A.SIM:
        return A.simulate(case)
    import run_taylor as T
    design, target = case.split("-")
    z = np.concatenate(T.load())
    if target == "dy":
        z = np.diff(z, prepend=np.nan)
    t = np.arange(float(len(z)))
    first = int(target == "dy") + (T.WEEK if design == "lag" else 0)
    X = t[:, None] if design == "time" else np.column_stack([np.roll(z, T.WEEK), t])
    return X[first:], z[first:], len(z) - first - T.H


def job(spec):
    torch.set_num_threads(1)
    part, case, hidden, arm, r = spec
    gap = case.split("/")[1] if "/" in case else None
    X, y, n = data(case.split("/")[0])
    Xf, yf = X[:n].copy(), y[:n]
    if gap == "one":
        Xf, yf = np.delete(Xf, n // 2, 0), np.delete(yf, n // 2)
    elif gap == "20%":
        keep = np.sort(np.random.default_rng(5).permutation(n)[:int(0.8 * n)])
        Xf, yf = Xf[keep], yf[keep]
    elif gap == "clock":
        Xf[n // 4:3 * n // 4, -1] -= 1
    cls = Half if arm == "half" else A.OneRestart
    m = cls(hidden=tuple(hidden), n_restarts=1, seed=r, init="spread" if arm == "spread" else "auto",
            ridge=arm if part == "ridge" else 1e-6).fit(Xf, yf, time=X.shape[1] - 1)
    p, sd = m.get_params(), float(np.std(y[:n]))
    fc = m.predict(X[n:])
    return {"part": part, "case": case, "hidden": list(hidden), "arm": arm, "r": r, "init": m.init_used_,
            "fit": float(np.sqrt(m.diagnostics_["mse"]) / sd), "holdout": float(np.sqrt(np.mean((fc - y[n:]) ** 2)) / sd),
            "amplitude": float(np.sum(np.hypot(p["a"], p["e"])) / sd), "forecast": ((fc - y[n:]) / sd).tolist()}


def run():
    jobs = [("layers", f"time-{g}", h, a, r) for h in ((32, 16), (16, 8)) for g in ("y", "dy")
            for a in ("half", "all") for r in range(R)]
    jobs += [("ridge", c, h, g, r) for c, h in RIDGE_CASES for g in RIDGES for r in range(R)]
    jobs += [("gaps", f"{c}/{g}", (16, 8), a, r) for c in ("warped", "xdaily") for g in ("one", "20%", "clock")
             for a in ("spread", "auto") for r in range(R)]
    res = []
    with Pool(28) as pool:
        for x in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(x)
            if len(res) % 10 == 0 or len(res) == len(jobs):
                json.dump(res, open(FILE, "w"))


def summary():
    res = json.load(open(FILE))
    print("| part | case | network | arm | in-sample RMSE: median (best) | holdout RMSE: median, worst | "
          "mean forecast | median forecast | sum of amplitudes: median, largest |")
    print("|---|---|---|---|---|---|---|---|---|")
    keys = []
    for x in sorted(res, key=lambda x: (x["part"], x["case"], x["hidden"], str(x["arm"]))):
        k = (x["part"], x["case"], x["hidden"], x["arm"])
        if k not in keys:
            keys.append(k)
    fits = {}
    for k in keys:
        x = [q for q in res if (q["part"], q["case"], q["hidden"], q["arm"]) == k]
        g = lambda f: np.array([q[f] for q in x])  # noqa: E731
        E, rms = g("forecast"), lambda e: np.sqrt(np.mean(e ** 2))  # noqa: E731
        if k[0] == "ridge":
            fits.setdefault((k[1], str(k[2])), {})[k[3]] = np.median(g("fit"))
        print(f"| {k[0]} | {k[1]} | {tuple(k[2])} | {k[3]} | {np.median(g('fit')):.3f} ({g('fit').min():.3f}) | "
              f"{np.median(g('holdout')):.3f}, {g('holdout').max():.3g} | {rms(E.mean(0)):.3f} | "
              f"{rms(np.median(E, 0)):.3f} | {np.median(g('amplitude')):.3g}, {g('amplitude').max():.3g} |")
    print("\nRidge: median in-sample RMSE relative to ridge 1e-6")
    for c, f in fits.items():
        print(" ", *c, {r: round(v / f[1e-6], 3) for r, v in f.items()})


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else summary()
