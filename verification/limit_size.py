# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""How often does the search of harmonics.py add a term that is not there?

The true structure (one harmonic per clock, or with a warped day) is given and its warps are
trained from the true values; then the search tries to add one term. Any term added is false.
"gain" is the share of the MSE it removes, after the warps are trained again. Two limits for it:
  fisher      2 log(n / 0.1) / n: the 5% critical value (for large n) of Fisher's test of the
              largest of n / 2 periodogram ordinates of white noise
  candidates  2 log(M / 0.05) / n: the same for the M candidates that the search looks at
1000 series each. With the true level known ("no level") or taken out by lowess. "power": the
share of series in which a third daily harmonic with amplitude `a` (noise sd 1) is added.
Fixed in advance: a limit is confirmed if it adds a false term in at most 5% of the series with
white noise at every n (up to simulation error: 6.4%), with and without lowess.

Usage:  nice -n 19 python verification/limit_size.py run WORKERS | summary
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harmonics as H  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

FILE = os.path.join(HERE, "results", "limit_size.json")
REPS = 1000
# name: n, daily d, AR coefficient, lowess, amplitude of a third daily harmonic
BASE = {f"n={n}, {'lowess' if lo else 'no level'}": (n, 1.0, 0.0, lo, 0.0) for n in (504, 1000, 3000) for lo in (False, True)}
BASE.update({"n=1000, d=1.8": (1000, 1.8, 0.0, False, 0.0), "n=1000, d=1.8, lowess": (1000, 1.8, 0.0, True, 0.0)})
AR = {f"n={n}, AR {p}, lowess": (n, 1.0, p, True, 0.0) for p in (0.3, 0.5, 0.8) for n in (1000, 3000)}
POWER = {f"n=1000, a={a}": (1000, 1.0, 0.0, True, a) for a in (0.1, 0.15, 0.2, 0.25, 0.3)}
CASES = {**BASE, **AR, **POWER}


class Known(H.Search):
    def __init__(self, t, y, periods, d, lowess):
        if lowess:
            super().__init__(t, y, periods, start=self.start(d))
        else:
            self.t, self.y, self.rest, self.periods = t, y, y, list(map(float, periods))
            self.terms = [{0: 1}, {1: 1}]
            self.fit(self.start(d))

    @staticmethod
    def start(d):
        return {"warp": "power", "m": np.array([24.0, 168.0]), "t0": np.array([5.0, 30.0]), "d": np.array([d, 1.0]),
                "N": np.eye(2, dtype=int), "c0": 0.0, "a": np.zeros(2), "e": np.zeros(2)}


def job(spec):
    torch.set_num_threads(1)
    name, r = spec
    n, d, phi, lowess, a = CASES[name]
    rng = np.random.default_rng([r, *map(ord, name), 77])
    t = np.arange(float(n))
    day = 2 * np.pi * (((t + 5) % 24) / 24) ** d
    e = rng.normal(size=n)
    for i in range(1, n):
        e[i] = phi * e[i - 1] + math.sqrt(1 - phi ** 2) * e[i]
    y = 2 * np.sin(day) + np.sin(2 * np.pi * (t + 30) / 168) + a * np.sin(3 * day + 1) + e
    s = Known(t, y, (24, 168), d, lowess)
    mse, M = s.mse, len(list(s.candidates()))
    s.grow()
    return {"case": name, "r": r, "n": n, "M": M, "gain": 1 - s.mse / mse, "gain_fixed": s.gain / (mse * n),
            "added": sorted(s.terms[-1].items())}


def run(workers):
    with Pool(workers) as pool:
        json.dump(list(pool.imap_unordered(job, [(c, r) for c in CASES for r in range(REPS)], chunksize=20)), open(FILE, "w"))


def summary():
    R = json.load(open(FILE))
    print("| case | candidates | false terms, fisher | candidates | at fixed warps: fisher | candidates | 95% point of n gain / 2 |\n" + "|---" * 7 + "|")
    for c, (n, *_, a) in CASES.items():
        q = [r for r in R if r["case"] == c]
        g, f = (np.array([r[k] for r in q]) for k in ("gain", "gain_fixed"))
        M = q[0]["M"]
        lim = {"fisher": 2 * math.log(n / 0.1) / n, "candidates": 2 * math.log(M / 0.05) / n}
        right = np.array([a == 0 or r["added"] == [[0, 3]] for r in q])
        print(f"| {c} | {M} | " + " | ".join(f"{np.mean((v > lim[k]) & right):.1%}" for v in (g, f) for k in lim)
              + f" | {np.quantile(g, 0.95) * n / 2:.2f} |")
    print("n gain / 2 at the limits: fisher log(n / 0.1), candidates log(M / 0.05)")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
