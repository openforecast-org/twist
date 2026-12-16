# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""How should SeasonalTwist take out a changing level with lowess?
  none     no level
  simple   lowess of y with the trend window of R's stl(s.window="periodic"), 1.5 periods of the
           longest cycle, then one fit to the rest
  again    as simple, then lowess once more, of y less the cycles, and the head solved again
           (no training)
  joint    the level from one regression on the unwarped sines and cosines of the model, less
           their lowess (as y); then one fit
  diff     level="diff", added in 0.12.0: the changes of y fitted by the changes of the network
  two fits version 0.10.0: lowess with 1.75 periods, fit, lowess, fit again
Series: "walk" and "drift" (see level.py, without the feature), "stable" (the same, constant
level), 10 draws each of 1000 hours, 100 ahead; Taylor's demand, five origins, a week ahead.
Periods 24 and 168 (Taylor 48 and 336).
The package now does "again"; "two fits" is reproduced by version 0.10.0 only.

Usage:  nice -n 19 python verification/seasonal_level.py run WORKERS | summary
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import network_size as N  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from greybox import lowess  # noqa: E402

from twist import SeasonalTwist  # noqa: E402

FILE = os.path.join(HERE, "results", "seasonal_level.json")
ARMS = ["none", "simple", "again", "joint", "two fits", "diff"]
CASES = {"walk": 10, "drift": 10, "stable": 10, "taylor": 5}


def data(case, o):
    if case == "taylor":
        X, y, h = N.data("time-y")
        n, a = len(y) - 5 * h, o * h
        return y[a:a + n], y[a + n:a + n + h], (48, 336)
    rng = np.random.default_rng([o, len(case)])
    t = np.arange(1100.0)
    w = np.cumsum(rng.normal(size=1500))
    level = {"walk": 0.2 * w[:1100], "stable": 0 * t, "drift": np.convolve(w, np.ones(401) / 401, "valid")}[case]
    if case == "drift":
        level = 2 * level / level.std()
    y = level + np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168 + o) + 0.5 * rng.normal(size=1100)
    return y[:1000], y[1000:], (24, 168)


def smooth(y, m):
    """lowess with the trend window of stl: the next odd number from 1.5 m."""
    q = int(np.ceil(1.5 * m))
    return lowess(np.arange(float(len(y))), y, f=min(1.0, (q + 1 - q % 2 + 0.5) / len(y)), iter=0, delta=0.02 * m)["y"]


def job(spec):
    torch.set_num_threads(1)
    case, o, arm = spec
    y, yh, periods = data(case, o)
    n, m = len(y), max(periods)
    t, th = np.arange(float(n)), np.arange(float(n), n + len(yh))
    H = 3
    kw = dict(periods=periods, harmonics=H, n_restarts=10)
    tic = time.time()
    if arm in ("none", "two fits", "diff"):
        f = SeasonalTwist(level={"two fits": "lowess", "diff": "diff", "none": None}[arm], **kw).fit(t, y).predict(th)
    else:
        level = smooth(y, m)
        if arm == "joint":
            Z = np.column_stack([g(2 * np.pi * k * t / p) for p in periods for k in range(1, H + 1) for g in (np.sin, np.cos)])
            rest = np.column_stack([z - smooth(z, m) for z in Z.T])
            level = smooth(y - Z @ np.linalg.lstsq(rest, y - level, rcond=None)[0], m)
        net = SeasonalTwist(level=None, **kw).fit(t, y - level)
        if arm == "again":
            level = smooth(y - net.predict(t), m)
            net.refit_head(t, y - level)
        f = level[-1] + net.predict(th)
    e = (f - yh) / np.std(y)
    return {"case": case, "o": o, "arm": arm, "holdout": float(np.sqrt(np.mean(e ** 2))), "bias": float(e.mean()),
            "first_day": float(np.sqrt(np.mean(e[:periods[0]] ** 2))), "seconds": time.time() - tic}


def all_jobs():
    return [(c, o, a) for c, k in CASES.items() for o in range(k) for a in ARMS]


def run(workers):
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(r["case"], r["o"], r["arm"]) for r in res}
    with Pool(workers) as pool:
        res += pool.imap_unordered(job, [j for j in all_jobs() if j not in done], chunksize=1)
    json.dump(res, open(FILE, "w"))


def summary():
    q = {(r["case"], r["o"], r["arm"]): r for r in json.load(open(FILE))}
    for f in ("holdout", "first_day", "seconds"):
        print(f"\n{f}, geometric mean (better than simple in)\n| series | " + " | ".join(ARMS) + " |\n" + "|---" * (1 + len(ARMS)) + "|")
        for c, k in CASES.items():
            print(f"| {c} | " + " | ".join(f"{N.gm([q[c, o, a][f] for o in range(k)]):.3f} "
                  f"({sum(q[c, o, a][f] < q[c, o, 'simple'][f] for o in range(k))}/{k})" for a in ARMS) + " |")
        print("| mean of the series | " + " | ".join(f"{N.gm([N.gm([q[c, o, a][f] for o in range(k)]) for c, k in CASES.items()]):.3f}" for a in ARMS) + " |")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
