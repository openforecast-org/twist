# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Does a level (level="lowess", "supsmu" or "diff") help Twist to forecast non-stationary
series, and how wide should the window of lowess be: 1 or 1.75 cycles of the longest period?

Network: one layer of 16 units, Rprop, unit_penalty=1, 3 restarts. Series: "walk" (a random
walk level) and "drift" (a smooth, slowly changing level), each with a daily and a weekly cycle,
a feature and noise, 1000 hours and a new draw for each origin; "trend", "five", "xdaily" (whose
level does not change), and Taylor's demand on time alone and on calendar features, from
network_size.py. Five origins. "known": the span from the true longest period instead of the
one found in the data.
Fixed in advance: the default of `level` stays None whatever the results; of the two widths for
lowess, the one with the lower holdout RMSE (geometric mean over series and origins) is used.
After the first run, cycles shorter than 3.5 observations were ruled out (two windows of "trend"
had got one of 2, and a level that copied the data), and "trend" was run again.

Usage:  nice -n 19 python verification/level.py run WORKERS | summary      (run resumes)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import network_size as N  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from twist import Twist  # noqa: E402
from twist.level import longest_cycle  # noqa: E402

FILE = os.path.join(HERE, "results", "level.json")
CASES = ["walk", "drift", "trend", "five", "xdaily", "time-y", "calendar-y"]
PERIOD = {"walk": 168, "drift": 168, "five": 168}
ARMS = {"none": (None, 0), "lowess 1": ("lowess", 1), "lowess 1.75": ("lowess", 1.75),
        "supsmu 1": ("supsmu", 1), "diff": ("diff", 0)}
OLD = ["diff 0.10"]       # version 0.10: the changes of y fitted by the network, not by its changes
KNOWN = {f"{a} known": ARMS[a] for a in ("lowess 1.75", "supsmu 1")}


def data(case, o):
    """Training and holdout X and y of origin o."""
    if case in ("walk", "drift"):
        rng = np.random.default_rng([o, case == "walk"])
        n, N_ = 1000, 1100
        t, x = np.arange(float(N_)), N.A.ar1(rng, N_)
        if case == "walk":
            level = np.cumsum(0.2 * rng.normal(size=N_))
        else:
            w = np.cumsum(rng.normal(size=N_ + 400))
            level = np.convolve(w, np.ones(401) / 401, "valid")
            level = 2 * level / level.std()
        y = level + np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168 + o) + 0.5 * x
        X, y, a, h = np.column_stack([x, t]), y + 0.5 * rng.normal(size=N_), 0, 100
    else:
        X, y, h = N.data(case)
        n, a = len(y) - N.ORIGINS * h, o * h
    return X[a:a + n], y[a:a + n], X[a + n:a + n + h], y[a + n:a + n + h]


def job(spec):
    torch.set_num_threads(1)
    case, o, arm = spec
    X, y, Xh, yh = data(case, o)
    level, width = {**ARMS, **KNOWN}[arm]
    cycle = PERIOD[case] if "known" in arm else longest_cycle(X[:, -1], y)
    m = Twist(hidden=(16,), n_restarts=3, optimizer="rprop", unit_penalty=1.0, level=level,
              span=width * cycle if width and cycle else None).fit(X, y, time=X.shape[1] - 1)
    e = (m.predict(Xh) - yh) / np.std(y)
    return {"case": case, "o": o, "arm": arm, "cycle": cycle, "holdout": float(np.sqrt(np.mean(e ** 2))),
            "first_quarter": float(np.sqrt(np.mean(e[:len(e) // 4] ** 2))),
            "fit": float(np.sqrt(m.diagnostics_["mse"]) / np.std(y)), "units": int(m.report()["units_on"].sum())}


def all_jobs():
    return [(c, o, a) for c in CASES for o in range(N.ORIGINS)
            for a in list(ARMS) + (list(KNOWN) if c in PERIOD else [])]


def run(workers):
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["o"], q["arm"]) for q in res}
    with Pool(workers) as pool:
        for x in pool.imap_unordered(job, [j for j in all_jobs() if j not in done], chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary():
    q = {(r["case"], r["o"], r["arm"]): r for r in json.load(open(FILE))}
    origins = range(N.ORIGINS)
    arms = list(ARMS) + OLD + list(KNOWN)
    for f in ("holdout", "first_quarter"):
        print(f"\n{f}: RMSE in sds of y, geometric mean over the origins (worst origin)")
        print("| series | cycle found | " + " | ".join(arms) + " |\n" + "|---" * (2 + len(arms)) + "|")
        for c in CASES:
            found = [q[c, o, "none"]["cycle"] for o in origins]
            row = []
            for a in arms:
                v = [q[c, o, a][f] for o in origins if (c, o, a) in q]
                row.append(f"{N.gm(v):.3f} ({max(v):.2f})" if v else "")
            print(f"| {c} | {' '.join('-' if x is None else f'{x:.0f}' for x in found)} | " + " | ".join(row) + " |")
        for a in list(ARMS) + OLD:
            print(f"  {a}: geometric mean {N.gm([q[c, o, a][f] for c in CASES for o in origins]):.3f}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
