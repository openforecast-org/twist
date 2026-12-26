# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Rprop instead of Adam, where Adam is the default: Twist with given widths and TwistTS with
given harmonics. Defaults otherwise.

  Twist     hidden=(16, 8), 10 restarts, on the 15 data sets and ten splits of cross_section.py;
            Adam's results are those in results/cross_section.json (fits with features only are the
            same in this version).
  TwistTS   3 and 6 harmonics per clock, 10 restarts, on the series and origins of harmonics.py
            (simulated: 8 kinds x 10 draws; Taylor's demand: 5 origins), both optimisers run here.

Fixed in advance: decide by the geometric mean ratio of holdout RMSEs (Rprop / Adam) over the data
sets (Twist) or kinds of series (TwistTS), with its 95% interval, and look at the worst cases.

Usage:  nice -n 19 python verification/rprop.py run WORKERS | summary      (run resumes)
"""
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
import torch  # noqa: E402

import cross_section as CS  # noqa: E402
import harmonics as H  # noqa: E402
from twist import Twist, TwistTS  # noqa: E402

FILE = os.path.join(HERE, "results", "rprop.json")


def job(spec):
    torch.set_num_threads(1)
    kind, case, s, arm, opt = spec
    tic = time.time()
    if kind == "cs":
        X, y = CS.data(case)
        order = np.random.default_rng([s, 7]).permutation(len(y))
        a, h = np.split(order, [int(0.8 * len(y))])
        m = Twist(hidden=(16, 8), n_restarts=10, optimizer=opt).fit(X[a], y[a])
        e = (m.predict(X[h]) - y[h]) / np.std(y[a])
    else:
        y, yh, periods = H.data(case, s)
        t = np.arange(float(len(y)))
        m = TwistTS(periods=periods, warp="power", harmonics=[[k for k in range(1, int(arm) + 1) if 2 * k <= p] for p in periods],
                    n_restarts=10, optimizer=opt).fit(t, y)
        e = (m.predict(np.arange(len(y), len(y) + len(yh))) - yh) / np.std(y)
    return {"kind": kind, "case": case, "s": s, "arm": arm, "opt": opt, "holdout": float(np.sqrt(np.mean(e ** 2))),
            "mse": m.diagnostics_["mse"], "seconds": time.time() - tic}


def jobs():
    out = [("cs", c, s, "16-8", "rprop") for c in CS.REAL + CS.SIMULATED for s in range(10)]
    return out + [("ts", c, s, a, o) for c, k in H.CASES.items() for s in range(k) for a in ("3", "6") for o in ("adam", "rprop")]


def run(workers):
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {tuple(r[k] for k in ("kind", "case", "s", "arm", "opt")) for r in res}
    with Pool(workers) as pool:
        for x in pool.imap_unordered(job, [j for j in jobs() if j not in done], chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary():
    from scipy.stats import t as student
    q = {tuple(r[k] for k in ("kind", "case", "s", "arm", "opt")): r for r in json.load(open(FILE))}
    for r in json.load(open(CS.FILE)):
        if r["arm"] == "16-8 Adam":
            q["cs", r["case"], r["s"], "16-8", "adam"] = r
    groups = [("Twist 16-8", "cs", "16-8", {c: range(10) for c in CS.REAL + CS.SIMULATED}),
              ("TwistTS 3 harmonics", "ts", "3", {c: range(k) for c, k in H.CASES.items()}),
              ("TwistTS 6 harmonics", "ts", "6", {c: range(k) for c, k in H.CASES.items()})]
    for name, kind, arm, cases in groups:
        print(f"\n{name}\n| data | Adam | Rprop | Rprop / Adam | worst | in-sample MSE Rprop / Adam | seconds Adam | Rprop |\n" + "|---" * 8 + "|")
        means = []
        for c, S in cases.items():
            a, r = ([q[kind, c, s, arm, o] for s in S] for o in ("adam", "rprop"))
            v = np.log([x["holdout"] / z["holdout"] for x, z in zip(r, a)])
            means.append(v.mean())
            mse = N.gm([x["mse"] / z["mse"] for x, z in zip(r, a)]) if "mse" in a[0] else math.nan
            print(f"| {c} | {N.gm([z['holdout'] for z in a]):.3f} | {N.gm([x['holdout'] for x in r]):.3f} | {math.exp(v.mean()):.3f} | "
                  f"{math.exp(v.max()):.2f} | {mse:.3f} | {np.mean([z['seconds'] for z in a]):.0f} | {np.mean([x['seconds'] for x in r]):.0f} |")
        v = np.array(means)
        h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
        print(f"mean over data: {math.exp(v.mean()):.3f} ({math.exp(v.mean() - h):.3f} to {math.exp(v.mean() + h):.3f}), Rprop better on {np.sum(v < 0)} of {len(v)}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
