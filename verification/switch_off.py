# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Can units switch themselves off (unit_penalty=1), so that the size of the network need not be
chosen?  One layer of 16 units with Rprop on the series, origins and restarts of
network_size.py, whose results are the comparison. The restart with the lowest objective is
scored, after the refit of the units that stay on ("shrunk": before it, from the prototype).
Decision fixed in advance: holdout RMSE relative to Adam 16-8, geometric mean at most 1 over the
series and at most 1.10 on each. Reported too: relative to the best fixed size of one layer on
each series, chosen with hindsight.

Usage:  nice -n 19 python verification/switch_off.py run WORKERS | summary      (run resumes)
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

FILE = os.path.join(HERE, "results", "switch_off.json")


def job(spec):
    torch.set_num_threads(1)
    case, o, r = spec
    X, y, h = N.data(case)
    n, a = len(y) - N.ORIGINS * h, o * h
    m = N.A.OneRestart(hidden=(16,), n_restarts=1, seed=r, optimizer="rprop", unit_penalty=1.0)
    m.fit(X[a:a + n], y[a:a + n], time=X.shape[1] - 1)
    e = (m.predict(X[a + n:a + n + h]) - y[a + n:a + n + h]) / np.std(y[a:a + n])
    return {"case": case, "o": o, "r": r, "objective": m.diagnostics_["objective_standardised"],
            "holdout": float(np.sqrt(np.mean(e ** 2))), "units": int(m.report()["units_on"].sum())}


def run(workers):
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["o"], q["r"]) for q in res}
    jobs = [(c, o, r) for c in N.CASES for o in range(N.ORIGINS) for r in range(N.R) if (c, o, r) not in done]
    with Pool(workers) as pool:
        for x in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary():
    origins = range(N.ORIGINS)
    best = {}
    for q in json.load(open(FILE)):
        k = q["case"], q["o"]
        if k not in best or q["objective"] < best[k]["objective"]:
            best[k] = q
    old = {}
    for q in json.load(open(N.FILE)):
        k = q["case"], q["opt"], tuple(q["hidden"]), q["o"]
        if k not in old or q["fit"] < old[k]["fit"]:
            old[k] = q
    ratios = []
    print("| series | to Adam 16-8 | to 16 units without the penalty | to the best fixed size | units on |\n|---|---|---|---|---|")
    for c in N.CASES:
        def to(opt, h):
            return N.gm([best[c, o]["holdout"] / old[c, opt, h, o]["holdout"] for o in origins])
        h = max(N.ONE, key=lambda h: to("rprop", h))
        ratios.append(to(*N.BASE))
        print(f"| {c} | {ratios[-1]:.2f} | {to('rprop', (16,)):.2f} | {to('rprop', h):.2f} ({h[0]}) | "
              + " ".join(str(best[c, o]["units"]) for o in origins) + " |")
    print(f"to Adam 16-8: mean {N.gm(ratios):.3f}, worst {max(ratios):.3f}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
