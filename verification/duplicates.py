# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Can the duplicate units that unit_penalty leaves on be dropped after the fit?

The best restart of each series and origin of switch_off.py is fitted again. Then, one at a time,
the unit is dropped whose removal raises the MSE least (the head solved again), as long as that is
less than 2 lam^2 MSE: what the largest chance peak of a periodogram of white noise explains.
  any    every unit can be dropped
  same   only units that share their phase with another one that is on: |mean exp(i(g_j - g_k))|
         of at least 0.9
Fixed in advance: adopted if the holdout RMSE relative to keeping all units is at most 1.01 in
geometric mean over the series and at most 1.05 on each; "same" only if "any" fails.
The package does "any" from version 0.13.0, so "keep" is reproduced by version 0.12.0 only.

Usage:  nice -n 19 python verification/duplicates.py run WORKERS | summary
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import switch_off as W  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from twist.layers import design, ridge_head  # noqa: E402

N = W.N
FILE = os.path.join(HERE, "results", "duplicates.json")


def best_restarts():
    best = {}
    for q in json.load(open(W.FILE)):
        k = q["case"], q["o"]
        if k not in best or q["objective"] < best[k]["objective"]:
            best[k] = q
    return best


def drop(g, y, on, ridge, limit, same):
    """Units left on, by backward elimination."""
    def mse(units):
        return float(torch.mean((y - ridge_head(g[:, units], y, ridge)[1]) ** 2))
    alike = (torch.exp(1j * g).T @ torch.exp(-1j * g)).abs() / len(g)
    start = now = mse(on)
    while len(on) > 1:
        can = [j for j in on if not same or max(float(alike[j, k]) for k in on if k != j) >= 0.9]
        if not can:
            break
        after, j = min((mse([k for k in on if k != j]), j) for j in can)
        if after - now > limit * start:
            break
        on, now = [k for k in on if k != j], after
    return on


def job(spec):
    torch.set_num_threads(1)
    case, o, r = spec
    X, y, h = N.data(case)
    n, a = len(y) - N.ORIGINS * h, o * h
    m = N.A.OneRestart(hidden=(16,), n_restarts=1, seed=r, optimizer="rprop", unit_penalty=1.0)
    m.fit(X[a:a + n], y[a:a + n], time=X.shape[1] - 1)
    g, gh = torch.tensor(m.phases()), torch.tensor(m.phases(X[a + n:a + n + h]))
    z, zh = m._prep_train["y"], (y[a + n:a + n + h] - m.y_mean_) / m.y_sd_
    on = np.flatnonzero(m.report()["units_on"]).tolist()
    out = {"case": case, "o": o, "r": r}
    limit = 2 * math.log(n / 0.1) / n
    for arm, units in (("keep", on), ("any", drop(g, z, on, m.ridge, limit, False)),
                       ("same", drop(g, z, on, m.ridge, limit, True))):
        c, fitted = ridge_head(g[:, units], z, m.ridge)
        f = (design(gh[:, units]) @ c).numpy()
        out[arm] = {"units": units, "fit": float(torch.sqrt(torch.mean((z - fitted) ** 2))),
                    "holdout": float(np.sqrt(np.mean((f - zh) ** 2)))}
    return out


def run(workers):
    jobs = [(c, o, q["r"]) for (c, o), q in best_restarts().items()]
    with Pool(workers) as pool:
        json.dump(list(pool.imap_unordered(job, jobs, chunksize=1)), open(FILE, "w"))


def summary():
    q = {(r["case"], r["o"]): r for r in json.load(open(FILE))}
    best, O = best_restarts(), range(N.ORIGINS)
    off = max(abs(q[k]["keep"]["holdout"] / best[k]["holdout"] - 1) for k in q)
    print(f"largest difference of 'keep' from switch_off.json: {off:.1e}\n")
    print("| series | units: keep | any | same | fit: any | same | holdout: any | same | worst origin: any | same |\n" + "|---" * 10 + "|")
    ratios = {"any": [], "same": []}
    for c in N.CASES:
        rel = {(a, f): [q[c, o][a][f] / q[c, o]["keep"][f] for o in O] for a in ratios for f in ("fit", "holdout")}
        for a in ratios:
            ratios[a].append(N.gm(rel[a, "holdout"]))
        print(f"| {c} | " + " | ".join(" ".join(str(len(q[c, o][a]["units"])) for o in O) for a in ("keep", "any", "same")) + " | "
              + " | ".join(f"{N.gm(rel[a, f]):.3f}" for f in ("fit", "holdout") for a in ratios) + " | "
              + " | ".join(f"{max(rel[a, 'holdout']):.2f}" for a in ratios) + " |")
    for a, v in ratios.items():
        print(f"{a}: holdout to keep, mean {N.gm(v):.3f}, worst series {max(v):.3f}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
