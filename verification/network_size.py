# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""How large should the network of Twist be for n observations?  Rprop on a ladder of networks,
one hidden layer (2 to 32 units) and two (4-2 to 16-8), against Adam with 16-8 (the default).
Eight series: the simulated ones of auto_start.py (without year), "five" (1000 hours, a daily
and a weekly sine + the first of five features + noise) and Taylor's demand on time alone, on
calendar features and, in differences, on a lag. Each is forecast from five origins (Taylor a
week, others a tenth of the sample) after a fit to a window of fixed length. Ten restarts; the
one with the lowest in-sample error is scored, as fit() returns it.

Size rule: the largest network of a family with at most n / rho parameters (else the smallest),
rho in 2, 5, 10, 20, 40. The count is only a measure of size: the parameters are not identified,
so nothing here relies on inference about them. Also, for comparison, the network that forecast
best at the earlier origins.
Decision fixed in advance. (family, rho) is chosen by the holdout RMSE relative to the baseline,
geometric mean over cases and origins. To score it on series it was not chosen on, each case
also gets the rule chosen on the other seven. The rule is adopted if, scored that way, the mean
ratio is at most 1, no case is above 1.10 and every forecast is finite.

Usage:  nice -n 19 python verification/network_size.py run WORKERS | summary      (run resumes)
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
import design_checks as D  # noqa: E402

FILE = os.path.join(HERE, "results", "network_size.json")
ONE = [(2,), (4,), (8,), (16,), (32,)]
TWO = [(4, 2), (6, 3), (8, 4), (12, 6), (16, 8)]
FAMILIES = {"one layer": ONE, "two layers": TWO}
RHO = [2, 5, 10, 20, 40]
CASES = ["trend", "slow", "five", "xdaily", "warped", "time-y", "calendar-y", "lag-dy"]
ORIGINS, R = 5, 10
BASE = ("adam", (16, 8))


def data(case):
    """X (time last), y, length of a holdout."""
    if case == "five":
        rng = np.random.default_rng(3)
        t, x = np.arange(1100.0), rng.uniform(-1, 1, (1100, 5))
        y = np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168) + x[:, 0] + 0.2 * rng.normal(size=1100)
        return np.column_stack([x, t]), y, 100
    if case == "calendar-y":
        import run_taylor as T
        z = np.concatenate(T.load())
        t = np.arange(float(len(z)))
        return np.column_stack([t % T.DAY, t % T.WEEK, t]), z, T.H
    X, y, n = D.data(case)
    return X, y, len(y) - n


def n_parameters(hidden, n_feat):
    """Free parameters: mixing (2 per feature, 1 for time, summing to 1), amplitude, exponent and
    shift per unit; weights and one shared exponent per later layer; offsets of all layers but
    the last; the head."""
    k = hidden[0] * (2 * n_feat + 3)
    for a, b in zip(hidden, hidden[1:]):
        k += a + a * b + 1
    return k + 2 * hidden[-1] + 1


def job(spec):
    torch.set_num_threads(1)
    case, optimizer, hidden, o, r = spec
    X, y, h = data(case)
    n = len(y) - ORIGINS * h
    a = o * h
    m = A.OneRestart(hidden=hidden, n_restarts=1, seed=r, optimizer=optimizer)
    m.fit(X[a:a + n], y[a:a + n], time=X.shape[1] - 1)
    sd = float(np.std(y[a:a + n]))
    e = (m.predict(X[a + n:a + n + h]) - y[a + n:a + n + h]) / sd
    return {"case": case, "opt": optimizer, "hidden": list(hidden), "o": o, "r": r, "n": n,
            "k": n_parameters(hidden, X.shape[1] - 1), "fit": float(np.sqrt(m.diagnostics_["mse"]) / sd),
            "holdout": float(np.sqrt(np.mean(e ** 2))), "first_quarter": float(np.sqrt(np.mean(e[:h // 4] ** 2)))}


def run(workers):
    jobs = [(c, *BASE, o, r) for c in CASES for o in range(ORIGINS) for r in range(R)]
    jobs += [(c, "rprop", h, o, r) for c in CASES for h in ONE + TWO for o in range(ORIGINS) for r in range(R)]
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["opt"], tuple(q["hidden"]), q["o"], q["r"]) for q in res}
    jobs = [j for j in jobs if j not in done]
    print(len(jobs), "jobs to run", flush=True)
    with Pool(workers) as pool:
        for k, x in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            res.append(x)
            if k % 20 == 19 or k == len(jobs) - 1:
                json.dump(res, open(FILE + ".tmp", "w"))
                os.replace(FILE + ".tmp", FILE)


def gm(v):
    return float(np.exp(np.mean(np.log(v))))


def summary():
    res = json.load(open(FILE))
    tab = {}
    for q in res:
        tab.setdefault((q["case"], q["opt"], tuple(q["hidden"]), q["o"]), []).append(q)
    best = {k: min(v, key=lambda q: q["fit"]) for k, v in tab.items()}
    n = {q["case"]: q["n"] for q in res}
    k = {(q["case"], tuple(q["hidden"])): q["k"] for q in res}
    origins = range(ORIGINS)

    def ratio(c, h, opt="rprop", f="holdout"):
        """Per origin, against the baseline."""
        v = np.array([best[c, opt, h, o][f] / best[c, *BASE, o][f] for o in origins])
        return np.where(np.isfinite(v), v, np.inf)

    print("not finite:", sum(not np.isfinite(q["holdout"]) for q in res), "of", len(res))
    print("\nHoldout RMSE of Rprop / Adam 16-8, geometric mean over the origins (parameters)")
    print("| case | n | " + " | ".join("-".join(map(str, h)) for h in ONE + TWO) + " |")
    print("|---" * (2 + len(ONE + TWO)) + "|")
    for c in CASES:
        print(f"| {c} | {n[c]} | " + " | ".join(f"{gm(ratio(c, h)):.2f} ({k[c, h]})" for h in ONE + TWO) + " |")
    for label, f in (("all, holdout", "holdout"), ("all, first quarter", "first_quarter"), ("all, in-sample", "fit")):
        print(f"| {label} | | " + " | ".join(f"{gm([gm(ratio(c, h, f=f)) for c in CASES]):.2f}" for h in ONE + TWO) + " |")

    def pick(c, family, rho):
        return [h for i, h in enumerate(FAMILIES[family]) if i == 0 or k[c, h] <= n[c] / rho][-1]
    score = {(f, p): {c: gm(ratio(c, pick(c, f, p))) for c in CASES} for f in FAMILIES for p in RHO}
    print("\n| family | rows per parameter | mean ratio | worst case | networks |\n|---|---|---|---|---|")
    for (f, p), s in score.items():
        print(f"| {f} | {p} | {gm(list(s.values())):.3f} | {max(s.values()):.2f} | "
              + ", ".join(f"{c} {'-'.join(map(str, pick(c, f, p)))}" for c in CASES) + " |")
    out = {}
    for c in CASES:
        rule = min(score, key=lambda s: gm([score[s][d] for d in CASES if d != c]))
        out[c] = score[rule][c]
        print(f"left out {c}: {rule} -> {out[c]:.3f}")
    print(f"on cases left out: mean ratio {gm(list(out.values())):.3f}, worst {max(out.values()):.3f}")

    print("\nFrom the second origin on: the network with the lowest forecast error at the earlier origins")
    for f, hs in {**FAMILIES, "both": ONE + TWO}.items():
        v = []
        for c in CASES:
            for o in origins[1:]:
                past = lambda h: gm([best[c, "rprop", h, q]["holdout"] for q in range(o)])  # noqa: E731
                v.append(ratio(c, min(hs, key=past))[o])
        v = np.array(v).reshape(len(CASES), ORIGINS - 1)
        print(f"  {f}: mean ratio {gm(v):.3f}, by case {[round(gm(x), 2) for x in v]}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
