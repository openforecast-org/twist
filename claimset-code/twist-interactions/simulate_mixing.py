# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Simulation: a second layer that mixes the signals of the first and squares the sum or raises it to a power
(mixing_layer.py), against all products of the cycles. Arms:

  Basic      defaults of TwistTS
  Basic+     Basic, and all signals of layer 1 in the head: the harmonics ORDERS of every clock, the year included.
             The second layer without nodes, and with a power node at d = 1
  Full       Basic and all products of the signals of two cycles, clocks held (arm Fa of the previous studies)
  Full+      Full with the head of Basic+
  Square k   Basic+ and k = 1, 2, 3 square nodes (each larger model grown from the best one before)
  Square-auto  the number of nodes, 0 to 3, by rolling origins inside the training sample
  Power k    Basic+ and k power nodes; "Power 1" is the arm Power
  Square 4 to 8, Square-auto 8   a diagnostic: how many squares would be needed
  ... joint  then the shifts and shapes of layer 1 trained with the nodes: Basic+, Square-auto, Power 1

Data: hourly and daily, the processes of dgp.py; "hourly short" and "daily short", the last 548 days of the same
training samples; "four": hourly with the cycles 24, 168, 730.5 and 8766 (dgp_four below).
All arms: warps, terms, alpha and nodes from the training sample; at every test origin the head and the level are
solved again on a window of the same length.

Cut for time (extra() below): hourly without Square 4 to 8, and Power 2 and 3 only on the first replication; hourly and
four without Power 2 and 3 at the higher limit.

Usage: python simulate_mixing.py --reps DATA=R,... --workers W [--seed S] [--pilot N] [--limits 1,4]
  --pilot N  only N random series of every data set
Writes mixing.jsonl to $CLAIMSET_RUN_DIR (or ./output) and a summary to $CLAIMSET_RESULTS.
"""
import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import numpy as np
from scipy.signal import lfilter

import mixing_layer as ml
import second_layer as sl
from dgp import MAIN, ORIGINS, SETUP, STEP, TRAPS, curve, simulate

SETUP["four"] = {"per_day": 24, "days": 1095, "lags": (24.0, 168.0, 730.5, 8766.0), "H": 48}
old.ORDERS["four"] = ((1, 2, 3, 4), (1, 2, 3), (1, 2), (1, 2))
old.BLOCKS["four"] = {f"{i}{j}": (i, j) for i in range(4) for j in range(i + 1, 4)}
SHORT = 548                                             # days of the short training samples
CV = {"hourly": (12, 31), "daily": (26, 14), "four": (12, 31),
      "hourly short": (5, 31), "daily short": (12, 14)}   # origins, days between; the first with over a year before it
DATA = tuple(CV)
STEPS, MOST, MORE = sl.MOST_STEPS, 3, 8


def extra(data, rep, times):
    """(largest number of square nodes, of power nodes) fitted at the limit `times`."""
    return MOST if data == "hourly" else MORE, 1 if data == "hourly" and rep or data in ("hourly", "four") and times > 1 else MOST


def cells(data):
    freq = data.split()[0]
    if freq == "four":
        what = [(k, s) for k in ("day-year", "day-month", "three pairs") for s in (0.06, 0.2)] + [("none", 0.0)]
    elif data.endswith("short"):
        what = [(k, 0.06) for k in new.KINDS[freq]] + [("none", 0.0)] + [(k, 0.0) for k in TRAPS]
    else:
        return new.cells(freq)
    return [(k, s, p, v) for k, s in what for p in new.PHIS for v in new.NOISES]


def dgp_four(kind, size, phi, noise, seed):
    """As dgp.simulate, four cycles. An interaction is a product of a curve of the longer cycle (harmonics 1, 2) and one
    of the shorter (day 1 to 6, week 1 to 3): day-year, day-month, or day-year, day-month and week-year in equal parts."""
    s, rng = SETUP["four"], np.random.default_rng(seed)
    d, n = s["per_day"], s["days"] * s["per_day"]
    N = n + (STEP * (ORIGINS - 1)) * d + s["H"]
    t = np.arange(N, dtype=float)
    unit = lambda x: (x - x[:n].mean()) / x[:n].std()
    u = [t / p + (rng.uniform() if p > 200 else 0) for p in s["lags"]]
    shapes = (range(1, 7), range(1, 4), (1, 2), (1, 2))
    parts = np.sqrt(np.array((0.40, 0.10, 0.10, 0.30, 0.10)) * (1 - size - noise))
    walk = np.cumsum(rng.standard_normal(N))
    level = parts[-1] * walk / walk[:n].std()
    fixed = sum(a * unit(curve(rng, x, h)) for a, x, h in zip(parts, u, shapes))
    pairs = {"day-year": [(0, 3)], "day-month": [(0, 2)], "three pairs": [(0, 3), (0, 2), (1, 3)], "none": []}[kind]
    if pairs:
        fixed = fixed + np.sqrt(size) * unit(sum(unit(unit(curve(rng, u[j], (1, 2), 1.5)) * unit(curve(rng, u[i], shapes[i]))) for i, j in pairs))
    e = lfilter([1.0], [1.0, -phi], rng.standard_normal(N + 500))[500:] * np.sqrt(noise * (1 - phi ** 2))

    def target(o):
        h = np.arange(o, o + s["H"])
        return fixed[h] + level[o - 1] + phi ** (h - o + 1) * e[o - 1]
    return fixed + level + e, target, n


def fit_arms(x, orders, cv, H, seed, limit, most, before):
    """{arm: (layer, share of other starts, ...)}. before: the stages of the same fit of Basic at a lower limit; a stage
    is taken over if its inputs did not change and none of its descents met the limit."""
    model, stages, same = ml.Model(x, orders), {}, set()
    zero = ml.Training(model).state(model.start())["f"]

    def stage(name, run, *needs):
        if before is not None and name in before and same.issuperset(needs) and not before[name][1]:
            stages[name] = before[name]
            same.add(name)
        else:
            tic = time.process_time()
            out, runs = run()
            stages[name] = (out, any(r["stop"] == "limit" for r in runs), time.process_time() - tic)
        return stages[name][0]

    def grown(kind, most):
        def run():
            out, seconds = ml.grow(model, kind, most, limit, np.random.default_rng([*seed, kind == "power"]))
            return (out, seconds), [r for runs in out for r in runs]
        return run
    arms = {"Basic+": model.start()}
    runs, cpu, rec = {}, {}, {"cv": {}, "f": {"Basic+": zero}, "stops": {}, "steps": {}, "nodes": {}}
    for kind, count in zip(("square", "power"), most):
        out, seconds = stage(kind, grown(kind, count))
        out = out[:count]                                   # taken over from a lower limit: it can have more nodes
        for k, r in enumerate(out, 1):
            name = f"{kind.capitalize()} {k}"
            best = min(r, key=lambda v: v["f"])
            arms[name], runs[name], cpu[name] = best["th"], r, sum(seconds[:k])
            rec["stops"][name], rec["steps"][name] = [v["stop"] == "limit" for v in [best, *r]], [v["steps"] for v in r]
            rec["f"][name] = best["f"]

    def error(th):
        W = model.columns(th)
        fc = ml.Windows(x.alpha, x.y, W, cv, H).forecast(np.arange(len(W)), (), len(th.V))
        return float(np.mean([(x.y[o:o + H] - f) ** 2 for (_, o), f in zip(cv, fc)]))
    for name, top in (("Square-auto", MOST), *((("Square-auto 8", MORE),) if most[0] == MORE else ())):
        tic = time.process_time()
        path = ["Basic+"] + [f"Square {k}" for k in range(1, top + 1)]
        rec["cv"][name] = [error(arms[a]) for a in path]
        k = rec["nodes"][name] = int(np.argmin(rec["cv"][name]))
        arms[name], rec["f"][name] = arms[path[k]], rec["f"][path[k]]
        cpu[name] = cpu[path[-1]] + time.process_time() - tic
        rec["stops"][name] = rec["stops"].get(path[k], [False])
    for name, needs in (("Basic+", ()), ("Square-auto", ("square",)), ("Power 1", ("power",))):
        def run(th=arms[name]):
            r = ml.Training(model, True).descend(th, limit)
            return r, [r]
        r = stage(name + " joint", run, *needs)
        joint = name + " joint"
        arms[joint], rec["f"][joint], rec["stops"][joint], rec["steps"][joint] = r["th"], r["f"], [r["stop"] == "limit"], [r["steps"]]
        cpu[joint] = cpu.get(name, 0.0) + stages[joint][2]
    rec["d"] = {a: [round(float(v), 4) for v in th.exponents()] for a, th in arms.items() if th.kind == "power"}
    rec["d starts"] = [round(float(r["th"].exponents()[0]), 4) for r in runs["Power 1"]]
    return model, arms, runs, rec, cpu, stages


def forecasts(x, freq, model, arms, runs, windows, H):
    """({arm: forecasts}, {arm: [head columns, trained numbers beyond Basic]}, {arm: forecasts of its starts})."""
    W, use, top = [model.head(x.start)], {}, 2 * len(model.terms)
    F, four = new.fa_rows(x, freq, old.ORDERS[freq])
    own, plain, full = np.arange(2 * len(x.terms)), np.arange(top), np.arange(top, top + len(F))
    W.append(F)
    top += len(F)
    X, use = W[0][model.at], {"Basic": (own, (), 0), "Full": (np.r_[own, full], four, 0), "Full+": (np.r_[plain, full], four, 0)}

    def add(name, th, joint=False):
        nonlocal top
        new_rows = model.columns(th) if joint else model.nodes(th, X)[0]
        W.append(new_rows)
        use[name] = (np.r_[plain[:0] if joint else plain, np.arange(top, top + len(new_rows))].astype(int), (), len(th.V))
        top += len(new_rows)
    for a, th in arms.items():
        add(a, th, a.endswith("joint"))
    for a, r in runs.items():
        for i, v in enumerate(r):
            add((a, i), v["th"])
    solver = ml.Windows(x.alpha, x.y, np.vstack(W), windows, H)
    out = {a: solver.forecast(*u) for a, u in use.items()}
    size = {a: [len(u[0]), 0] for a, u in use.items() if isinstance(a, str)}
    for a, th in arms.items():
        size[a][1] = len(th.V) * (model.p - 1 if th.kind == "square" else model.p + 1) + (2 * x.C if a.endswith("joint") else 0)
    starts = {a: [out.pop((a, i)) for i in range(len(r))] for a, r in runs.items()}
    return out, size, starts


def agreement(runs, starts, zero, scale):
    """Per number of nodes: for every start its objective above the best, as a share of the gain of the best, and the
    root mean squared difference of its forecasts from those of the best, in units of the RMSSE."""
    out = {}
    for a, r in runs.items():
        f = np.array([v["f"] for v in r])
        b = int(np.argmin(f))
        out[a] = [[round(float((f[i] - f[b]) / max(zero - f[b], 1e-300)), 5),
                   round(float(np.sqrt(np.mean((starts[a][i] - starts[a][b]) ** 2)) / scale), 5)] for i in range(len(r)) if i != b]
    return out


def study(y, t, n, data, model_of, cv, windows, H, seed, limits, most, scale, truth):
    """One record per limit. most: limit -> numbers of nodes (extra). truth: window number -> the values forecast."""
    freq, m, stages, out = data.split()[0], None, None, []
    lags = SETUP[freq]["lags"]
    for times in limits:
        if m is None or stops["search"][0] or stops["polish"][0]:           # else a higher limit gives the same Basic
            m, seconds, stops = new.default_fit(model_of(), t[:n], y[:n], times)
            stages = None
        x = sl.Series(y, t, n, lags, m.get_params())
        hits = ml.FLOOR_HITS[0]
        model, arms, runs, rec, cpu, stages = fit_arms(x, old.ORDERS[freq], cv, H, seed, STEPS * times, most(times), stages)
        tic = time.process_time()
        fc, columns, starts = forecasts(x, freq, model, arms, runs, windows, H)
        rec.update({"limit": times, "alpha": x.alpha, "columns": columns, "floor hits": ml.FLOOR_HITS[0] - hits,
                    "cpu": {"Basic": seconds, **cpu, "all test solves": time.process_time() - tic},
                    "agree": agreement(runs, starts, rec["f"]["Basic+"], scale),
                    "test": {a: [round(float(np.sqrt(np.mean((truth(i) - f) ** 2)) / scale), 5) for i, f in enumerate(v)] for a, v in fc.items()}})
        rec["stops"]["Basic"] = [bool(stops["search"][0] or stops["polish"][0])]
        rec["cpu"] = {k: round(v, 3) for k, v in rec["cpu"].items()}
        out.append(rec)
    return out


def one(job):
    data, (kind, size, phi, noise), rep, seed, limits = job
    import torch
    from twist import TwistTS
    torch.set_num_threads(1)
    freq = data.split()[0]
    s, key = SETUP[freq], [seed, list(SETUP).index(freq), cells(data).index((kind, size, phi, noise)), rep]
    if data.endswith("short"):
        key.append(1)                       # other series than the long ones
    y, target, n = dgp_four(kind, size, phi, noise, key) if freq == "four" else simulate(freq, kind, size, phi, noise, key)
    H, d = s["H"], s["per_day"]
    if data.endswith("short"):
        y, n = y[n - SHORT * d:], SHORT * d
    count, gap = CV[data]
    cv = [(0, n - H - j * gap * d) for j in range(count)]
    test = [(j * STEP * d, n + j * STEP * d) for j in range(ORIGINS)]
    recs = study(y, np.arange(len(y), dtype=float), n, data, lambda: TwistTS(periods=s["lags"][:-1], seed=1), cv, test, H, key, limits, lambda times: extra(data, rep, times),
                 np.sqrt(np.mean(np.diff(y[:n]) ** 2)), lambda i: y[test[i][1]:test[i][1] + H])
    return [{"data": data, "kind": kind, "size": size, "phi": phi, "noise": noise, "rep": rep, **r} for r in recs]


def safe(job):
    while old.others_busy() > old.OTHERS:
        time.sleep(15)
    try:
        return one(job)
    except Exception as error:              # a failure is a result: recorded and reported
        return [{"data": job[0], "kind": job[1][0], "size": job[1][1], "phi": job[1][2], "noise": job[1][3], "rep": job[2], "failed": repr(error)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default=",".join(f"{d}=1" for d in DATA))
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--limits", type=lambda v: tuple(map(int, v.split(","))), default=(1,))
    args = ap.parse_args()
    rng, jobs = np.random.default_rng(1), []
    for part in args.reps.split(","):
        data, reps = part.split("=")
        mine = [(data, c, r, args.seed, args.limits) for c in cells(data) for r in range(int(reps))]
        jobs += [mine[i] for i in rng.permutation(len(mine))][:args.pilot or None]
    jobs.sort(key=lambda j: DATA.index(j[0]) if j[0] != "four" else -1)       # the long ones first
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", new.ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    tic, recs = time.time(), []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "mixing.jsonl", "w") as out:
        for i, r in enumerate(pool.imap_unordered(safe, jobs), 1):
            recs += r
            out.writelines(json.dumps(v) + "\n" for v in r)
            out.flush()
            if i % 50 == 0:
                print(i, "of", len(jobs), round(time.time() - tic), "s", flush=True)
    good = [r for r in recs if "failed" not in r]
    results = [{"variable": v, "value": k, "conditions": {"data": "all"}} for v, k in
               (("series fitted", len(good)), ("series failed", len(recs) - len(good)), ("wall-clock seconds", round(time.time() - tic)))]
    for data in DATA:
        for times in args.limits:
            mine = [r for r in good if r["data"] == data and r["limit"] == times]
            for name, field, how in (("mean CPU seconds", "cpu", np.mean), ("mean RMSSE", "test", np.mean),
                                     ("share of fits stopped by the limit", "stops", lambda v: np.mean([w[0] for w in v]))):
                for a in sorted({a for r in mine for a in r[field]}):
                    v = [r[field][a] for r in mine if a in r[field]]
                    results.append({"variable": name, "value": float(how(v)), "conditions": {"data": data, "arm": a, "limit": times, "series": len(v)}})
    print({r["failed"] for r in recs if "failed" in r}, len(good), "good,", round(time.time() - tic), "s")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
