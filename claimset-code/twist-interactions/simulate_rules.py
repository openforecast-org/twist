# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The square second layer: which harmonics feed it, how many nodes, how they start (rules in layer_rules.py), and
whether a cycle with two shapes needs more nodes than there are clocks (the last two kinds of dgp.py).

Arms, for each rule of the harmonics (fixed, auto, spectrum); S: the number of clocks, daily 2, hourly 3, four cycles 4:
  Basic, Basic+, Full, Full+   as in simulate_mixing.py
  Square J            J nodes, grown one by one, the best of four starts for every number (all sizes up to S + 1 with
                      the fixed harmonics, S + 2 for the families of shapes and electricity, S with the other rules)
  Square S average    the mean of the forecasts of the four starts with S nodes
  Square J from Full  one start, from the eigenvectors of Full's products
  Square-auto         fixed harmonics: 0 to 3 nodes by rolling origins, the earlier rule
Spread, fixed harmonics, S nodes: root mean squared difference of the forecasts, in units of the RMSSE,
  starts   of every other start from the best of the four
  seeds    between two runs with other random starts
  week     between the training sample and the same without its first week, clocks, harmonics and alpha held; also for
           Full and Basic, which have no starts
All with 4 times the default limits on training steps, for Basic too.

Data: those of simulate_mixing.py; "hourly shapes" and "daily shapes": the families "one shape" and "two shapes";
"electricity": the exploration data (experiments/electricity/data/explore_hourly.csv), 11 series at 11 origins.

Usage: python simulate_rules.py --reps DATA=R,... --workers W --seed S [--pilot N]
Writes rules.jsonl to $CLAIMSET_RUN_DIR (or ./output) and a summary to $CLAIMSET_RESULTS.
"""
import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import simulate_mixing as sm
import numpy as np

import layer_rules as lr
import second_layer as sl
from dgp import ORIGINS, SETUP, STEP, simulate

TIMES = 4
SHAPES = ("one shape", "two shapes")
DATA = (*sm.DATA, "hourly shapes", "daily shapes", "electricity")


def cells(data):
    if data.endswith("shapes"):
        return [(k, s, p, v) for s in (0.06, 0.2) for p in new.PHIS for v in new.NOISES for k in SHAPES]
    return sm.cells(data)


def distance(a, b, scale):
    return round(float(np.sqrt(np.mean((a - b) ** 2)) / scale), 5)


def study(y, t, n, data, model, cv, windows, H, seed, scale, truth):
    """One record. truth: window number -> the values forecast (used for the errors only)."""
    freq = "hourly" if data == "electricity" else data.split()[0]
    lags, week = SETUP[freq]["lags"], 7 * SETUP[freq]["per_day"]
    m, basic, stops = new.default_fit(model, t[:n], y[:n], TIMES)
    x, S, limit = sl.Series(y, t, n, lags, m.get_params()), len(lags), sl.MOST_STEPS * TIMES
    shapes = data.endswith("shapes")
    orders, tics = {"fixed": lr.FIXED[freq]}, {"fixed": 0.0}
    rec = {"S": S, "alpha": x.alpha, "terms": x.terms, "test": {}, "columns": {}, "cpu": {"Basic": basic}, "steps": {}, "f": {}, "table": {}, "spread": {},
           "stop": {"Basic": bool(stops["search"][0] or stops["polish"][0])}}
    if not shapes:
        tic = time.process_time()
        orders["auto"], tics["auto"] = lr.auto_orders(x, cv, H), time.process_time() - tic
        tic = time.process_time()
        orders["spectrum"], rec["ratios"] = lr.spectrum_orders(y[:n], lags, week)
        tics["spectrum"] = time.process_time() - tic
    rec["orders"] = orders
    # the test windows, then the same without their first week (for the spread "week")
    both = [*windows, *((lo + week, o) for lo, o in windows)]
    for rule, h in orders.items():
        fixed = rule == "fixed"
        r = lr.Rule(x, freq, h, limit)
        r.grow(S + 2 if shapes or fixed and data == "electricity" else S + 1 if fixed else S, seed)
        r.from_full([S, S + 1, S + 2] if shapes else [S])
        if fixed and not shapes:
            rec["nodes"] = r.by_origins(cv, H)
        fc, size = r.forecasts(both if fixed else windows, H, [S])
        whole = {a: v[:len(windows)] for a, v in fc.items()}
        for a in size:
            name = a if a == "Basic" else f"{a} [{rule}]"
            rec["test"][name] = [round(float(np.sqrt(np.mean((truth(i) - f) ** 2)) / scale), 5) for i, f in enumerate(whole[a])]
            rec["columns"][name] = size[a]
            if a != "Basic":
                rec["cpu"][name] = r.cpu.get(a, 0.0) + tics[rule]
            for what in ("steps", "f", "stop"):
                if a in getattr(r, what):
                    rec[what][name] = getattr(r, what)[a]
        v = lr.leading(r.B, 1)[1]
        rec["table"][rule] = [float(q) for q in v[:12]] + [float(np.sum(v ** 2))]
        f = np.array([q["f"] for q in r.runs[S]])
        b, gain = int(np.argmin(f)), r.f["Basic+"] - f.min()
        apart = lambda g, z: [round(float((g - f[b]) / max(gain, 1e-300)), 5), distance(z, whole[f"Square {S}"], scale)]
        rec["spread"][rule] = {"starts": [apart(f[i], whole[S, i]) for i in range(len(f)) if i != b],
                               "from Full": apart(r.f[f"Square {S} from Full"], whole[f"Square {S} from Full"])}
        if fixed and not shapes:
            arms = (f"Square {S}", f"Square {S} average", f"Square {S} from Full")
            other = lr.Rule(x, freq, h, limit)
            other.grow(S, [*seed, 1])
            fc2 = other.forecasts(windows, H, [S], False)[0]
            rec["spread"]["seeds"] = {a: distance(fc2[a], whole[a], scale) for a in arms[:2]}
            x3 = sl.Series(y[week:], t[week:], n - week, lags, m.get_params())
            short = lr.Rule(x3, freq, h, limit)
            short.grow(S, seed)
            short.from_full([S])
            fc3 = short.forecasts([(lo, o - week) for lo, o in windows], H, [S])[0]
            rec["spread"]["week"] = {a: distance(fc3[a], whole[a], scale) for a in ("Basic", "Basic+", "Full", "Full+", *arms)}
            # of it, the part that comes from the window of the head and the level alone, the nodes held
            rec["spread"]["week, nodes held"] = {a: distance(fc[a][len(windows):], whole[a], scale) for a in arms}
            for name, g in (("other seeds", fc2), ("week less", fc3)):
                rec["test"].update({f"{a} [{name}]": [round(float(np.sqrt(np.mean((truth(i) - f) ** 2)) / scale), 5) for i, f in enumerate(g[a])]
                                    for a in arms if a in g})
    rec["cpu"] = {k: round(v, 3) for k, v in rec["cpu"].items()}
    return rec


def one(job):
    data, (kind, size, phi, noise), rep, seed = job
    import torch
    from twist import TwistTS
    torch.set_num_threads(1)
    freq, cell = data.split()[0], (kind, size, phi, noise)
    s, place = SETUP[freq], cells(data).index(cell)
    if data.endswith("shapes"):
        place //= len(SHAPES)               # the two families in pairs, from the same seed
    key = [seed, list(SETUP).index(freq), place, rep] + ([1] if data.endswith("short") else [2] if data.endswith("shapes") else [])
    y, _, n = sm.dgp_four(kind, size, phi, noise, key) if freq == "four" else simulate(freq, kind, size, phi, noise, key)
    H, d = s["H"], s["per_day"]
    if data.endswith("short"):
        y, n = y[n - sm.SHORT * d:], sm.SHORT * d
    count, gap = sm.CV[data if data in sm.CV else freq]
    cv = [(0, n - H - j * gap * d) for j in range(count)]
    test = [(j * STEP * d, n + j * STEP * d) for j in range(ORIGINS)]
    rec = study(y, np.arange(len(y), dtype=float), n, data, TwistTS(periods=s["lags"][:-1], seed=1), cv, test, H, key,
                np.sqrt(np.mean(np.diff(y[:n]) ** 2)), lambda i: y[test[i][1]:test[i][1] + H])
    return {"data": data, "kind": kind, "size": size, "phi": phi, "noise": noise, "rep": rep, **rec}


def real(job):
    """As fit of electricity_mixing.py."""
    import torch
    import interaction_diagnostic as idg
    from common import scale, time_index
    torch.set_num_threads(1)
    _, s, label, H, times, y, future = job
    n, t = len(y), time_index(times, "hourly")
    if not np.all(np.diff(t) == 1):
        raise ValueError("missing hours")
    count, gap = sm.CV["hourly"]
    cv = [(0, n - H - j * gap * 24) for j in range(count)]
    rec = study(np.r_[y, np.zeros(H)], np.r_[t, t[-1] + np.arange(1, H + 1)], n, "electricity", idg.model("hourly", "A"), cv, [(0, n)], H, [1, n],
                scale(y), lambda i: future)
    return {"data": "electricity", "series": s, "origin": label, **rec}


def safe(job):
    while old.others_busy() > old.OTHERS + 2:
        time.sleep(15)
    try:
        return real(job) if job[0] == "electricity" else one(job)
    except Exception as error:              # a failure is a result: recorded and reported
        return {"data": job[0], "job": [str(v) for v in job[1:4 if job[0] != "electricity" else 3]], "failed": repr(error)}


def electricity_jobs():
    import rank_one_prototype as r1
    from common import window
    data, jobs = r1.ad.read_data(), []
    for s in r1.ad.included(data):
        times, y = data["hourly"][s]
        for o in r1.used_origins(data, "hourly", s):
            i = o["origin"]
            jobs.append(("electricity", s, o["label"], o["H"], *window(times, y, "hourly", i), y[i:i + o["H"]]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pilot", type=int, default=0)
    args = ap.parse_args()
    rng, jobs = np.random.default_rng(1), []
    for part in args.reps.split(","):
        data, reps = part.split("=")
        mine = electricity_jobs() if data == "electricity" else [(data, c, r, args.seed) for r in range(int(reps)) for c in cells(data)]
        jobs += [mine[i] for i in rng.permutation(len(mine))][:args.pilot or None]
    jobs.sort(key=lambda j: ("four", "electricity", "hourly", "hourly shapes", "hourly short", "daily", "daily shapes", "daily short").index(j[0]))   # the long ones first
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", new.ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    tic, recs = time.time(), []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "rules.jsonl", "w") as out:
        for i, r in enumerate(pool.imap_unordered(safe, jobs), 1):
            recs.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
            if i % 20 == 0:
                print(i, "of", len(jobs), round(time.time() - tic), "s", flush=True)
    good = [r for r in recs if "failed" not in r]
    results = [{"variable": v, "value": k, "conditions": {"data": "all"}} for v, k in
               (("series fitted", len(good)), ("series failed", len(recs) - len(good)), ("wall-clock seconds", round(time.time() - tic)))]
    for data in DATA:
        mine = [r for r in good if r["data"] == data]
        for name, field in (("mean CPU seconds", "cpu"), ("mean RMSSE", "test"), ("share of fits stopped by the limit", "stop")):
            for a in sorted({a for r in mine for a in r[field]}):
                results.append({"variable": name, "value": float(np.mean([r[field][a] for r in mine if a in r[field]])), "conditions": {"data": data, "arm": a, "series": len(mine)}})
    print({r["failed"] for r in recs if "failed" in r}, len(good), "good,", round(time.time() - tic), "s")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
