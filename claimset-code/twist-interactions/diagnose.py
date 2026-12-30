# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Why do blocks of cross terms help some series that have no interaction? Written after seeing RN3.

The defaults have no yearly clock and may leave out harmonics, and on a warped clock sampled a few times per cycle
the products are not free of main effects. Main effects that the defaults lack are therefore offered to the same
solve at held clocks, without warps, with and without the blocks:
  short    harmonics 1 to 6 of the day and 1 to 3 of the week (daily data: 1 to 3 of the week)
  year     harmonics 1 and 2 of the year
  centred  daily data: the week-by-year block with the mean over the seven days taken out of the week waves
Also, from the main run: rejections of day-by-week by whether the defaults themselves have cross terms (the input
"onestep" contains the waves of the defaults); and from the pilot run: refitting against held clocks.

Usage: python diagnose.py main_series.jsonl.gz pilot_series.jsonl --reps-hourly R --reps-daily R --workers W
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path

import simulate as sim            # first: it pins the numerical libraries to one thread
import numpy as np

from dgp import ORIGINS, SETUP, STEP, simulate
from evaluate import load

KINDS = {"hourly": (("none", 0.0), ("day-week", 0.004), ("day-year", 0.06)),
         "daily": (("none", 0.0), ("warp", 0.0), ("week-year", 0.004), ("week-year", 0.06))}


def arms(freq):
    blocks = tuple(sim.BLOCKS[freq])
    more = [(b,) for b in blocks] if freq == "hourly" else [("centred",), ("year", "centred")]
    return [(), blocks, *more, ("short",), ("year",), ("short", "year"), ("year", *blocks), ("short", "year", *blocks)]


def extended(m, freq, N):
    s = sim.Solver(m, freq, N)

    def add(name, X, pairs):
        s.where[name] = np.arange(s.W.shape[1], s.W.shape[1] + X.shape[1])
        s.pairs = np.r_[s.pairs, s.pairs.max() + 1 + pairs]
        s.W = np.column_stack([s.W, X])
    lags, plain = SETUP[freq]["lags"], lambda lag, h: sim.r1.clock_waves(lag, 1.0, 0.0, h, s.t)
    H = {"hourly": ((1, 2, 3, 4, 5, 6), (1, 2, 3)), "daily": ((1, 2, 3),)}[freq]
    add("short", np.column_stack([plain(lag, h) for lag, h in zip(lags, H)]),
        np.concatenate([10 * i + np.tile(np.arange(len(h)), 2) for i, h in enumerate(H)]))
    add("year", plain(lags[-1], (1, 2)), np.tile(np.arange(2), 2))
    if freq == "daily":
        p = m.get_params()
        used = np.any(np.asarray(p["N"])[:, 0] != 0)
        W = sim.r1.clock_waves(7.0, p["k"][0] if used else 1.0, p["t0"][0] if used else 0.0, (1, 2, 3), s.t)
        b = s.pairs[s.where["week-year"]]
        add("centred", sim.r1.products(W - W[:7].mean(0), plain(lags[-1], (1, 2))), b - b.min())
    return s


def one(job):
    freq, cell, rep, seed = job
    import torch
    from twist import TwistTS
    torch.set_num_threads(1)
    y, _, n = simulate(freq, *cell, [seed, 7, *sim.key(job)])            # series of its own
    s, sets = SETUP[freq], arms(freq)
    m = TwistTS(periods=s["lags"][:-1], seed=1).fit(np.arange(n, dtype=float), y[:n])
    solver, scale = extended(m, freq, len(y)), np.sqrt(np.mean(np.diff(y[:n]) ** 2))
    e = np.zeros((len(sets), ORIGINS))
    for j in range(ORIGINS):
        o = n + j * STEP * s["per_day"]
        for i, g in enumerate(solver.window(y, o - n, o, sets)[0]):
            e[i, j] = np.sqrt(np.mean((y[o:o + s["H"]] - g[0]) ** 2)) / scale
    return freq, cell, rep, e.mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("pilot")
    ap.add_argument("--reps-hourly", type=int, default=6)
    ap.add_argument("--reps-daily", type=int, default=30)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    reps = {"hourly": args.reps_hourly, "daily": args.reps_daily}
    jobs = [(f, (k, s, p, v), r, 20261230) for f in SETUP for k, s in KINDS[f] for p in sim.PHIS for v in sim.NOISES for r in range(reps[f])]
    while sim.others_busy() > sim.OTHERS:
        pass
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        got = pool.map(one, [jobs[i] for i in np.random.default_rng(1).permutation(len(jobs))], 1)
    out = []

    def put(variable, value, **conditions):
        out.append({"variable": variable, "value": float(value), "conditions": conditions})
    for f in SETUP:
        names = [" + ".join(("A", *a)) for a in arms(f)]
        for k, s in KINDS[f]:
            E = np.array([e for g, c, _, e in got if g == f and c[:2] == (k, s)])
            print(f"\n{f}, {k} {s:g}, {len(E)} series: mean RMSSE, difference from A (s.e.)")
            for i, name in enumerate(names):
                d = E[:, i] - E[:, 0]
                print(f"  {name:45s} {E[:, i].mean():.4f} {d.mean():+.4f} ({d.std(ddof=1) / np.sqrt(len(d)):.4f})")
                put("mean RMSSE", E[:, i].mean(), data=f, simulated=f"{k} {s:g}", arm=name)
                put("difference in mean RMSSE from A", d.mean(), data=f, simulated=f"{k} {s:g}", arm=name)
            i, j = names.index(" + ".join(("A", "short", "year"))), len(names) - 1
            d = E[:, j] - E[:, i]
            print(f"  blocks beyond short and year: {d.mean():+.4f} ({d.std(ddof=1) / np.sqrt(len(d)):.4f})")
            put("difference in mean RMSSE, blocks beyond short and year", d.mean(), data=f, simulated=f"{k} {s:g}", arm="A + short + year + blocks")
    R = [r for r in load(args.main) if r["freq"] == "hourly" and r["kind"] == "none"]
    print("\nHourly, no interaction: share of day-by-week found by the nulls at 5%, by cross terms in the defaults")
    for x in ("raw", "onestep"):
        for null in ("spectrum", "weeks"):
            for has in (False, True):
                v = [r[x][null][1] <= 0.05 for r in R if (r["cross"] > 0) == has]
                print(f"  {x}, {null}, cross terms {has}: {np.mean(v):.3f} of {len(v)}")
                put("rejection rate of day-by-week at 5%", np.mean(v), data="hourly", input=x, null=null, defaults_have_cross_terms=has)
    print("\nRefitted at the origin and held clocks: mean RMSSE, mean absolute difference")
    for f in SETUP:
        X = np.array([x for r in load(args.pilot) if r["freq"] == f for x in r["refit"]])
        for i, name in ((0, "A"), (2, "all blocks")):
            print(f"  {f}, {name}: {X[:, i].mean():.4f} {X[:, i + 1].mean():.4f} {np.abs(X[:, i] - X[:, i + 1]).mean():.4f}, {len(X)} origins")
            put("mean RMSSE, refitted at the origin", X[:, i].mean(), data=f, arm=name)
            put("mean RMSSE, clocks held", X[:, i + 1].mean(), data=f, arm=name)
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
