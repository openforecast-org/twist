# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Simulation: screening measures and forecast errors for blocks of cross terms of TwistTS.

Per series: the defaults of TwistTS (arm A) are fitted once on the training sample. Its warps, terms and alpha are
held; for every subset of the candidate blocks the weights (ridge) and the level are solved again on any window
(arm Fa of rank_one_prototype.py; the yearly clock is not warped). The same solve gives
  test   12 origins, 31 days apart, from the end of the training sample on, on the last 3 (daily 5) years
  cv     origins inside the training sample, on the data from its start to the origin
Strengths, nulls and the information criterion use the training sample only. The machinery of the strengths and
nulls is that of experiments/electricity/shtick_screening.py.

Usage: python simulate.py --reps-hourly R --reps-daily R --workers W [--only-check]
Writes series.jsonl (one line per series) to $CLAIMSET_RUN_DIR (or ./output) and a summary to $CLAIMSET_RESULTS.
"""
import argparse
import itertools
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "electricity"))
sys.path.insert(0, str(ROOT))
import rank_one_prototype as r1     # first: it pins the numerical libraries to one thread
import numpy as np
import shtick_screening as ss

from dgp import ORIGINS, SETUP, STEP, TRAPS, simulate

SIZES = (0.001, 0.004, 0.015, 0.06, 0.2)
PHIS, NOISES = (0.0, 0.5, 0.9), (0.02, 0.2)
KINDS = {"hourly": ("day-year", "day-week", "week-year"), "daily": ("week-year",)}
BLOCKS = {"hourly": {"day-year": (0, 2), "day-week": (0, 1), "week-year": (1, 2)}, "daily": {"week-year": (0, 1)}}
NAMES = {"day-year": "day:year", "day-week": "day:week", "week-year": "week:year"}
ORDERS = {"hourly": ((1, 2, 3, 4), (1, 2, 3), (1, 2)), "daily": ((1, 2, 3), (1, 2))}
CV = {"hourly": (12, 31), "daily": (26, 14)}            # origins, days between them
DRAWS = 199
NONE_TIMES = 3                                          # replications of the cells without interaction, times this
OTHERS = 8                                              # wait while other jobs of the machine use more cores


def subsets(freq):
    b = list(BLOCKS[freq])
    return [c for r in range(len(b) + 1) for c in itertools.combinations(b, r)]


def cells(freq):
    """(kind, size, phi, noise)."""
    what = [(k, s) for k in KINDS[freq] for s in SIZES] + [("none", 0.0)] + [(k, 0.0) for k in TRAPS]
    return [(k, s, p, v) for k, s in what for p in PHIS for v in NOISES]


class Solver:
    """All columns of one fit at held clocks; weights and forecasts of any subset of blocks on any window."""

    def __init__(self, m, freq, N):
        p, t = m.get_params(), np.arange(N, dtype=float)
        used = (np.asarray(p["N"]) != 0).any(0)
        lags, orders = SETUP[freq]["lags"], ORDERS[freq]
        waves = []
        for i, (lag, h) in enumerate(zip(lags, orders)):
            k, t0 = (p["k"][i], p["t0"][i]) if i < len(p["m"]) and used[i] else (1.0, 0.0)
            waves.append(r1.clock_waves(lag, k, t0, h, t))
        base = r1.base_waves(m, t)
        self.alpha, self.H = float(m.level_["alpha"]), SETUP[freq]["H"]
        K, cols, self.where, at = base.shape[1] // 2, [base], {}, base.shape[1]
        self.pairs = [np.tile(np.arange(K), 2)]          # columns with a common weight in the ridge
        self.base, top = np.arange(at), K
        for b, (i, j) in BLOCKS[freq].items():
            I, J = len(orders[i]), len(orders[j])
            cols.append(r1.products(waves[i], waves[j]))
            self.where[b] = np.arange(at, at + 4 * I * J)
            self.pairs.append(top + np.add.outer(np.tile(np.arange(I), 2) * J, np.tile(np.arange(J), 2)).ravel())
            at, top = at + 4 * I * J, top + I * J
        self.W, self.pairs, self.t = np.column_stack(cols), np.concatenate(self.pairs), t

    def window(self, y, lo, o, sets):
        """Forecasts of y[o : o + H] from y[lo : o] for every subset, with the errors, weights and moments."""
        from twist.level import ses_smoother
        Z = np.column_stack([y[lo:o], self.W[lo:o]])
        E = r1.one_step(self.alpha, Z)
        G = E.T @ E / len(E)
        size = np.diag(G)[1:]
        # the ridge of rank_one_prototype.Problem: sums of a sine and cosine, means over the four products
        n_in = np.bincount(self.pairs)
        v = np.bincount(self.pairs, size) * np.where(n_in == 4, 0.5, 1.0)
        v = v[self.pairs]
        smoother = ses_smoother(self.t[lo:o], self.alpha, "theta")
        last, slope = smoother(Z)[-1], smoother.slope(Z)
        h, ahead = np.arange(1, self.H + 1), self.W[o:o + self.H]
        out = []
        for s in sets:
            use = np.concatenate([self.base, *(self.where[b] for b in s)])
            A = G[np.ix_(use + 1, use + 1)] + r1.RIDGE * np.diag(v[use])
            c = np.linalg.solve(A, G[use + 1, 0])
            z = np.r_[1.0, -c]
            on = np.r_[0, use + 1]
            fc = last[on] @ z + (slope[on] @ z) * h + ahead[:, use] @ c
            out.append((fc, z @ G[np.ix_(on, on)] @ z, on, z))
        return out, E


def screening(x, freq, rng):
    """Strengths, p-values of the ANOVA and of the two surrogate nulls for the candidate blocks."""
    d, blocks = ss.design(len(x), freq), [NAMES[b] for b in BLOCKS[freq]]
    adj, pF = d.terms(x[:, None], blocks)
    x0 = x - x.mean()
    raw = [float(((d.Q[:, d.where[b]].T @ x0) ** 2).sum() / (x0 @ x0)) for b in blocks]
    main, res, left = d.parts(x)
    out = {"adjusted": adj[0].tolist(), "raw": raw, "p F": pF[0].tolist()}
    for name in ("spectrum", "weeks"):
        tic = time.process_time()
        X = d.noise(d.spectrum(left, ss.WIDTH), DRAWS, rng) if name == "spectrum" else ss.by_weeks(res, ss.WEEK[freq], DRAWS, rng)
        v = d.terms(main[:, None] + X, blocks)[0]
        out[name] = ((1 + (v >= adj).sum(0)) / (1 + DRAWS)).tolist()
        out["q " + name] = np.quantile(v, 0.95, axis=0).tolist()
        out["cpu " + name] = time.process_time() - tic
    return out


def one(job, check=False):
    freq, (kind, size, phi, noise), rep, seed = job
    import torch
    from twist import TwistTS
    torch.set_num_threads(1)
    y, target, n = simulate(freq, kind, size, phi, noise, [seed, *key(job)])
    s, sets, cpu = SETUP[freq], subsets(freq), {}
    scale = np.sqrt(np.mean(np.diff(y[:n]) ** 2))
    rec = {"freq": freq, "kind": kind, "size": size, "phi": phi, "noise": noise, "rep": rep, "n": n}
    tic = time.process_time()
    m = TwistTS(periods=s["lags"][:-1], seed=1).fit(np.arange(n, dtype=float), y[:n])
    cpu["A"] = time.process_time() - tic
    tic = time.process_time()
    solver = Solver(m, freq, len(y))
    cpu["columns"] = time.process_time() - tic
    rec["alpha"], rec["terms"], rec["cross"] = solver.alpha, len(solver.base) // 2, int((np.count_nonzero(m.get_params()["N"], axis=1) > 1).sum())
    test, signal = np.zeros((len(sets), ORIGINS)), np.zeros((len(sets), ORIGINS))
    for j in range(ORIGINS):
        o = n + j * STEP * s["per_day"]
        got, E = solver.window(y, o - n, o, sets)
        for i, (fc, mse, on, z) in enumerate(got):
            test[i, j] = np.sqrt(np.mean((y[o:o + s["H"]] - fc) ** 2)) / scale
            signal[i, j] = np.mean((target(o) - fc) ** 2) / scale ** 2
        if j == 0:
            own = m.predict(np.arange(n, n + s["H"], dtype=float))
            rec["repeat"] = float(np.abs(got[0][0] - own).max() / scale)
            rec["predict"] = float(np.sqrt(np.mean((y[o:o + s["H"]] - own) ** 2)) / scale)
            rec["mse"] = [float(g[1]) for g in got]
            e = E[:, got[-1][2]] @ got[-1][3]
            rec["rho"], rec["p"] = float(e[1:] @ e[:-1] / (e @ e)), [len(solver.where[b]) for b in BLOCKS[freq]]
    rec["test"], rec["signal"] = np.round(test, 5).tolist(), [[float(f"{v:.4g}") for v in r] for r in signal]
    tic = time.process_time()
    count, gap = CV[freq]
    cv = np.zeros((len(sets), count))
    for j in range(count):
        o = n - s["H"] - j * gap * s["per_day"]
        for i, g in enumerate(solver.window(y, 0, o, sets)[0]):
            cv[i, j] = np.sqrt(np.mean((y[o:o + s["H"]] - g[0]) ** 2)) / scale
    cpu["cv"], rec["cv"] = time.process_time() - tic, np.round(cv, 5).tolist()
    length = s["days"] // 7 * ss.WEEK[freq]             # whole weeks
    level = m.level_["values"]
    x = {"raw": y[:n][-length:], "onestep": (y[1:n] - level[:n - 1] - m.level_["slope"])[-length:]}
    rng = np.random.default_rng([seed, 1, *key(job)])
    for name, v in x.items():
        rec[name] = screening(v, freq, rng)
        cpu[f"spectrum {name}"], cpu[f"weeks {name}"] = rec[name].pop("cpu spectrum"), rec[name].pop("cpu weeks")
    if rep == 0:
        tic = time.process_time()
        table, strength = ss.observed(x["raw"], freq)
        cpu["shtick"] = time.process_time() - tic
        assert np.allclose(strength[[NAMES[b] for b in BLOCKS[freq]]], rec["raw"]["adjusted"], atol=1e-8)
    if check:                                          # held clocks against a new fit at each origin
        rec["refit"] = []
        for j in (3, 6, 9):
            o = n + j * STEP * s["per_day"]
            fit = TwistTS(periods=s["lags"][:-1], seed=1).fit(np.arange(o - n, o, dtype=float), y[o - n:o])
            fc = [fit.predict(np.arange(o, o + s["H"], dtype=float))]
            full = Solver(fit, freq, len(y)).window(y, o - n, o, sets)[0][-1][0]
            r = [float(np.sqrt(np.mean((y[o:o + s["H"]] - f) ** 2)) / scale) for f in (*fc, full)]
            rec["refit"].append([r[0], float(test[0, j]), r[1], float(test[-1, j])])
    rec["cpu"] = {k: round(v, 3) for k, v in cpu.items()}
    return rec


def others_busy():
    """Cores used by processes of normal priority (this script runs under nice, so it does not count itself)."""
    def read():
        v = np.array(open("/proc/stat").readline().split()[1:9], dtype=float)
        return v[0], v.sum()
    a = read()
    time.sleep(2)
    b = read()
    return (b[0] - a[0]) / (b[1] - a[1]) * os.cpu_count()


def key(job):
    freq, cell, rep, seed = job
    return [list(SETUP).index(freq), cells(freq).index(cell), rep]


def safe(job):
    while others_busy() > OTHERS:
        time.sleep(15)
    try:
        return one(job)
    except Exception as error:                         # a failure is a result: recorded and reported
        freq, (kind, size, phi, noise), rep, _ = job
        return {"freq": freq, "kind": kind, "size": size, "phi": phi, "noise": noise, "rep": rep, "failed": repr(error)}


def check_one(job):
    return one(job, True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-hourly", type=int, default=1)
    ap.add_argument("--reps-daily", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--days-hourly", type=int, default=SETUP["hourly"]["days"], help="training length")
    ap.add_argument("--days-daily", type=int, default=SETUP["daily"]["days"])
    ap.add_argument("--pilot", type=int, default=0, help="only this many cells per frequency, with refits at three origins")
    args = ap.parse_args()
    SETUP["hourly"]["days"], SETUP["daily"]["days"] = args.days_hourly, args.days_daily
    reps = {"hourly": args.reps_hourly, "daily": args.reps_daily}
    jobs = [(f, c, r, args.seed) for f in SETUP for c in cells(f)
            for r in range(reps[f] * (NONE_TIMES if c[0] == "none" else 1))]
    rng = np.random.default_rng(1)
    if args.pilot:
        jobs = [j for f in SETUP for j in rng.permutation(np.array([j for j in jobs if j[0] == f], dtype=object))[:args.pilot].tolist()]
        jobs = [(f, tuple(c), int(r), int(s)) for f, c, r, s in jobs]
    else:
        jobs = [jobs[i] for i in rng.permutation(len(jobs))]
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    tic, failed, cpu = time.time(), 0, {f: [] for f in SETUP}
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "series.jsonl", "w") as out:
        for i, rec in enumerate(pool.imap_unordered(check_one if args.pilot else safe, jobs), 1):
            failed += "failed" in rec
            if "failed" not in rec:
                cpu[rec["freq"]].append(rec["cpu"])
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 200 == 0:
                print(i, "of", len(jobs), round(time.time() - tic), "s", failed, "failed", flush=True)
    results = [{"variable": "series simulated and fitted", "value": len(jobs) - failed, "conditions": {"data": "all"}},
               {"variable": "series failed", "value": failed, "conditions": {"data": "all"}},
               {"variable": "wall-clock time", "value": round(time.time() - tic), "unit": "s", "conditions": {"data": "all"}}]
    for f, c in cpu.items():
        for k in c[0] if c else ():
            results.append({"variable": f"median CPU time per series, {k}", "value": float(np.median([r[k] for r in c if k in r])),
                            "unit": "s", "conditions": {"data": f}})
    print(json.dumps(results))
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
