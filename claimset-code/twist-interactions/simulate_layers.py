# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Simulation: does a second layer of warps forecast better than cross terms? Arms (see second_layer.py):

  A         defaults of TwistTS                     AY       A and two harmonics of the year
  Fa        A and all products of the clocks        FaY      Fa and the harmonics of the year
  W2        AY and two nodes per pair of cycles (sum, difference), a shape per node; layer 1 held
  W2 k=1    the same nodes, not warped: the lowest cross terms and their harmonics
  W2j       W2, then all shapes and shifts of both layers trained together
  W2s, W2sj as W2 and W2j, with a shape and a location per node
  auto      W2 and nodes added by the growth rule; "auto k=1": its nodes, not warped
  autoj     auto, then all shapes and shifts of both layers trained together
  autos     auto with a shape and a location per node (daily only: it costs as much as auto and was no different
            in the pilot)
  grow0     the growth rule with all shapes of the second layer 1 throughout: cross terms, chosen one by one
  Fa6Y      hourly: FaY with harmonics 1 to 6 of the day in the products (the order of the simulated curves)
  K         AY with season-dependent shapes of the short clocks, trained with their shifts
  W2 k=1 j, grow0j   (only with --limits) W2 k=1 and grow0, then the shapes and shifts of layer 1 trained: the controls
            of W2j and autoj
  C         package fit with a yearly clock, its harmonics and forced cross terms (the first cells of --with-c)
All arms: shapes, terms and alpha from the training sample; at every test origin the weights and the level are solved
again on a window of the same length.

Usage: python simulate_layers.py --reps-hourly R --reps-daily R --workers W [--seed S] [--pilot N] [--with-c N]
       [--limits 1,4,16] multiples of every limit on training steps (50 of second_layer.py and of the search of the
       package, 200 of its L-BFGS), all of them on every series, for the arms STEP_ARMS; one line per series and limit
Writes layers.jsonl (one line per series) to $CLAIMSET_RUN_DIR (or ./output) and a summary to $CLAIMSET_RESULTS.
"""
import argparse
import itertools
import json
import multiprocessing
import os
import time
from math import gcd
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import numpy as np
import second_layer as sl
from dgp import ORIGINS, SETUP, STEP, TRAPS, simulate

ROOT = Path(__file__).resolve().parents[2]
SIZES, PHIS, NOISES = (0.015, 0.06, 0.2), (0.0, 0.9), (0.02, 0.2)
KINDS = {"hourly": ("day-year", "day-week", "week-year", "node", "shape", "amp"), "daily": ("week-year", "node", "shape", "amp")}
PAIRS = {"hourly": ((0, 2, 4), (0, 1, 4), (1, 2, 3)), "daily": ((0, 1, 3),)}         # clocks, harmonics of a node
STEP_ARMS = ("W2", "W2j", "W2 k=1 j", "auto", "autoj", "grow0", "grow0j")
STEPS = sl.MOST_STEPS
STARTS = 3                                  # random starts of the second layer, next to all shapes 1


def cells(freq):
    what = [(k, s) for k in KINDS[freq] for s in SIZES] + [("none", 0.0)] + [(k, 0.0) for k in TRAPS]
    return [(k, s, p, v) for k, s in what for p in PHIS for v in NOISES]


def node(freq, a, b, na, nb, H):
    """Harmonics of a node up to H, below half the samples per cycle of the first clock."""
    limit = SETUP[freq]["lags"][a]
    return (a, b, na, nb, max(m for m in range(1, H + 1) if 2 * m * na < limit))


def candidates(freq):
    def of(nodes):
        out = []
        for a, b, H in PAIRS[freq]:
            top = max(x[2] for x in nodes if x[:2] == (a, b)) + 2
            out += [node(freq, a, b, na, nb, H) for na in range(1, top + 1) for nb in (1, -1, 2, -2)
                    if gcd(na, nb) == 1 and 2 * na < SETUP[freq]["lags"][a]]
        return out
    return of


def names(kind, idx, two=True):
    return [(kind, i, j) for i in idx for j in ((0, 1) if two else (0,))]


def fa_rows(x, freq, orders):
    """The blocks of arm Fa: products of sines and centred cosines."""
    z, out = x.clocks(x.start), []
    D = []
    for c, h in enumerate(orders):
        P = [sl.powers(z[c], m) for m in h]
        D.append(np.array([p.imag for p in P] + [p.real - np.tanh(x.start.s[c] / 2) ** m for p, m in zip(P, h)]))
    four = [(len(orders[i]), len(orders[j])) for i, j in old.BLOCKS[freq].values()]
    for i, j in old.BLOCKS[freq].values():
        out.append((D[i][:, None, :] * D[j][None, :, :]).reshape(-1, D[0].shape[1]))
    return np.vstack(out), four


def agreement(runs, plain):
    """Of the random starts: share that reaches the best objective (within 1% of the gain over shapes 1), and
    the largest difference of a shape number among those."""
    best = min(r["f"] for r in runs)
    gain = max(plain - best, 1e-12)
    S = [r["th"].S for r in runs if r["f"] - best <= 0.01 * gain]
    far = max(np.abs(a - b).max() for a in S for b in S)
    return {"same": (len(S) - 1) / max(len(runs) - 1, 1), "far": float(far), "gain": float(gain / plain)}


def default_fit(model, t, y, times=1):
    """Arm A with its limits on training steps multiplied: (model, CPU seconds, {limit: [runs stopped by it, runs]})."""
    import torch
    import twist.search as search
    solver, polish, stops = search.least_squares, torch.optim.LBFGS, {"search": [0, 0], "polish": [0, 0]}

    def longer(*args, max_nfev, **kw):
        fit = solver(*args, max_nfev=max_nfev * times, **kw)
        stops["search"][0] += fit.status == 0
        stops["search"][1] += 1
        return fit

    class Polish(polish):
        def step(self, closure):
            out, group = super().step(closure), self.param_groups[0]
            st = self.state[group["params"][0]]
            stops["polish"][0] += st["n_iter"] >= group["max_iter"] or st["func_evals"] >= group["max_eval"]
            stops["polish"][1] += 1
            return out
    model.lbfgs_iter *= times
    search.least_squares, torch.optim.LBFGS = longer, Polish
    try:
        tic = time.process_time()
        model.fit(t, y)
        return model, time.process_time() - tic, {k: [int(v) for v in w] for k, w in stops.items()}
    finally:
        search.least_squares, torch.optim.LBFGS = solver, polish


def fit_arms(x, freq, cv_windows, H, seed, only=None, times=1, before=None):
    """{arm: (layers, terms)} with records. only: names of arms (default all but the controls of --limits). times: the
    limit on training steps, a multiple. before: rec["stages"] of the same series, the same fit A and a lower limit. A
    stage whose inputs did not change and none of whose descents met the lower limit would give the same: it is taken over."""
    sl.MOST_STEPS = STEPS * times
    want = lambda a: a in only if only is not None else not a.endswith("0j") and a != "W2 k=1 j" and (a != "autos" or freq == "daily")
    rng, base, n = np.random.default_rng(seed), x.terms + x.year, x.n
    nodes = [node(freq, a, b, 1, sign, h) for a, b, h in PAIRS[freq] for sign in (1, -1)]
    first = sl.Layers(x.start.phi, x.start.s, nodes)
    arms, rec, cpu, J = {"W2 k=1": first}, {"f": {}, "agree": {}, "cv": {}, "steps": {}, "stops": {}, "slope": {}}, {}, len(nodes)
    rec["f"]["AY"] = x.objective(x.start, base)
    plain = rec["f"]["W2 k=1"] = x.objective(first, base)
    layer1 = names("phi", range(x.C), False) + names("s", range(x.C), False)
    stages, same = {}, set()

    def stage(name, run, *needs):
        """run(), timed, with the count of descents that the limit stopped."""
        if before is not None and name in before and not before[name][2][0] and same.issuperset(needs):
            stages[name] = before[name]
            same.add(name)
        else:
            sl.STOPS.clear()
            tic = time.process_time()
            out = run()
            stages[name] = (out, time.process_time() - tic, [sl.STOPS.count("limit"), len(sl.STOPS)])
        out, cpu[name], rec["stops"][name] = stages[name]
        return out

    def cv(th):
        W = x.columns(th, base)
        fc = sl.Windows(x.alpha, x.y, W, cv_windows, H).forecast(np.arange(len(W)))
        return float(np.mean([(x.y[o:o + H] - f) ** 2 for (_, o), f in zip(cv_windows, fc)]))

    def keep(arm, th, free):
        arms[arm], rec["f"][arm] = th, x.objective(th, base)
        if only is not None:
            rec["slope"][arm] = sl.Training(x, base, th, free).slope(th)
    for arm, two in (("W2", False), ("W2s", True)):
        if only is not None and arm not in only:
            continue
        S = (names("S", range(J), two))
        starts = [first]
        for _ in range(STARTS):
            q, a = rng.uniform(0.3, 1.5, J), rng.uniform(0, 2 * np.pi, J)
            starts.append(sl.Layers(first.phi, first.s, nodes, np.stack([q * np.cos(a), q * np.sin(a)]).T if two
                                    else np.stack([q * np.sign(np.cos(a)), 0 * q]).T))
        best, runs = stage(arm, lambda: x.train(starts, base, S))
        keep(arm, best["th"], S)
        rec["agree"][arm], rec["steps"][arm] = agreement(runs, plain), [r["steps"] for r in runs]
        if want(arm + "j"):
            joint, starts = S + layer1, [best["th"]]
            if not two:                     # the location of a node follows from the shifts: another yearly shift
                moved = first.copy()
                moved.phi[-1] += 0.25
                starts.append(moved)
            both, runs = stage(arm + "j", lambda: x.train(starts, base, joint), arm)
            keep(arm + "j", both["th"], joint)
            rec["steps"][arm + "j"] = [r["steps"] for r in runs]
            rec["agree"][arm + "j"] = agreement(runs, plain)
        auto = "auto" + ("s" if two else "")
        if want(auto):
            path, errors = stage(auto, lambda: x.grow(best["th"], base, lambda j: names("S", [j], two), candidates(freq), cv), arm)
            th = path[int(np.argmin(errors))]
            keep(auto, th, names("S", range(len(th.nodes)), two))
            arms[auto + " k=1"], rec["cv"][auto] = sl.Layers(th.phi, th.s, th.nodes), errors
            rec.setdefault("nodes", {})[auto] = [list(map(int, v[:4])) for v in th.nodes[J:]]
            if auto == "auto" and want("autoj"):
                free = names("S", range(len(th.nodes)), False) + layer1
                both, runs = stage("autoj", lambda: x.train([th], base, free), "auto")
                keep("autoj", both["th"], free)
                rec["steps"]["autoj"] = [runs[0]["steps"]]
    if want("W2 k=1 j"):
        both, runs = stage("W2 k=1 j", lambda: x.train([first], base, layer1))
        keep("W2 k=1 j", both["th"], layer1)
        rec["steps"]["W2 k=1 j"] = [runs[0]["steps"]]
    if want("grow0"):
        path, errors = stage("grow0", lambda: x.grow(first, base, lambda j: [], candidates(freq), cv))
        th = path[int(np.argmin(errors))]
        keep("grow0", th, [])
        rec["cv"]["grow0"] = errors
        rec["nodes"] = {**rec.get("nodes", {}), "grow0": [list(map(int, v[:4])) for v in th.nodes[J:]]}
        if want("grow0j"):
            both, runs = stage("grow0j", lambda: x.train([th], base, layer1), "grow0")
            keep("grow0j", both["th"], layer1)
            rec["steps"]["grow0j"] = [runs[0]["steps"]]
    if want("K"):
        short = range(x.C - 1)
        mod = {(i, b): np.zeros(2) for i in short for b in range(i + 1, x.C)}
        free = names("phi", short, False) + names("s", short, False) + [("mod", i, (b, j)) for i, b in mod for j in (0, 1)]
        starts = [sl.Layers(x.start.phi, x.start.s, mod=mod)]
        for q in range(4):                  # half a cycle: the other half is the same function with 1 / k
            starts.append(sl.Layers(np.r_[np.full(x.C - 1, q / 8), 0.0], np.zeros(x.C), mod=mod))
        best, runs = stage("K", lambda: x.train(starts, base, free))
        arms["K"], rec["f"]["K"] = best["th"], best["f"]
        rec["K"] = {"mod": {f"{i}{b}": v.tolist() for (i, b), v in best["th"].mod.items()}, "k": np.exp(best["th"].s[:-1]).tolist(),
                    "starts at the best": float(np.mean([r["f"] - best["f"] <= 0.01 * max(rec["f"]["AY"] - best["f"], 1e-12) for r in runs]))}
    rec["S"] = {a: np.round(arms[a].S, 4).tolist() for a in ("W2", "W2s", "W2j", "auto", "autoj") if a in arms}
    return arms, rec, cpu, stages


def forecasts(x, freq, arms, windows, H):
    """{arm: forecasts (windows x H)}, {arm: (head columns, trained shapes and shifts beyond A)}."""
    base, own = x.columns(x.start, x.terms + x.year), 2 * len(x.terms)
    F, four = fa_rows(x, freq, old.ORDERS[freq])
    wide = freq == "hourly"
    F6, four6 = fa_rows(x, freq, ((1, 2, 3, 4, 5, 6), *old.ORDERS[freq][1:])) if wide else (F[:0], [])
    W, use, top = [base, F, F6], {}, len(base) + len(F) + len(F6)
    plain = np.arange(len(base))
    use["A"], use["AY"] = plain[:own], plain
    fa, fa6 = np.arange(len(base), len(base) + len(F)), np.arange(len(base) + len(F), top)
    for a, th in arms.items():
        moves = a.endswith("j") or a == "K"
        cols = x.columns(th, x.terms + x.year) if moves else sl.Series.rows(x.waves(th, []))
        W.append(cols)
        use[a] = np.r_[plain if not moves else np.zeros(0, int), np.arange(top, top + len(cols))].astype(int)
        top += len(cols)
    solver = sl.Windows(x.alpha, x.y, np.vstack(W), windows, H)
    out = {a: solver.forecast(u) for a, u in use.items()}
    out["Fa"], out["FaY"] = (solver.forecast(np.r_[u, fa], four) for u in (plain[:own], plain))
    size, C = {a: [len(u), 0] for a, u in use.items()}, x.C
    size["Fa"], size["FaY"] = [own + len(fa), 0], [len(base) + len(fa), 0]
    if wide:
        out["Fa6Y"], size["Fa6Y"] = solver.forecast(np.r_[plain, fa6], four6), [len(base) + len(fa6), 0]
    for a, th in arms.items():
        flat = "k=1" in a or "grow0" in a                # joint training adds shape and shift of the yearly clock
        size[a][1] = 2 * len(th.mod) if a == "K" else (0 if flat else len(th.nodes) * (2 if "s" in a else 1)) + (2 if a.endswith("j") else 0)
    return out, size


def package_c(y, t, n, freq):
    """Arm C: the package trains all clocks with the forced cross terms of every pair."""
    from twist import TwistTS
    lags, orders, C = SETUP[freq]["lags"], old.ORDERS[freq], len(SETUP[freq]["lags"])
    cross = [{i: a, j: s * b} for i, j in old.BLOCKS[freq].values() for a in orders[i] for b in orders[j] for s in (1, -1)]
    return TwistTS(periods=lags, harmonics=["auto"] * (C - 1) + [2], cross_terms=cross, seed=1).fit(t[:n], y[:n])


def one(job, with_c=False, limits=(1,)):
    freq, (kind, size, phi, noise), rep, seed = job
    import torch
    from twist import TwistTS
    torch.set_num_threads(1)
    s = SETUP[freq]
    key = [seed, list(SETUP).index(freq), cells(freq).index((kind, size, phi, noise)), rep]
    y, target, n = simulate(freq, kind, size, phi, noise, key)
    H, d, t = s["H"], s["per_day"], np.arange(len(y), dtype=float)
    scale = np.sqrt(np.mean(np.diff(y[:n]) ** 2))
    head = {"freq": freq, "kind": kind, "size": size, "phi": phi, "noise": noise, "rep": rep, "truth": target.truth}
    count, gap = old.CV[freq]
    cv = [(0, n - H - j * gap * d) for j in range(count)]
    test, out, m, stages = [(j * STEP * d, n + j * STEP * d) for j in range(ORIGINS)], [], None, None
    for times in limits:
        rec = dict(head) if limits == (1,) else {**head, "limit": times}
        if m is None or stops["search"][0] or stops["polish"][0]:           # else a higher limit gives the same A
            m, seconds, stops = default_fit(TwistTS(periods=s["lags"][:-1], seed=1), t[:n], y[:n], times)
            stages = None
        cpu = {"A": seconds}
        x = sl.Series(y, t, n, s["lags"], m.get_params())
        arms, more, extra, stages = fit_arms(x, freq, cv, H, key, None if limits == (1,) else STEP_ARMS, times, stages)
        rec.update(more, alpha=x.alpha)
        rec["stops"].update({"A " + k: v for k, v in stops.items()})
        cpu.update(extra)
        tic = time.process_time()
        fc, rec["columns"] = forecasts(x, freq, arms, test, H)
        cpu["all test solves"] = time.process_time() - tic
        if with_c:
            tic = time.process_time()
            c = package_c(y, t, n, freq)
            cpu["C"] = time.process_time() - tic
            xc = sl.Series(y, t, n, s["lags"], c.get_params(), year=0)
            W = xc.columns(xc.start, xc.terms)
            fc["C"], rec["columns"]["C"] = sl.Windows(xc.alpha, y, W, test, H).forecast(np.arange(len(W))), [len(W), 2]
        rec["test"] = {a: [round(float(np.sqrt(np.mean((y[o:o + H] - f) ** 2)) / scale), 5) for (_, o), f in zip(test, v)] for a, v in fc.items()}
        rec["signal"] = {a: float(np.mean([np.mean((target(o) - f) ** 2) for (_, o), f in zip(test, v)]) / scale ** 2) for a, v in fc.items()}
        rec["cpu"] = {k: round(v, 3) for k, v in cpu.items()}
        out.append(rec)
    return out


def safe(job):
    *job, with_c, limits = job
    while old.others_busy() > old.OTHERS:
        time.sleep(15)
    try:
        return one(job, with_c, limits)
    except Exception as error:              # a failure is a result: recorded and reported
        return [{"freq": job[0], "kind": job[1][0], "size": job[1][1], "phi": job[1][2], "noise": job[1][3], "rep": job[2], "failed": repr(error)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-hourly", type=int, default=1)
    ap.add_argument("--reps-daily", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pilot", type=int, default=0, help="only this many random series per frequency")
    ap.add_argument("--with-c", type=int, default=0, help="arm C on this many random hourly series and 20 times as many daily ones")
    ap.add_argument("--limits", type=lambda v: tuple(map(int, v.split(","))), default=(1,), help="ascending multiples of the step limits")
    args = ap.parse_args()
    rng, jobs = np.random.default_rng(1), []
    for f, reps in (("hourly", args.reps_hourly), ("daily", args.reps_daily)):
        mine = [(f, c, r, args.seed) for c in cells(f) for r in range(reps)]
        mine = [mine[i] for i in rng.permutation(len(mine))][:args.pilot or None]
        jobs += [(*j, i < args.with_c * (20 if f == "daily" else 1), args.limits) for i, j in enumerate(mine)]
    jobs = sorted(jobs, key=lambda j: not j[-2])        # the long ones first
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    tic, recs = time.time(), []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "layers.jsonl", "w") as out:
        for i, new in enumerate(pool.imap_unordered(safe, jobs), 1):
            recs += new
            out.writelines(json.dumps(rec) + "\n" for rec in new)
            out.flush()
            if i % 50 == 0:
                print(i, "of", len(jobs), round(time.time() - tic), "s", flush=True)
    good = [r for r in recs if "failed" not in r]
    results = [{"variable": v, "value": k, "conditions": {"data": "all"}} for v, k in
               (("series fitted", len(good)), ("series failed", len(recs) - len(good)), ("wall-clock seconds", round(time.time() - tic)))]
    for f in SETUP:
        for times in args.limits:
            mine = [r for r in good if r["freq"] == f and r.get("limit", 1) == times]
            for a in sorted({a for r in mine for a in r["cpu"]}):
                results.append({"variable": "median CPU seconds", "value": float(np.median([r["cpu"][a] for r in mine if a in r["cpu"]])),
                                "conditions": {"data": f, "arm": a, "limit": times}})
            for a in sorted({a for r in mine for a in r["test"]}):
                both = [r for r in mine if a in r["test"]]
                results.append({"variable": "mean RMSSE", "value": float(np.mean([r["test"][a] for r in both])),
                                "conditions": {"data": f, "arm": a, "series": len(both), "limit": times}})
    for r in results:
        print(r["variable"], r["conditions"], round(r["value"], 4))
    print({r["failed"] for r in recs if "failed" in r})
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
