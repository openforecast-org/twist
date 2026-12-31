# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The hidden layer of the package (twist/hidden.py, TwistTS(hidden="clocks")) against the prototype's arm "Square 3
average" (mixing_layer.py, layer_rules.py), on the same data, origins, windows and random seeds as simulate_rules.py:
electricity exploration data, 11 series at 11 origins, 48 hours; 88 simulated hourly series, 12 origins. Fixed before
the run: the package with its defaults and harmonics=["auto", "auto", 0] for (day, week, year); the prototype as recorded,
4 times the default limits on training steps in layer 1 and 200 steps for the nodes (also the limit of the package).

What differs by design: the package trains the four starts together and at three nodes from the beginning (two starts at
eigenvectors, two at random directions); the prototype grows one, two, three nodes. Simulated series: the clocks,
alpha and nodes stay those of the first window, and the head and the level are solved again on every window, by the same
code (mixing_layer.Windows) for both; its first window is checked against TwistTS.predict.
Arms: Basic; package average; package best (the start with the lowest objective alone); prototype average, prototype best.
--idle: electricity, last origin only: the package against itself with the yearly clock kept in the fit of layer 1, where it
has no harmonics, and used as that fit leaves it (an untrained start: k = 1/2 at an arbitrary shift; and its periods
enter the first smoothing).

Usage: python package_layer.py --workers W [--data hourly,electricity] [--pilot N] [--idle]
Writes package.jsonl to $CLAIMSET_RUN_DIR (or ./output) and a summary to $CLAIMSET_RESULTS.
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
import simulate_rules as sr
import numpy as np

import layer_rules as lr
import mixing_layer as ml
import second_layer as sl
from dgp import ORIGINS, SETUP, STEP, simulate

SEED, H = 20270101, 48


def package(t, y, n, seed, idle=False):
    """(fitted model, CPU seconds of the fit, of them layer 1)."""
    from twist import TwistTS
    m, seconds, kept = TwistTS(periods=SETUP["hourly"]["lags"], harmonics=["auto", "auto", 0], hidden="clocks", seed=seed), [], TwistTS._fit_cycles

    def timed(self, *args):
        tic = time.process_time()
        try:
            return kept(self, *args)
        finally:
            seconds.append(time.process_time() - tic)
    if idle:
        def every_clock(N):
            import copy
            first = copy.copy(m)
            first.hidden, first.hidden_ = None, None
            first._set_terms(first.fixed_terms)
            return first, list(range(len(m.periods)))
        m._layer_one = every_clock
    TwistTS._fit_cycles = timed
    try:
        tic = time.process_time()
        m.fit(t[:n], y[:n])
        return m, time.process_time() - tic, sum(seconds)
    finally:
        TwistTS._fit_cycles = kept


def one_by_one(m, t, y, n):
    """CPU seconds of the starts trained together and one after another, and the largest relative difference of the
    objectives."""
    from twist.hidden import HiddenLayer, NodeTraining
    layer = m.hidden_
    p = NodeTraining(t[:n], y[:n], m._waves(t[:n]).T, HiddenLayer.inputs(m.phases(t[:n]), layer.signals), layer.activation, m.ridge,
                     m.level_["alpha"], m.trend)
    V = p.starts(m.hidden_starts, m.hidden, m.seed)
    tic = time.process_time()
    a = p.train(V)["f"]
    toc = time.process_time()
    b = np.array([p.train(v[None])["f"][0] for v in V])
    return toc - tic, time.process_time() - toc, float(np.abs(a / b - 1).max())


def windows_of_package(m, t, y, windows):
    """{arm: forecasts (windows x H)}."""
    g = m.phases(t)
    W, nodes = m._waves(t).T, m.hidden_.nodes(g)
    K = len(W) // 2
    pairs = np.stack([W[:K], W[K:]], 1).reshape(2 * K, -1)
    fc = [ml.Windows(m.level_["alpha"], y, np.vstack([pairs, z]), windows, H).forecast(np.arange(2 * K + len(z)), (), len(z)) for z in nodes]
    return {"package average": np.mean(fc, axis=0), "package best": fc[int(np.argmin(m.diagnostics_["hidden"]["objective"]))]}


def study(y, t, n, base, windows, seed, scale, truth):
    """One record. base: the model of layer 1 of the prototype."""
    b, cpu, _ = new.default_fit(base, t[:n], y[:n], sr.TIMES)
    x = sl.Series(y, t, n, SETUP["hourly"]["lags"], b.get_params())
    r, S = lr.Rule(x, "hourly", lr.FIXED["hourly"], sl.MOST_STEPS * sr.TIMES), 3
    r.grow(S, seed)
    fc = r.forecasts(windows, H, [S], False)[0]
    fc = {"prototype average": fc[f"Square {S} average"], "prototype best": fc[f"Square {S}"]}
    m, whole, first = package(t, y, n, base.seed)
    fc.update(windows_of_package(m, t, y, windows))
    fc["Basic"] = ml.Windows(x.alpha, y, x.rows(x.waves(x.start, x.terms)), windows, H).forecast(np.arange(2 * len(x.terms)))
    together, alone, apart = one_by_one(m, t, y, n)
    p, q, d, own = b.get_params(), m.get_params(), m.diagnostics_["hidden"], m.hidden_.own
    same = p["N"].tolist() == q["N"][:own, :2].tolist()
    return {"test": {a: [float(np.sqrt(np.mean((truth(i) - f) ** 2)) / scale) for i, f in enumerate(v)] for a, v in fc.items()},
            "cpu": {"prototype": cpu + r.cpu[f"Square {S}"], "prototype layer 1": cpu, "package": whole, "package layer 1": first,
                    "starts together": together, "starts one by one": alone},
            "objective": {"prototype": [v["f"] for v in r.runs[S]], "package": d["objective"]},
            "steps": d["steps"], "stop": d["stop"], "together less one by one": apart,
            "same terms in layer 1": same, "alpha": [x.alpha, m.level_["alpha"]],
            "log k less prototype": float(np.abs(np.log(p["k"] / q["k"][:2])).max()) if same else None,
            "windows less predict": float(np.abs(m.predict(t[n:n + H]) - fc["package average"][0]).max() / scale)}


def one(job):
    import torch
    torch.set_num_threads(1)
    data, *rest = job
    if data == "hourly":
        from twist import TwistTS
        cell, rep = rest
        s = SETUP["hourly"]
        key = [SEED, list(SETUP).index("hourly"), sr.cells("hourly").index(cell), rep]
        y, _, n = simulate("hourly", *cell, key)
        d = s["per_day"]
        test = [(j * STEP * d, n + j * STEP * d) for j in range(ORIGINS)]
        rec = study(y, np.arange(len(y), dtype=float), n, TwistTS(periods=s["lags"][:-1], seed=1), test, key,
                    np.sqrt(np.mean(np.diff(y[:n]) ** 2)), lambda i: y[test[i][1]:test[i][1] + H])
        return {"data": data, "cell": list(cell), **rec}
    import interaction_diagnostic as idg
    from common import scale, time_index
    series, label, _, times, y, future = rest[:6]
    n, t = len(y), time_index(times, "hourly")
    y, t = np.r_[y, np.zeros(H)], np.r_[t, t[-1] + np.arange(1, H + 1)]
    base = idg.model("hourly", "A")
    if data == "electricity":
        rec = study(y, t, n, base, [(0, n)], [1, n], scale(y[:n]), lambda i: future)
    else:
        rec = {"test": {}, "cpu": {}}
        fc = {}
        for name, idle in (("package average", False), ("year as layer 1 leaves it", True)):
            m, rec["cpu"][name], _ = package(t, y, n, base.seed, idle)
            fc[name] = m.predict(t[n:])
            rec["test"][name] = [float(np.sqrt(np.mean((future - fc[name]) ** 2)) / scale(y[:n]))]
            rec[f"k, {name}"], rec[f"terms, {name}"] = m.get_params()["k"].tolist(), m.hidden_.own
        a, b = fc.values()
        rec["difference of forecasts"] = float(np.sqrt(np.mean((a - b) ** 2)) / scale(y[:n]))
    return {"data": data, "series": series, "origin": label, **rec}


def safe(job):
    while old.others_busy() > old.OTHERS + 2:
        time.sleep(15)
    try:
        return one(job)
    except Exception as error:              # a failure is a result: recorded and reported
        return {"data": job[0], "job": [str(v) for v in job[1:3]], "failed": repr(error)}


def error_of_mean(recs, v):
    """Standard error: over the origins of the electricity data, over the simulated series."""
    if recs[0]["data"] != "hourly":
        by = {}
        for r, d in zip(recs, v):
            by.setdefault(r["origin"], []).append(d)
        v = [np.mean(d) for d in by.values()]
    return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def summary(recs):
    out = []

    def put(variable, value, **cond):
        out.append({"variable": variable, "value": float(value), "conditions": cond})
    for data in dict.fromkeys(r["data"] for r in recs):
        mine = [r for r in recs if r["data"] == data]
        arms = {a: np.array([np.mean(r["test"][a]) for r in mine]) for a in mine[0]["test"]}
        for a, v in arms.items():
            put("mean RMSSE", v.mean(), data=data, arm=a, fits=len(v))
            put("median RMSSE", np.median(v), data=data, arm=a, fits=len(v))
        for a, b in (("package average", "prototype average"), ("package best", "prototype best"), ("package average", "package best"),
                     ("package average", "Basic"), ("year as layer 1 leaves it", "package average")):
            if a in arms and b in arms:
                put("difference of mean RMSSE", np.mean(arms[a] - arms[b]), data=data, arm=a, less=b)
                put("standard error of the difference", error_of_mean(mine, arms[a] - arms[b]), data=data, arm=a, less=b)
        for a in mine[0]["cpu"]:
            put("mean CPU seconds", np.mean([r["cpu"][a] for r in mine]), data=data, arm=a)
        if "steps" in mine[0]:
            for k in ("prototype", "package"):
                put("mean objective of a start, share of the lowest of all", np.mean([np.mean(r["objective"][k]) / min(min(v) for v in r["objective"].values()) for r in mine]), data=data, arm=k)
                put("mean of the lowest objective, share of the lowest of all", np.mean([min(r["objective"][k]) / min(min(v) for v in r["objective"].values()) for r in mine]), data=data, arm=k)
            put("mean steps of a start", np.mean([r["steps"] for r in mine]), data=data)
            put("share of starts stopped by the limit", np.mean([[s == "limit" for s in r["stop"]] for r in mine]), data=data)
            put("largest relative difference of an objective, starts together and one by one", max(r["together less one by one"] for r in mine), data=data)
            put("share of fits with the same terms in layer 1", np.mean([r["same terms in layer 1"] for r in mine]), data=data)
            put("largest difference of log k in layer 1", max(r["log k less prototype"] or 0 for r in mine), data=data)
            put("largest difference of the forecasts of the window solver and of predict, scaled", max(r["windows less predict"] for r in mine), data=data)
        else:
            put("mean difference of the forecasts, scaled", np.mean([r["difference of forecasts"] for r in mine]), data=data)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--data", default="hourly,electricity")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--idle", action="store_true")
    args = ap.parse_args()
    jobs = []
    if args.idle:
        real = sr.electricity_jobs()
        last = max(j[2] for j in real)
        jobs = [("idle", *j[1:]) for j in real if j[2] == last]
    else:
        for data in args.data.split(","):
            mine = sr.electricity_jobs() if data == "electricity" else [("hourly", c, 0) for c in sr.cells("hourly")]
            jobs += mine[:args.pilot or None]
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", new.ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    tic, recs = time.time(), []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "package.jsonl", "w") as out:
        for r in pool.imap_unordered(safe, jobs):
            recs.append(r)
            out.write(json.dumps(r) + "\n")
            out.flush()
    good = [r for r in recs if "failed" not in r]
    print({r["failed"] for r in recs if "failed" in r}, len(good), "good of", len(recs), round(time.time() - tic), "s")
    results = summary(good) + [{"variable": "fits failed", "value": len(recs) - len(good), "conditions": {}},
                               {"variable": "wall-clock seconds", "value": round(time.time() - tic), "conditions": {}}]
    for r in results:
        print(r["variable"], r["conditions"], f"{r['value']:.4g}")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
