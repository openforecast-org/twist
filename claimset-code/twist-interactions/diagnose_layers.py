# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Three questions left by simulate_layers.py, on its own series (same seed), so the results are paired with its file.

1. Is the gain of training both layers together due to the warps of the second layer, or to layer 1 being trained
   with the cross terms present? Arms "W2 k=1 j" and "grow0j": the nodes of W2 and of grow0 without warps, the
   shapes and shifts of layer 1 (yearly clock included) trained on the same objective.
2. Are the shapes of the second layer identified when both layers are trained together? Process node only: arm W2sj
   from four starts (W2s, all shapes 1, two random).
3. Does arm K fail on its own process because the search misses the optimum? Process shape only: K from the true
   parameters of the short clock as a further start ("K true start").

Usage: python diagnose_layers.py layers.jsonl[.gz] --reps-hourly R --workers W
"""
import argparse
import gzip
import json
import multiprocessing
import os
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import numpy as np
import second_layer as sl
from dgp import ORIGINS, SETUP, STEP, simulate

SEED = 20261231


def one(r):
    import torch
    from twist import TwistTS
    torch.set_num_threads(1)
    freq, cell = r["freq"], (r["kind"], r["size"], r["phi"], r["noise"])
    s, key = SETUP[freq], [SEED, list(SETUP).index(r["freq"]), new.cells(freq).index(cell), r["rep"]]
    y, target, n = simulate(freq, *cell, key)
    H, d, t = s["H"], s["per_day"], np.arange(len(y), dtype=float)
    m = TwistTS(periods=s["lags"][:-1], seed=1).fit(t[:n], y[:n])
    x = sl.Series(y, t, n, s["lags"], m.get_params())
    base, C = x.terms + x.year, x.C
    nodes = [new.node(freq, a, b, 1, sign, h) for a, b, h in new.PAIRS[freq] for sign in (1, -1)]
    more = nodes + [new.node(freq, *v, next(h for a, b, h in new.PAIRS[freq] if [a, b] == v[:2])) for v in r["nodes"]["grow0"]]
    layer1 = new.names("phi", range(C), False) + new.names("s", range(C), False)
    out = {k: r[k] for k in ("freq", "kind", "size", "phi", "noise", "rep")}
    out["test"] = {a: r["test"][a] for a in ("FaY", "W2 k=1", "W2j", "W2sj", "grow0", "auto", "autoj")}
    test = [(j * STEP * d, n + j * STEP * d) for j in range(ORIGINS)]
    scale = np.sqrt(np.mean(np.diff(y[:n]) ** 2))
    arms = {}
    for name, v in (("W2 k=1 j", nodes), ("grow0j", more), ("repeat grow0", more)):
        th = sl.Layers(x.start.phi, x.start.s, v)
        arms[name] = th if name == "repeat grow0" else x.train([th], base, layer1)[0]["th"]
    if r["kind"] == "shape":
        shift, a, phase, swing = target.truth["clock"]
        short = range(C - 1)
        mod = {(i, b): np.zeros(2) for i in short for b in range(i + 1, C)}
        mod[0, C - 1] = swing * np.array([np.cos(2 * np.pi * phase), -np.sin(2 * np.pi * phase)])
        th = sl.Layers(np.r_[shift, x.start.phi[1:]], np.r_[a, x.start.s[1:]], mod=mod)
        best = x.train([th], base, new.names("phi", short, False) + new.names("s", short, False) + [("mod", i, (b, j)) for i, b in mod for j in (0, 1)])[0]
        arms["K true start"], out["test"]["K"] = best["th"], r["test"]["K"]
        out["K"] = {"found": bool(r["f"]["K"] <= best["f"] * (1 + 1e-5)), "f": [r["f"]["K"], best["f"], r["f"]["AY"]]}
    for name, th in arms.items():
        W = x.columns(th, base)
        fc = sl.Windows(x.alpha, y, W, test, H).forecast(np.arange(len(W)))
        out["test"][name] = [float(np.sqrt(np.mean((y[o:o + H] - f) ** 2)) / scale) for (_, o), f in zip(test, fc)]
    if r["kind"] == "node":
        J, rng = len(nodes), np.random.default_rng(key)
        starts = [sl.Layers(x.start.phi, x.start.s, nodes, S) for S in (r["S"]["W2s"], None, rng.normal(0, 0.7, (J, 2)), rng.normal(0, 0.7, (J, 2)))]
        best, runs = x.train(starts, base, new.names("S", range(J)) + layer1)
        flat, plain = x.objective(x.start, base), x.objective(starts[1], base)
        good = [q for q in runs if q["f"] - best["f"] <= 0.01 * (plain - best["f"])]
        out["starts"] = {"at the best": len(good), "far": float(max(np.abs(a["th"].S - b["th"].S).max() for a in good for b in good)),
                         "true": float(np.hypot(*best["th"].S[0 if r["truth"]["sign"] > 0 else 1])), "gain": (plain - best["f"]) / flat}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--reps-hourly", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    R = [json.loads(v) for v in (gzip.open(args.file, "rt") if args.file.endswith("gz") else open(args.file))]
    R = [r for r in R if r["freq"] == "daily" or r["rep"] < args.reps_hourly]
    R.sort(key=lambda r: r["freq"] == "daily")
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", new.ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "diagnose.jsonl", "w") as f:
        out = []
        for r in pool.imap_unordered(one, R):
            out.append(r)
            f.write(json.dumps(r) + "\n")
    results = []
    out_shape = [r for r in out if r["kind"] == "shape"]
    pairs = [("W2 k=1 j", "W2 k=1"), ("W2j", "W2 k=1 j"), ("W2sj", "W2 k=1 j"), ("grow0j", "grow0"), ("autoj", "grow0j"), ("auto", "grow0"), ("grow0j", "FaY")]
    for freq in SETUP:
        mine = [r for r in out if r["freq"] == freq]
        E = {a: np.array([np.mean(r["test"][a]) for r in mine]) for a in {a for p in pairs for a in p}}
        kind = np.array([r["kind"] for r in mine])
        gap = max(abs(a - b) for r in mine for a, b in zip(r["test"]["grow0"], r["test"]["repeat grow0"]))
        print(f"\n{freq}: {len(mine)} series; largest difference of the repeated grow0: {gap:.2g}\n")
        results.append({"variable": "largest difference of the repeated grow0", "value": gap, "conditions": {"data": freq}})
        print("| process | " + " | ".join(f"{a} less {b}" for a, b in pairs) + " |\n|" + " --- |" * (len(pairs) + 1))
        for g, on in [("all", kind == kind), ("all but node", kind != "node")] + [(k, kind == k) for k in sorted(set(kind))]:
            row = []
            for a, b in pairs:
                v = (E[a] - E[b])[on]
                se = v.std(ddof=1) / np.sqrt(len(v))
                row.append(f"{v.mean():+.4f} ({se:.4f})")
                results += [{"variable": w, "value": float(q), "conditions": {"data": freq, "process": g, "arm": a, "against": b}}
                            for w, q in (("difference in mean RMSSE", v.mean()), ("standard error of the difference", se))]
            print(f"| {g} | " + " | ".join(row) + " |")
        print("\nProcess node, W2sj from four starts\n\n| size | starts at the best, of 4 | equally good starts differ by over 0.1 | absolute log shape of the true node, median | 10% to 90% |\n| --- | --- | --- | --- | --- |")
        for size in new.SIZES:
            Z = [r["starts"] for r in mine if r["kind"] == "node" and r["size"] == size]
            v = [z["true"] for z in Z]
            print(f"| {size} | {np.mean([z['at the best'] for z in Z]):.2f} | {np.mean([z['far'] > 0.1 for z in Z]):.2f} | {np.median(v):.2f} | {np.quantile(v, 0.1):.2f} to {np.quantile(v, 0.9):.2f} |")
            results.append({"variable": "median absolute log shape of the true node", "value": float(np.median(v)), "conditions": {"data": freq, "process": f"node {size}", "arm": "W2sj"}})
            results.append({"variable": "mean number of starts at the best objective, of four", "value": float(np.mean([z["at the best"] for z in Z])), "conditions": {"data": freq, "process": f"node {size}", "arm": "W2sj"}})
        Z = [r for r in out_shape if r["freq"] == freq]
        found = np.mean([r["K"]["found"] for r in Z])
        k, true, fay = (np.array([np.mean(r["test"][a]) for r in Z]) for a in ("K", "K true start", "FaY"))
        print(f"\nProcess shape: the search of K reaches the objective from the true start in {found:.2f} of {len(Z)} series")
        results.append({"variable": "share of series where the search of K reaches the objective from the true start", "value": float(found), "conditions": {"data": freq, "process": "shape", "arm": "K"}})
        for a, b, v in (("K true start", "K", true - k), ("K true start", "FaY", true - fay), ("K", "FaY", k - fay)):
            se = v.std(ddof=1) / np.sqrt(len(v))
            print(f"{a} less {b}: {v.mean():+.4f} ({se:.4f})")
            results += [{"variable": w, "value": float(q), "conditions": {"data": freq, "process": "shape", "arm": a, "against": b}}
                        for w, q in (("difference in mean RMSSE", v.mean()), ("standard error of the difference", se))]
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
