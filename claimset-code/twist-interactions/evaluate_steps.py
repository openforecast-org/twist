# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Tables of simulate_layers.py and electricity_layers.py run with --limits: every arm at every limit on training
steps. Differences are paired. Standard errors: simulation over series; electricity over origins (means over the
series of an origin), because the series are close to each other.

Usage: python evaluate_steps.py layers.jsonl[.gz] [electricity.jsonl]
Prints markdown (also steps.md in $CLAIMSET_RUN_DIR) and writes the numbers to $CLAIMSET_RESULTS.
"""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ARMS = ("A", "AY", "Fa", "FaY", "Fa6Y", "W2 k=1", "W2", "W2 k=1 j", "W2j", "grow0", "auto", "auto k=1", "grow0j", "autoj")
PAIRS = (("auto", "grow0"), ("autoj", "grow0j"), ("W2", "W2 k=1"), ("W2j", "W2 k=1 j"), ("auto", "Fa"), ("autoj", "Fa"), ("grow0", "Fa"),
         ("grow0j", "Fa"), ("W2", "Fa"), ("W2j", "Fa"), ("autoj", "auto"), ("autoj", "FaY"))
CHAIN = {"W2": ["W2"], "W2 k=1 j": ["W2 k=1 j"], "W2j": ["W2", "W2j"], "grow0": ["grow0"], "auto": ["W2", "auto"],
         "grow0j": ["grow0", "grow0j"], "autoj": ["W2", "auto", "autoj"], "A": []}
results, text = [], []


def put(title, header, rows):
    text.append(f"\n### {title}\n\n| " + " | ".join(header) + " |\n|" + " --- |" * len(header))
    text.extend("| " + " | ".join(str(v) for v in r) + " |" for r in rows)


def result(variable, value, **conditions):
    if np.isfinite(value):
        results.append({"variable": variable, "value": float(value), "conditions": {k: str(v) for k, v in conditions.items()}})


def tables(name, recs):
    """recs: {limit: {series: record}}, the same series at every limit."""
    limits, keys = sorted(recs), sorted(recs[min(recs)])
    real = "rmsse" in recs[limits[0]][keys[0]]
    R = {m: [recs[m][k] for k in keys] for m in limits}
    arms = [a for a in ARMS if a in R[limits[0]][0]["rmsse" if real else "test"]]
    E = {m: {a: np.array([r["rmsse"][a] if real else np.mean(r["test"][a]) for r in R[m]]) for a in arms} for m in limits}
    place = np.array([k[1] if real else i for i, k in enumerate(keys)], dtype=object)

    def spread(d, on=slice(None)):
        d, p = d[on], place[on]
        if real:
            d = np.array([d[p == o].mean() for o in sorted(set(p))])
        return d.mean(), d.std(ddof=1) / np.sqrt(len(d))

    def cell(d, on=slice(None), **cond):
        mean, se = spread(d, on)
        result("difference in mean RMSSE", mean, data=name, **cond)
        result("standard error of the difference", se, data=name, **cond)
        return f"{mean:+.4f} ({se:.4f})"
    text.append(f"\n## {name}: {len(keys)} {'fits, 11 origins' if real else 'series'}")
    for m in limits:
        for a in arms:
            result("mean RMSSE", E[m][a].mean(), data=name, arm=a, limit=m)
    put("Mean RMSSE by limit (multiple of the default)", ["limit", *arms], [[m, *(f"{E[m][a].mean():.3f}" for a in arms)] for m in limits])
    put("Paired differences (standard error); negative: the first arm is better", ["limit", *(f"{a} less {b}" for a, b in PAIRS)],
        [[m, *(cell(E[m][a] - E[m][b], arm=a, against=b, limit=m) for a, b in PAIRS)] for m in limits])
    put("Change of the RMSSE with the limit, same arm (standard error)", ["limit", *arms],
        [[f"{m} less {b}", *(cell(E[m][a] - E[b][a], arm=a, against=f"limit {b}", limit=m) for a in arms)]
         for m, b in [(m, limits[0]) for m in limits[1:]] + [(limits[i], limits[i - 1]) for i in range(2, len(limits))]])
    stages, rows = list(R[limits[0]][0]["stops"]), []
    for m in limits:
        row = [m]
        for s in stages:
            v = np.array([r["stops"][s] for r in R[m]])
            row.append(f"{np.mean(v[:, 0] > 0):.3f} ({v[:, 0].sum() / max(v[:, 1].sum(), 1):.3f})")
            result("share of fits with a training run stopped by the limit", np.mean(v[:, 0] > 0), data=name, stage=s, limit=m)
            result("share of training runs stopped by the limit", v[:, 0].sum() / max(v[:, 1].sum(), 1), data=name, stage=s, limit=m)
        rows.append(row)
    put("Share of fits with a training run stopped by the limit, of the stage itself (share of all its runs)", ["limit", *stages], rows)
    trained = [a for a in arms if a in R[limits[0]][0]["slope"] and a != "grow0"]
    rows = []
    for m in limits:
        row = [m]
        for a in trained:
            v = np.array([r["slope"][a] for r in R[m]])
            row.append(f"{np.median(v):.1e}, {np.quantile(v, 0.9):.1e}")
            result("scaled gradient at the end, median", np.median(v), data=name, arm=a, limit=m)
            result("scaled gradient at the end, 90% point", np.quantile(v, 0.9), data=name, arm=a, limit=m)
        rows.append(row)
    put("Scaled gradient at the end: median, 90% point", ["limit", *trained], rows)
    rows = []
    for i in range(1, len(limits)):
        row = [f"{limits[i]} against {limits[i - 1]}"]
        for a in trained:
            v = np.array([1 - q["f"][a] / p["f"][a] for p, q in zip(R[limits[i - 1]], R[limits[i]])])
            row.append(f"{100 * v.mean():.4f}, {100 * np.quantile(v, 0.9):.4f}")
            result("relative drop of the objective, mean", v.mean(), data=name, arm=a, limit=limits[i], against=f"limit {limits[i - 1]}")
        rows.append(row)
    put("Drop of the training objective from one limit to the next, per cent: mean, 90% point", ["limit", *trained], rows)
    rows = []
    for m in limits:
        for a in ("W2", "W2j"):
            same, far = (np.array([r["agree"][a][k] for r in R[m]]) for k in ("same", "far"))
            rows.append([m, a, f"{same.mean():.3f}", f"{np.mean(far > 0.1):.3f}"])
            result("share of other starts at the best objective", same.mean(), data=name, arm=a, limit=m)
            result("share of series whose equally good starts differ in a shape by over 0.1", np.mean(far > 0.1), data=name, arm=a, limit=m)
    put("Agreement of the starts (W2: four, W2j: two)", ["limit", "arm", "other starts at the best", "fits whose equally good starts differ in a shape by over 0.1"], rows)
    rows = []
    for m in limits:
        row = [m]
        for a in CHAIN:
            v = np.array([r["cpu"]["A"] + sum(r["cpu"][c] for c in CHAIN[a]) for r in R[m]])
            row.append(f"{np.median(v):.2f}, {v.mean():.2f}")
            result("median CPU seconds", np.median(v), data=name, arm=a, limit=m)
            result("mean CPU seconds", v.mean(), data=name, arm=a, limit=m)
        rows.append(row)
    put("CPU seconds of a fit, all its stages: median, mean", ["limit", *CHAIN], rows)
    kind = np.array([k[0] if real else k[1] for k in keys])
    groups = [("GEF14", kind == "GEF14"), ("New England", kind != "GEF14")] if real else [("all but node", kind != "node")] + [(k, kind == k) for k in sorted(set(kind))]
    rows = [[g, m, *(cell(E[m][a] - E[m][b], on, arm=a, against=b, limit=m, group=g) for a, b in PAIRS[:8])] for g, on in groups for m in limits]
    put("The same differences by " + ("system" if real else "process"), ["group", "limit", *(f"{a} less {b}" for a, b in PAIRS[:8])], rows)


def main(paths):
    lines = [json.loads(v) for p in paths for v in (gzip.open(p, "rt") if str(p).endswith("gz") else open(p))]
    bad = [r for r in lines if "failed" in r]
    print(len(lines), "records,", len(bad), "failed", {r["failed"] for r in bad})
    groups = {}
    for r in lines:
        if "failed" not in r:
            key = (r["series"], r["origin"]) if "rmsse" in r else (r["freq"], *(r[k] for k in ("kind", "size", "phi", "noise", "rep")))
            groups.setdefault("electricity" if "rmsse" in r else r["freq"], {}).setdefault(r["limit"], {})[key] = r
    for name, recs in groups.items():
        tables(name, recs)
    print("\n".join(text))
    if os.environ.get("CLAIMSET_RUN_DIR"):
        (Path(os.environ["CLAIMSET_RUN_DIR"]) / "steps.md").write_text("\n".join(text) + "\n")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main(sys.argv[1:])
