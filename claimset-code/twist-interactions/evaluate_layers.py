# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Tables of simulate_layers.py. Every series weighs the same; standard errors are over series, of paired differences
of the mean RMSSE over the test origins.

Usage: python evaluate_layers.py layers.jsonl[.gz]
Prints markdown (also tables.md in $CLAIMSET_RUN_DIR) and writes the numbers to $CLAIMSET_RESULTS.
"""
import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = ("A", "AY", "Fa", "FaY", "Fa6Y", "W2 k=1", "W2", "W2j", "W2s", "W2sj", "auto", "auto k=1", "autoj", "autos", "autos k=1", "grow0", "K")
KINDS = ("none", "mult", "warp", "drift", "day-year", "day-week", "week-year", "node", "shape", "amp")
AGAINST = ("Fa", "FaY", "A")
results, text = [], []


def put(title, header, rows):
    text.append(f"\n### {title}\n\n| " + " | ".join(header) + " |\n|" + " --- |" * len(header))
    text.extend("| " + " | ".join(str(v) for v in r) + " |" for r in rows)


def result(variable, value, **conditions):
    if np.isfinite(value):
        results.append({"variable": variable, "value": float(value), "conditions": conditions})


def with_se(d):
    return f"{d.mean():+.4f} ({d.std(ddof=1) / np.sqrt(len(d)):.4f})" if len(d) > 1 else "-"


def main():
    path = sys.argv[1]
    lines = [json.loads(v) for v in (gzip.open(path, "rt") if path.endswith("gz") else open(path))]
    bad = [r for r in lines if "failed" in r]
    print(len(lines), "series,", len(bad), "failed", Counter(r["failed"] for r in bad))
    for freq in ("hourly", "daily"):
        R = [r for r in lines if r["freq"] == freq and "failed" not in r]
        if not R:
            continue
        arms = [a for a in ARMS if all(a in r["test"] for r in R)]
        E = {a: np.array([np.mean(r["test"][a]) for r in R]) for a in arms}
        kind = np.array([r["kind"] for r in R])
        size = np.array([r["size"] for r in R])
        cells = np.array([f"{r['kind']} {r['size']} {r['phi']} {r['noise']}" for r in R])
        groups = [("all", kind == kind)] + [(k, kind == k) for k in KINDS if (kind == k).any()]
        text.append(f"\n## {freq}: {len(R)} series, {len(set(cells))} cells")
        put("Mean RMSSE", ["process", "series", *arms], [[g, on.sum(), *(f"{E[a][on].mean():.3f}" for a in arms)] for g, on in groups])
        for b in AGAINST:
            put(f"Less {b} (standard error); negative is better than {b}", ["process", *[a for a in arms if a != b]],
                [[g, *(with_se((E[a] - E[b])[on]) for a in arms if a != b)] for g, on in groups])
        for g, on in groups:
            for a in arms:
                result("mean RMSSE", E[a][on].mean(), data=freq, process=g, arm=a, against="-")
                for b in AGAINST:
                    if a != b:
                        d = (E[a] - E[b])[on]
                        result("difference in mean RMSSE", d.mean(), data=freq, process=g, arm=a, against=b)
                        result("standard error of the difference", d.std(ddof=1) / np.sqrt(len(d)), data=freq, process=g, arm=a, against=b)
        put("Less FaY by size of the interaction", ["process", "size", *[a for a in arms if a != "FaY"]],
            [[k, s, *(with_se((E[a] - E["FaY"])[(kind == k) & (size == s)]) for a in arms if a != "FaY")]
             for k in KINDS[4:] for s in sorted(set(size[kind == k]))])
        pairs = [("W2", "W2 k=1"), ("W2j", "W2"), ("W2s", "W2"), ("W2sj", "W2s"), ("auto", "W2"), ("auto", "auto k=1"), ("autos", "autos k=1"),
                 ("autos", "auto"), ("autoj", "auto"), ("auto", "grow0"), ("autoj", "grow0"), ("grow0", "FaY"), ("grow0", "Fa6Y"), ("autoj", "Fa6Y"), ("W2", "K"), ("AY", "A"), ("FaY", "Fa")]
        pairs = [p for p in pairs if p[0] in arms and p[1] in arms]
        put("Pairs that separate one feature", ["process", *[f"{a} less {b}" for a, b in pairs]],
            [[g, *(with_se((E[a] - E[b])[on]) for a, b in pairs)] for g, on in groups])
        for a, b in pairs:
            d = E[a] - E[b]
            result("difference in mean RMSSE", d.mean(), data=freq, process="all", arm=a, against=b + " (feature)")
            result("standard error of the difference", d.std(ddof=1) / np.sqrt(len(d)), data=freq, process="all", arm=a, against=b + " (feature)")
        S = {a: np.array([r["signal"][a] for r in R]) for a in arms}
        put("Mean squared error against the true conditional mean, over that of FaY (geometric mean of the ratios)", ["process", *arms],
            [[g, *(f"{np.exp(np.log(S[a] / S['FaY'])[on].mean()):.2f}" for a in arms)] for g, on in groups])
        # cost
        zero, cpu = {"Fa": "A", "AY": "A", "FaY": "A", "W2 k=1": "A"}, lambda r, a: r["cpu"]["A"]
        chain = {"W2": ["W2"], "W2j": ["W2", "W2j"], "W2s": ["W2s"], "W2sj": ["W2s", "W2sj"], "auto": ["W2", "auto"], "autoj": ["W2", "auto", "autoj"], "autos": ["W2s", "autos"], "grow0": ["grow0"], "K": ["K"]}
        rows = []
        for a in arms:
            if a.endswith("k=1") and a != "W2 k=1":
                continue
            extra = np.array([sum(r["cpu"][c] for c in chain.get(a, [])) for r in R])
            total = extra + np.array([cpu(r, a) for r in R])
            col = np.array([r["columns"][a] for r in R])
            rows.append([a, f"{col[:, 0].mean():.1f}", f"{col[:, 1].mean():.1f}", f"{np.median(extra):.2f}", f"{np.median(total):.2f}", f"{total.mean():.2f}"])
            for name, v in (("head columns", col[:, 0].mean()), ("shapes and locations beyond A", col[:, 1].mean()),
                            ("median CPU seconds beyond A", np.median(extra)), ("median CPU seconds", np.median(total))):
                result(name, v, data=freq, process="all", arm=a, against="-")
        put("Size and cost", ["arm", "head columns", "shapes beyond A", "median CPU s beyond A", "median CPU s", "mean CPU s"], rows)
        # agreement of the starts
        rows = []
        for a in ("W2", "W2s"):
            for g, on in groups:
                Z = [r for r, o in zip(R, on) if o]
                same, far, gain = (np.array([r["agree"][a][k] for r in Z]) for k in ("same", "far", "gain"))
                rows.append([a, g, f"{same.mean():.2f}", f"{np.median(far):.3f}", f"{np.mean(far > 0.1):.2f}", f"{100 * np.median(gain):.3f}%"])
                result("share of random starts at the best objective", same.mean(), data=freq, process=g, arm=a, against="-")
                result("share of series whose equally good starts differ in a shape by over 0.1", np.mean(far > 0.1), data=freq, process=g, arm=a, against="-")
        put("Agreement of the starts: random starts within 1% of the gain of the best; differences of log shapes among those; gain of the shapes in the objective",
            ["arm", "process", "at the best", "median difference", "series with a difference over 0.1", "median gain over shapes 1"], rows)
        rows = []
        for g, on in groups:
            rows.append([g, *(f"{np.mean([r['K'][k] for r, o in zip(R, on) if o]):.2f}" for k in ("starts at the best",))])
        put("K: share of the five starts at the best", ["process", "share"], rows)
        # recovery of the shape on `node`: the node of the pair short:year with the true sign
        rows = []
        for a in ("W2", "W2s"):
            for s in sorted(set(size[kind == "node"])):
                Z = [r for r in R if r["kind"] == "node" and r["size"] == s]
                on = np.array([np.hypot(*r["S"][a][0 if r["truth"]["sign"] > 0 else 1]) for r in Z])
                off = np.array([np.hypot(*r["S"][a][1 if r["truth"]["sign"] > 0 else 0]) for r in Z])
                rows.append([a, s, f"{np.median(on):.2f}", f"{np.quantile(on, 0.1):.2f} to {np.quantile(on, 0.9):.2f}", f"{np.median(off):.2f}"])
                result("median absolute log shape of the true node", np.median(on), data=freq, process=f"node {s}", arm=a, against="-")
        put("Process node: absolute log shape (true 1.10) of the node with the true sign, and of the other", ["arm", "size", "median", "10% to 90%", "the other node, median"], rows)
        # nodes added
        rows = []
        for a in ("auto", "autos", "grow0"):
            if a not in arms:
                continue
            for g, on in groups:
                Z = [r["nodes"][a] for r, o in zip(R, on) if o]
                n = np.array([len(z) for z in Z])
                common = Counter(tuple(v[2:]) if freq == "daily" else tuple(v) for z in Z for v in z).most_common(5)
                rows.append([a, g, f"{n.mean():.1f}", f"{np.median(n):.0f}", n.max(), f"{np.mean(n == 0):.2f}", "; ".join(f"{k} {c / len(Z):.2f}" for k, c in common)])
                result("mean number of nodes added", n.mean(), data=freq, process=g, arm=a, against="-")
        put("Nodes added by the growth rule; the most common, with the share of series that have them (hourly: clocks, then multipliers)",
            ["arm", "process", "mean", "median", "most", "none added", "most common"], rows)
        C = [r for r in R if "C" in r["test"]]
        if C:
            c = np.array([np.mean(r["test"]["C"]) for r in C])
            put(f"Trained cross terms C on {len(C)} series", ["arm", "mean RMSSE", "less C", "median CPU s"],
                [[a, f"{np.mean([np.mean(r['test'][a]) for r in C]):.3f}", with_se(np.array([np.mean(r["test"][a]) for r in C]) - c) if a != "C" else "",
                  f"{np.median([r['cpu']['C'] if a == 'C' else r['cpu']['A'] + sum(r['cpu'][k] for k in chain.get(a, [])) for r in C]):.1f}"] for a in (*arms, "C")])
            for a in arms:
                d = np.array([np.mean(r["test"][a]) for r in C]) - c
                result("difference in mean RMSSE", d.mean(), data=freq, process="subset with C", arm=a, against="C")
                result("standard error of the difference", d.std(ddof=1) / np.sqrt(len(d)), data=freq, process="subset with C", arm=a, against="C")
            result("median CPU seconds", np.median([r["cpu"]["C"] for r in C]), data=freq, process="subset with C", arm="C", against="-")
    out = "\n".join(text)
    print(out)
    if os.environ.get("CLAIMSET_RUN_DIR"):
        (Path(os.environ["CLAIMSET_RUN_DIR"]) / "tables.md").write_text(out)
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
