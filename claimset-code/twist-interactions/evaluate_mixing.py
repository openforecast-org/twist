# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Tables of simulate_mixing.py and electricity_mixing.py. Differences are paired. Standard errors: simulation over
series; electricity over origins (means over the series of an origin), because the series are close to each other.
Grown and Grown + warp come from the earlier runs on the same series (simulate_layers.py and electricity_layers.py with
--limits, their first limit), TBATS from experiments/electricity/results/rank_one_prototype.csv.

Usage: python evaluate_mixing.py --files mixing.jsonl[.gz] electricity.jsonl[.gz] --earlier layers.jsonl.gz electricity.jsonl.gz
Prints markdown (also mixing.md in $CLAIMSET_RUN_DIR) and writes the numbers to $CLAIMSET_RESULTS.
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ORDER = ("Basic", "Basic+", "Full", "Full+", "Square 1", "Square 2", "Square 3", "Square-auto", "Power 1", "Power 2", "Power 3",
         "Basic+ joint", "Square-auto joint", "Power 1 joint", "Grown", "Grown + warp", "TBATS")
MORE = ("Square 4", "Square 5", "Square 6", "Square 7", "Square 8", "Square-auto 8")
DATA = ("hourly", "daily", "hourly short", "daily short", "four", "electricity")
results, text = [], []


def lines(path):
    with (gzip.open(path, "rt") if str(path).endswith("gz") else open(path)) as f:
        return [json.loads(v) for v in f]


def table(title, header, rows):
    text.append(f"\n### {title}\n\n| " + " | ".join(header) + " |\n|" + " --- |" * len(header))
    text.extend("| " + " | ".join(str(v) for v in r) + " |" for r in rows)


def result(variable, value, **conditions):
    if np.isfinite(value):
        results.append({"variable": variable, "value": float(value), "conditions": {k: str(v) for k, v in conditions.items()}})
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--earlier", nargs="*", default=[])
    args = ap.parse_args()
    recs = [r for p in args.files for r in lines(p)]
    print("failed:", [r for r in recs if "failed" in r])
    recs = [r for r in recs if "failed" not in r]
    known = {}
    for p in args.earlier:
        for r in lines(p):
            if "failed" not in r and r.get("limit", 1) == 1:
                key = ("electricity", r["series"], str(r["origin"])) if "series" in r else (r["freq"], r["kind"], r["size"], r["phi"], r["noise"], r["rep"])
                known[key] = {a: (r["rmsse"][b] if "rmsse" in r else r["test"][b], r["cpu"].get(b, 0) + r["cpu"]["A"] + (r["cpu"].get("W2", 0) if b == "auto" else 0), r["columns"][b])
                              for a, b in (("Grown", "grow0"), ("Grown + warp", "auto"), ("check Basic", "A"), ("check Full", "Fa"))}
    with open(ROOT / "experiments" / "electricity" / "results" / "rank_one_prototype.csv") as f:
        tbats = {(r["series"], str(r["origin"])): float(r["rmsse_TBATS"]) for r in csv.DictReader(f) if r["freq"] == "hourly"}
    far = 0.0
    for data in [d for d in DATA if any(r["data"] == d for r in recs)]:
        mine, real = [r for r in recs if r["data"] == data], data == "electricity"
        name = (lambda r: (data, r["series"], str(r["origin"]))) if real else (lambda r: (data, r["kind"], r["size"], r["phi"], r["noise"], r["rep"]))
        limits = sorted({r["limit"] for r in mine})
        R = {k: sorted((r for r in mine if r["limit"] == k), key=name) for k in limits}
        E, keys = {}, [name(r) for r in R[limits[0]]]
        for k in limits:
            assert [name(r) for r in R[k]] == keys
            every = {a for r in R[k] for a in r["test"]}
            E[k] = {a: np.array([np.mean(r["test"].get(a, np.nan)) for r in R[k]]) for a in (*ORDER, *MORE) if a in every}
            if all(key in known for key in keys):
                for a in ("Grown", "Grown + warp"):
                    E[k][a] = np.array([np.mean(known[key][a][0]) for key in keys])
                for a in ("Basic", "Full"):
                    if k == 1:
                        d = np.abs(E[k][a] - [np.mean(known[key]["check " + a][0]) for key in keys])
                        far = max(far, result("largest difference of the RMSSE from the earlier runs", d.max(), data=data, arm=a))
            if real:
                E[k]["TBATS"] = np.array([tbats[key[1:]] for key in keys])
        place = np.array([key[2] if real else str(i) for i, key in enumerate(keys)])

        def spread(d, on=None):
            use = np.isfinite(d) if on is None else np.isfinite(d) & on
            d, p = d[use], place[use]
            if real:
                d = np.array([d[p == o].mean() for o in np.unique(p)])
            return (d.mean(), d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else (np.nan, np.nan)

        def cell(d, on=None, **cond):
            mean, se = spread(d, on)
            result("difference in mean RMSSE", mean, data=data, **cond)
            result("standard error of the difference", se, data=data, **cond)
            return f"{mean:+.3f} ({se:.3f})"
        text.append(f"\n## {data}: {len(keys)} {'fits, 11 series at 11 origins' if real else 'series'}")
        for part in (False, True):                          # True: the arms cut on some series, on the series that have them
            for k in limits:
                e, rows, rivals = E[k], [], ("Full", "Basic", *(("TBATS",) if real else ()))
                whole = [a for a in (*ORDER, *MORE) if a in e and np.isfinite(e[a]).all()]
                arms, on, group = whole, None, ""
                if part:
                    arms = [a for a in e if a not in whole]
                    if not arms:
                        continue
                    on = np.isfinite(e[arms[0]])
                    arms, group = ["Basic+", "Full", "Square 1", "Square 2", "Square 3", "Power 1", *arms], f", the {on.sum()} series with all arms"
                for a in arms:
                    v = e[a] if on is None else e[a][on]
                    rs = [r for r, u in zip(R[k], on if on is not None else np.ones(len(keys), bool)) if u]
                    row = [a, f"{result('mean RMSSE', v.mean(), data=data, arm=a, limit=k, set=len(v)):.3f}", f"{result('median RMSSE', np.median(v), data=data, arm=a, limit=k, set=len(v)):.3f}"]
                    row += ["" if a == b else cell(e[a] - e[b], on, arm=a, against=b, limit=k, set=len(v)) for b in rivals]
                    if a in rs[0]["columns"]:
                        col = np.mean([r["columns"][a] for r in rs], axis=0)
                        cpu = np.mean([r["cpu"]["Basic"] + (r["cpu"].get(a, 0) if a != "Basic" else 0) for r in rs])
                        stop = np.mean([r["stops"][a][0] if a in r["stops"] else 0 for r in rs])
                        for what, x in (("mean head columns", col[0]), ("mean trained numbers beyond Basic", col[1]), ("mean CPU seconds", cpu), ("share of fits stopped by the limit", stop)):
                            result(what, x, data=data, arm=a, limit=k, set=len(v))
                        row += [f"{col[0]:.0f}", f"{col[1]:.0f}", f"{cpu:.1f}", f"{stop:.2f}" if a in rs[0]["stops"] else ""]
                    elif a.startswith("Grown"):
                        row += [f"{np.mean([known[key][a][2][0] for key in keys]):.0f}", f"{np.mean([known[key][a][2][1] for key in keys]):.0f}", f"{np.mean([known[key][a][1] for key in keys]):.1f} (earlier run)", ""]
                    else:
                        row += [""] * 4
                    rows.append(row)
                table(f"{data}, limit {k}{group}", ["arm", "mean RMSSE", "median RMSSE", *(f"less {b} (standard error)" for b in rivals), "head columns",
                                                      "trained beyond Basic", "CPU seconds with Basic", "stopped by the limit"], rows)
        top = limits[-1]
        e = E[top]
        groups = {"New England": np.array([key[1] != "GEF14" for key in keys]), "GEF14": np.array([key[1] == "GEF14" for key in keys])} if real else \
                 {f"{kind}{'' if not size else f' {size}'}": np.array([key[1:3] == (kind, size) for key in keys]) for kind, size in dict.fromkeys(key[1:3] for key in sorted(keys, key=lambda v: (v[1], v[2])))}
        show = [a for a in ("Full", "Full+", "Square 1", "Square 2", "Square 3", "Square-auto", "Power 1", "Power 3", "Square-auto joint", "Grown", "TBATS") if a in e]
        table(f"{data}, limit {top}: mean RMSSE by group", ["group", "series", "Basic", *show],
              [[g, on.sum(), *(f"{result('mean RMSSE by group', np.nanmean(e[a][on]), data=data, arm=a, limit=top, group=g):.3f}" for a in ("Basic", *show))] for g, on in groups.items()])
        extra = [("Square 3", "Full+"), ("Square-auto", "Full+"), ("Power 1", "Square 1"), ("Power 3", "Square 3"), ("Square-auto", "Square 3"), ("Basic+", "Basic"), ("Full+", "Full"),
                 ("Square-auto joint", "Square-auto"), ("Power 1 joint", "Power 1"), ("Basic+ joint", "Basic+"), ("Square-auto", "Grown"), ("Power 3", "Grown")]
        table(f"{data}: other paired differences (standard error)", ["difference", *(f"limit {k}" for k in limits)],
              [[f"{a} less {b}", *(cell(E[k][a] - E[k][b], arm=a, against=b, limit=k, set="pairs") if a in E[k] and b in E[k] else "" for k in limits)] for a, b in extra if all(v in E[limits[0]] for v in (a, b))])
        rows = []
        for k in limits:
            for a in [a for a in E[k] if any(a in r["agree"] for r in R[k]) and a not in MORE]:
                A = np.array([r["agree"][a] for r in R[k] if a in r["agree"]])
                near = A[..., 0] < 0.01
                v = [near.mean(), np.median(A[..., 1]), np.quantile(A[..., 1], 0.9), np.median(A[..., 1][near]) if near.any() else np.nan, np.quantile(A[..., 1][near], 0.9) if near.any() else np.nan]
                for what, x in zip(("share of other starts within 1% of the gain of the best", "median difference of forecasts from the best start, in RMSSE",
                                    "90% point of that difference", "median of that difference, starts within 1%", "90% point, starts within 1%"), v):
                    result(what, x, data=data, arm=a, limit=k)
                rows.append([k, a, *(f"{x:.3f}" for x in v)])
        table(f"{data}: agreement of the starts, forecasts", ["limit", "arm", "other starts within 1% of the gain of the best", "forecast difference from the best, median", "90% point", "the same, starts within 1%: median", "90% point"], rows)
        rows = []
        for k in limits:
            for a in [a for a in ("Power 1", "Power 2", "Power 3", "Power 1 joint") if a in E[k]]:
                d = np.concatenate([r["d"][a] for r in R[k] if a in r["d"]])
                q = np.quantile(d, (0.1, 0.25, 0.5, 0.75, 0.9))
                low, high, two = np.mean(d < 0.1001), np.mean(d > 9.999), np.mean(np.abs(np.log(d / 2)) < 0.1)
                for what, x in (("median exponent", q[2]), ("lower quartile of the exponent", q[1]), ("upper quartile of the exponent", q[3]), ("share of exponents at 0.1", low), ("share of exponents at 10", high)):
                    result(what, x, data=data, arm=a, limit=k)
                rows.append([k, a, *(f"{x:.2f}" for x in q), f"{low:.2f}", f"{high:.2f}", f"{two:.2f}"])
            w = np.array([np.ptp(np.log(r["d starts"])) for r in R[k]])
            text.append(f"\nLimit {k}, Power 1: ratio of the largest to the smallest exponent among the four starts, median {np.exp(result('median log ratio of exponents over starts', np.median(w), data=data, limit=k)):.2f}.")
        table(f"{data}: exponents d", ["limit", "arm", "10%", "25%", "median", "75%", "90%", "at 0.1", "at 10", "within 10% of 2"], rows)
        rows = []
        for a, most in (("Square-auto", 3), ("Square-auto 8", 8)):
            for k in limits:
                c = [r["nodes"][a] for r in R[k] if a in r["nodes"]]
                if c:
                    result("mean number of nodes chosen", np.mean(c), data=data, arm=a, limit=k)
                    rows.append([a, k, len(c), f"{np.mean(c):.2f}", *(f"{np.mean(np.array(c) == j):.2f}" if j <= most else "" for j in range(9))])
        table(f"{data}: number of nodes chosen, shares", ["arm", "limit", "series", "mean", *map(str, range(9))], rows)
        hits = sum(r["floor hits"] for r in mine)
        result("values at the floor of the power", hits, data=data)
        text.append(f"\nValues at the floor of the power: {hits}.")
    text.insert(0, f"Largest difference of the RMSSE of Basic and Full from the earlier runs on the same series: {far:.2g}")
    print("\n".join(text))
    (Path(os.environ.get("CLAIMSET_RUN_DIR", ROOT / "claimset-code" / "twist-interactions" / "output")) / "mixing.md").write_text("\n".join(text) + "\n")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
