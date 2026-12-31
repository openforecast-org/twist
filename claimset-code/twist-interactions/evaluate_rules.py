# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Tables of simulate_rules.py. Differences are paired; standard errors over series, for electricity over origins (means
over the series of an origin), because the series are close to each other. TBATS from
experiments/electricity/results/rank_one_prototype.csv.

Usage: python evaluate_rules.py rules.jsonl[.gz] ...
Prints markdown (also rules.md in $CLAIMSET_RUN_DIR) and writes the numbers to $CLAIMSET_RESULTS.
"""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ("electricity", "hourly", "daily", "hourly short", "daily short", "four")
RULES = ("fixed", "auto", "spectrum")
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


class Set:
    """The records of one data set (or a part of it)."""

    def __init__(self, name, recs, tbats=None):
        self.name, self.R, self.S = name, recs, recs[0]["S"]
        self.E = {a: np.array([np.mean(r["test"][a]) for r in recs]) for a in recs[0]["test"]}
        self.place = np.array([str(r["origin"]) if tbats else str(i) for i, r in enumerate(recs)])
        if tbats:
            self.E["TBATS"] = np.array([tbats[r["series"], str(r["origin"])] for r in recs])

    def cell(self, a, b, digits=3, **cond):
        if a == b or a not in self.E or b not in self.E:
            return ""
        d = self.E[a] - self.E[b]
        d = np.array([d[self.place == p].mean() for p in dict.fromkeys(self.place)])
        se = d.std(ddof=1) / np.sqrt(len(d))
        result("difference in mean RMSSE", d.mean(), data=self.name, arm=a, against=b, **cond)
        result("standard error of the difference", se, data=self.name, arm=a, against=b, **cond)
        return f"{d.mean():+.{digits}f} ({se:.{digits}f})"

    def row(self, a, rivals, **cond):
        put = lambda what, v: result(what, v, data=self.name, arm=a, **cond)
        out = [a, f"{put('mean RMSSE', self.E[a].mean()):.3f}", f"{put('median RMSSE', np.median(self.E[a])):.3f}", *(self.cell(a, b, **cond) for b in rivals)]
        if a == "TBATS":
            return out + [""] * 4
        mean = lambda field: np.mean([r[field].get(a, 0) for r in self.R], axis=0)
        col, cpu = mean("columns"), np.mean([r["cpu"]["Basic"] + (r["cpu"][a] if a != "Basic" else 0) for r in self.R])
        trained = a == "Basic" or a in self.R[0]["stop"]
        out += [f"{put('mean head columns', col[0]):.0f}", f"{put('mean trained numbers beyond Basic', col[1]):.0f}", f"{put('mean CPU seconds', cpu):.1f}"]
        return out + [f"{put('share of fits stopped by the limit', mean('stop')):.2f}" if trained else ""]


def quant(v):
    v = np.asarray(v, dtype=float)
    return np.median(v), np.quantile(v, 0.9)


def main():
    recs = [r for p in sys.argv[1:] for r in lines(p)]
    text.append(f"Failed fits: {sum('failed' in r for r in recs)} {sorted({r['failed'] for r in recs if 'failed' in r})}")
    recs = [r for r in recs if "failed" not in r]
    with open(ROOT / "experiments" / "electricity" / "results" / "rank_one_prototype.csv") as f:
        tbats = {(r["series"], str(r["origin"])): float(r["rmsse_TBATS"]) for r in csv.DictReader(f) if r["freq"] == "hourly"}
    head = ["head columns", "trained beyond Basic", "CPU seconds with Basic", "stopped by the limit"]
    for data in [d for d in DATA if any(r["data"] == d for r in recs)]:
        real = data == "electricity"
        X = Set(data, [r for r in recs if r["data"] == data], tbats if real else None)
        S, full = X.S, "Full [fixed]"
        text.append(f"\n## {data}: {len(X.R)} {'fits, 11 series at 11 origins' if real else 'series'}; S = {S} clocks")
        rivals = [full, "Basic", *(["TBATS"] if real else [])]
        sizes = [f"Square {j}" for j in range(1, S + 3) if f"Square {j} [fixed]" in X.E]
        arms = ["Basic", *(f"{a} [fixed]" for a in ("Basic+", "Full", "Full+", *sizes, "Square-auto", f"Square {S} average", f"Square {S} from Full"))]
        arms += [f"{a} [{r}]" for r in RULES[1:] for a in ("Basic+", "Full", "Full+", f"Square {S}", f"Square {S} average", f"Square {S} from Full")] + (["TBATS"] if real else [])
        table(f"{data}: accuracy and size", ["arm", "mean RMSSE", "median RMSSE", *(f"less {b} (standard error)" for b in rivals), *head], [X.row(a, rivals) for a in arms])
        best = f"Square {S}"
        pairs = [(f"{best} average [fixed]", f"{best} [fixed]", "item 3: average less the best of four starts"), (f"{best} from Full [fixed]", f"{best} [fixed]", "item 3: start from Full less best of four"),
                 (f"{best} from Full [fixed]", f"{best} average [fixed]", "item 3: start from Full less the average"),
                 (f"Square {S - 1} [fixed]", f"{best} [fixed]", "item 2: one node fewer less S nodes"), (f"Square {S + 1} [fixed]", f"{best} [fixed]", "item 2: one node more less S nodes"),
                 ("Square-auto [fixed]", f"{best} [fixed]", "item 2: rolling origins (0 to 3 nodes) less S nodes")]
        for a, b in ((r, "fixed") for r in RULES[1:]):
            pairs += [(f"{v} [{a}]", f"{v} [{b}]", f"item 1: {v}, {a} less {b}") for v in ("Basic+", "Full", "Full+", best, f"{best} average", f"{best} from Full")]
        pairs += [(f"{best} [{r}]", f"{v} [{r}]", f"{best} less {v}, {r}") for r in RULES for v in ("Full", "Full+")]
        table(f"{data}: paired differences (standard error)", ["difference", "mean RMSSE"], [[what, X.cell(a, b)] for a, b, what in pairs])
        rows, clocks = [], len(X.R[0]["orders"]["fixed"])
        for r in RULES:
            sets = [q["orders"][r] for q in X.R]
            count = np.array([[len(h) for h in o] for o in sets])
            for c in range(clocks):
                result("mean number of harmonics kept", count[:, c].mean(), data=data, rule=r, clock=c + 1)
            often = ["; ".join(f"{m}: {np.mean([m in o[c] for o in sets]):.2f}" for m in range(1, 27) if np.mean([m in o[c] for o in sets]) >= 0.2) for c in range(clocks)]
            rows.append([r, *(f"{v:.1f}" for v in count.mean(0)), f"{result('mean number of signals', 2 * count.sum(1).mean(), data=data, rule=r):.1f}", " / ".join(often)])
        table(f"{data}: harmonics kept (cycles from short to long)", ["rule", *(f"cycle {c + 1}, mean number" for c in range(clocks)), "signals", "share of series with harmonic (0.2 or more)"], rows)
        rows, names = [], (f"{best} [fixed]", f"{best} average [fixed]", f"{best} from Full [fixed]")

        def spread(what, arm, v):
            m, q = quant(v)
            result("median difference of forecasts, in RMSSE", m, data=data, arm=arm, spread=what)
            result("90% point of the difference of forecasts, in RMSSE", q, data=data, arm=arm, spread=what)
            rows.append([what, arm, f"{m:.3f}", f"{q:.3f}"])
        for r in RULES:
            A = np.array([s for q in X.R for s in q["spread"][r]["starts"]])
            near = A[:, 0] < 0.01
            result("share of other starts within 1% of the gain of the best", near.mean(), data=data, rule=r)
            spread("other starts from the best", f"{best} [{r}]", A[:, 1])
            if near.any():
                spread(f"the same, starts within 1% of the gain ({near.mean():.2f} of them)", f"{best} [{r}]", A[near, 1])
            B = np.array([q["spread"][r]["from Full"] for q in X.R])
            result("share of starts from Full within 1% of the gain of the best of four", (B[:, 0] < 0.01).mean(), data=data, rule=r)
            result("share of starts from Full with a lower objective than the best of four", (B[:, 0] < -1e-5).mean(), data=data, rule=r)
            spread(f"start from Full from the best of four (objective within 1% of the gain: {(B[:, 0] < 0.01).mean():.2f}, lower: {(B[:, 0] < -1e-5).mean():.2f})", f"{best} [{r}]", B[:, 1])
        for what, title in (("seeds", "two sets of random starts"), ("week", "first week of the sample left out"), ("week, nodes held", "the same, nodes held, only head and level refitted")):
            for a in ("Basic", "Basic+", "Full", "Full+", *(n.replace(" [fixed]", "") for n in names)):
                if a in X.R[0]["spread"][what]:
                    spread(title, a, [q["spread"][what][a] for q in X.R])
        table(f"{data}: spread of the forecasts, root mean square in units of the RMSSE", ["between", "arm", "median", "90% point"], rows)
        if real:
            groups = [(g, [r for r in X.R if (r["series"] == "GEF14") == (g == "GEF14")]) for g in ("New England", "GEF14")]
        else:
            keys = list(dict.fromkeys((r["kind"], r["size"]) for r in sorted(X.R, key=lambda r: (r["kind"], r["size"]))))
            groups = [(f"{k} {s}" if s else k, [r for r in X.R if (r["kind"], r["size"]) == (k, s)]) for k, s in keys]
        show = ["Basic", "Full [fixed]", *names, "Full [auto]", f"{best} [auto]", "Full [spectrum]", f"{best} [spectrum]"]
        table(f"{data}: mean RMSSE by group", ["group", "series", *show],
              [[g, len(rs), *(f"{result('mean RMSSE by group', np.mean([np.mean(r['test'][a]) for r in rs]), data=data, group=g, arm=a):.3f}" for a in show)] for g, rs in groups])
    text.append("\n## Two shapes")
    for data in ("hourly shapes", "daily shapes"):
        for size in (0.06, 0.2):
            for kind in ("one shape", "two shapes"):
                mine = [r for r in recs if r["data"] == data and r["kind"] == kind and r["size"] == size]
                if not mine:
                    continue
                X, cond = Set(data, mine), {"kind": kind, "size": size}
                S = X.S
                rivals = ["Full [fixed]", "Full+ [fixed]", f"Square {S} [fixed]"]
                arms = ["Basic", *(f"{a} [fixed]" for a in ("Basic+", "Full", "Full+", *(f"Square {j}" for j in range(1, S + 3)), f"Square {S} average", *(f"Square {j} from Full" for j in range(S, S + 3))))]
                table(f"{data}, {kind}, share {size}: {len(mine)} series, S = {S}", ["arm", "mean RMSSE", "median RMSSE", *(f"less {b} (standard error)" for b in rivals), *head], [X.row(a, rivals, **cond) for a in arms])
    rows = []
    sets = [(d, k, s) for d in ("hourly shapes", "daily shapes") for s in (0.06, 0.2) for k in ("one shape", "two shapes")] + [(d, None, None) for d in DATA]
    for data, kind, size in sets:
        mine = [r for r in recs if r["data"] == data and (kind is None or (r["kind"], r["size"]) == (kind, size))]
        for rule in RULES if mine and kind is None else RULES[:1]:
            if not mine:
                continue
            T = np.array([(q := r["table"][rule])[:-1] + [0.0] * (13 - len(q)) + q[-1:] for r in mine])     # fewer than 12 signals: zeros
            v = T[:, :-1] / T[:, :1]
            held = [int(np.argmax(np.cumsum(t[:-1] ** 2) >= 0.95 * t[-1])) + 1 if (np.cumsum(t[:-1] ** 2) >= 0.95 * t[-1]).any() else 13 for t in T]
            big, cond = (v > 0.1).sum(1), {"data": data, "kind": kind, "size": size, "rule": rule}
            result("median number of singular values above a tenth of the largest", np.median(big), **cond)
            result("median number of singular values that hold 95% of the sum of squares", np.median(held), **cond)
            med = np.median(v, axis=0)
            for j in range(8):
                result("median singular value, share of the largest", med[j], number=j + 1, **cond)
            rows.append([data, kind or "all", size or "", rule, len(mine), *(f"{q:.2f}" for q in med[:8]), f"{np.median(big):.0f}", f"{np.median(held):.0f}"])
    table("Full's fitted cross-cycle table: median singular values as shares of the largest (they come in near pairs)",
          ["data", "family", "share", "rule", "series", *(str(j) for j in range(1, 9)), "above 0.1 (at most 12 counted)", "that hold 95% of the squares"], rows)
    print("\n".join(text))
    (Path(os.environ.get("CLAIMSET_RUN_DIR", ROOT / "claimset-code" / "twist-interactions" / "output")) / "rules.md").write_text("\n".join(text) + "\n")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
