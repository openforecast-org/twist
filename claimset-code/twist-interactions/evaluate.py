# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Rules for choosing blocks of cross terms, compared on the output of simulate.py.

Two folds, even and odd replications, share no random numbers. A threshold is the value of its grid with the lowest
mean RMSSE on one fold (one for all blocks, per frequency) and is applied to the other fold only, both ways round, so
no series is judged by a threshold it helped to choose. Every cell of the design has the same weight.

A rule decides on each block by itself, against the defaults without any block, except "cv best set".

Usage: python evaluate.py series.jsonl[.gz] [--tables results/shtick_simulation.md]
"""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from simulate import BLOCKS, subsets

MARK = "<!-- tables below are written by evaluate.py -->"
FLOORS = np.r_[0.0, np.geomspace(1e-5, 0.3, 40)]
MARGINS = np.arange(-3, 3.01, 0.25)


def load(path):
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as f:
        return [json.loads(line) for line in f]


class Data:
    """Arrays over the series of one frequency."""

    def __init__(self, records, freq):
        self.R = [r for r in records if r["freq"] == freq and "failed" not in r]
        self.freq, self.blocks, self.sets = freq, list(BLOCKS[freq]), subsets(freq)
        a = lambda f: np.array([f(r) for r in self.R])
        self.test, self.signal, self.cv = (a(lambda r: r[k]) for k in ("test", "signal", "cv"))
        self.rmsse, self.miss = self.test.mean(2), np.sqrt(self.signal.mean(2))
        self.info = pd.DataFrame([{k: r[k] for k in ("kind", "size", "phi", "noise", "rep")} for r in self.R])
        self.single = [self.sets.index((b,)) for b in self.blocks]
        self.adj = {i: a(lambda r: r[i]["adjusted"]) for i in ("raw", "onestep")}
        self.unadj = {i: a(lambda r: r[i]["raw"]) for i in ("raw", "onestep")}
        self.p = {(i, k): a(lambda r: r[i][k]) for i in ("raw", "onestep") for k in ("spectrum", "weeks", "p F")}
        if freq == "hourly":                            # whole weeks keep day-by-week: no null for it
            j = self.blocks.index("day-week")
            for i in ("raw", "onestep"):
                self.p[i, "weeks"][:, j] = self.p[i, "spectrum"][:, j]
        gain = self.cv[:, :1] - self.cv[:, self.single]
        self.cvgain = gain.mean(2)
        self.cvz = self.cvgain / np.maximum(gain.std(2, ddof=1) / np.sqrt(gain.shape[2]), 1e-12)
        mse, rho = a(lambda r: r["mse"]), a(lambda r: r["rho"])
        n = a(lambda r: r.get("n", {"hourly": 26280, "daily": 1826}[freq]))
        neff = n * np.minimum((1 - rho) / (1 + rho), 1)
        neff = neff[:, None]
        fall, p = neff * np.log(mse[:, :1] / mse[:, self.single]), a(lambda r: r["p"])
        self.aic, self.bic = fall > 2 * p, fall > p * np.log(neff)
        cell = self.info[["kind", "size", "phi", "noise"]].astype(str).agg("|".join, axis=1)
        self.cell = pd.factorize(cell)[0]
        self.tune = (self.info.rep % 2 == 0).to_numpy()
        self.w = 1 / np.bincount(self.cell)[self.cell]
        self.w /= self.w.sum()
        self.true = np.array([[r["kind"] == b for b in self.blocks] for r in self.R])

    def index(self, picks):
        """Number of the subset from the picks (series x blocks)."""
        code = {tuple(b in s for b in self.blocks): i for i, s in enumerate(self.sets)}
        return np.array([code[tuple(bool(v) for v in row)] for row in picks])

    def value(self, idx, M=None):
        M = self.rmsse if M is None else M
        return M[np.arange(len(idx)), idx]


def rules(D):
    """{name: (picks of the blocks, thresholds chosen on the even and on the odd fold, or None)}."""
    def tuned(f, grid):
        losses, picks, chosen = np.array([D.value(D.index(f(c))) * D.w for c in grid]), np.zeros((S, B), bool), []
        for fold in (D.tune, ~D.tune):
            chosen.append(float(grid[int(np.argmin(losses[:, fold].sum(1)))]))
            picks[~fold] = f(chosen[-1])[~fold]
        return picks, chosen
    B, S = len(D.blocks), len(D.R)
    out = {"always A": (np.zeros((S, B), bool), None), "always all blocks": (np.ones((S, B), bool), None)}
    if B > 1:
        for j, b in enumerate(D.blocks):
            out[f"always {b}"] = (np.tile(np.arange(B) == j, (S, 1)), None)
    for i in ("raw", "onestep"):
        out[f"floor, adjusted, {i}"] = tuned(lambda c: D.adj[i] > c, FLOORS)
        out[f"floor, unadjusted, {i}"] = tuned(lambda c: D.unadj[i] > c, FLOORS)
        out[f"floor 0.001, adjusted, {i}"] = (D.adj[i] > 0.001, None)
        out[f"ANOVA F, {i}"] = (D.p[i, "p F"] < 0.05, None)
        for null in ("spectrum", "weeks"):
            out[f"null {null}, {i}"] = (D.p[i, null] <= 0.05, None)
            out[f"null {null} and floor, {i}"] = tuned(lambda c: (D.p[i, null] <= 0.05) & (D.adj[i] > c), FLOORS)
    out["null spectrum and floor 0.001, onestep"] = ((D.p["onestep", "spectrum"] <= 0.05) & (D.adj["onestep"] > 0.001), None)
    out["cv, gain > 0"] = (D.cvgain > 0, None)
    out["cv, gain > 1 s.e."] = (D.cvz > 1, None)
    out["cv, gain > z s.e."] = tuned(lambda z: D.cvz > z, MARGINS)
    best = D.cv.mean(2).argmin(1)
    out["cv best set"] = (np.array([[b in D.sets[k] for b in D.blocks] for k in best]), None)
    out["null spectrum, onestep, and cv > 0"] = ((D.p["onestep", "spectrum"] <= 0.05) & (D.cvgain > 0), None)
    out["AIC, effective n"], out["BIC, effective n"] = (D.aic, None), (D.bic, None)
    out["oracle, true block"] = (D.true, None)
    idx = np.zeros(S, int)
    for fold in (D.tune, ~D.tune):
        means = np.array([D.rmsse[fold & (D.cell == c)].mean(0) for c in range(D.cell.max() + 1)])
        idx[~fold] = means.argmin(1)[D.cell[~fold]]
    out["oracle, best set of the cell"] = (np.array([[b in D.sets[k] for b in D.blocks] for k in idx]), None)
    best = D.rmsse.argmin(1)
    out["oracle, best set of the series"] = (np.array([[b in D.sets[k] for b in D.blocks] for k in best]), None)
    return out


def table(d, digits=3):
    f = lambda v: "" if isinstance(v, float) and np.isnan(v) else f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    head = [d.index.name or "", *map(str, d.columns)]
    rows = [[str(i), *map(f, r)] for i, r in zip(d.index, d.itertuples(index=False))]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def evaluate(D):
    text, results, on = [f"## {D.freq.capitalize()} data"], [], np.ones(len(D.R), bool)
    mean = lambda x: float(D.w @ x)
    info, R = D.info, rules(D)
    none = (info.kind == "none").to_numpy()
    trap = info.kind.isin(["mult", "warp", "drift"]).to_numpy()
    real = ~none & ~trap
    text.append(f"{len(D.R)} series, {D.cell.max() + 1} cells.")

    def put(title, d, digits=3, variable=None):
        text.extend([f"### {title}", table(d, digits)])
        for row, vals in d.iterrows():
            for c, v in vals.items():
                if isinstance(v, (int, float, np.number)) and np.isfinite(v):
                    results.append({"variable": variable or str(c), "value": float(v),
                                    "conditions": {"data": D.freq, "row": str(row), "column": str(c), "table": title}})

    A, best = D.rmsse[:, 0], D.rmsse.min(1)
    all_ = D.rmsse[:, -1]
    helps = D.miss[:, D.single] < D.miss[:, :1]        # the block alone lowers the error against the conditional mean
    rows, where, picked = {}, {}, {}
    for name, (picks, c) in R.items():
        idx = D.index(picks)
        v = D.value(idx)
        d = (v - all_)[on]
        cellmeans = pd.Series(v[on]).groupby(D.cell[on]).mean()
        ideal = pd.DataFrame(D.rmsse[on]).groupby(D.cell[on]).mean().min(axis=1)
        rows[name] = {"threshold": np.nan if c is None else c[0], "threshold, other fold": np.nan if c is None else c[1],
                      "mean RMSSE": mean(v), "less A": mean(v - A), "less all blocks": mean(d), "s.e.": float(np.sqrt(np.sum((D.w * (d - mean(d))) ** 2))),
                      "relative to A": np.exp(mean(np.log(v / A))), "regret, series": mean(v - best), "largest regret of a cell": float((cellmeans - ideal).max()),
                      "error of the mean forecast": mean(D.value(idx, D.miss))}
        where[name] = {k: v[on & m].mean() for k, m in (("none", none), *((t, (info.kind == t).to_numpy()) for t in ("mult", "warp", "drift")),
                                                         *((f"{b}", (info.kind == b).to_numpy()) for b in D.blocks))}
        for q in (0.02, 0.2):
            where[name][f"noise {q}"] = v[on & (info.noise == q).to_numpy()].mean()
        P, T = picks[on], D.true[on]
        picked[name] = {"no interaction, any block": P[none[on]].any(1).mean(),
                        **{f"{t}, any block": P[(info.kind == t).to_numpy()[on]].any(1).mean() for t in ("mult", "warp", "drift")},
                        **({"wrong block with an interaction": P[real[on]][~T[real[on]]].mean()} if len(D.blocks) > 1 else {}),
                        **{f"size {s:g}": P[T & (info["size"] == s).to_numpy()[on][:, None]].mean() for s in sorted(set(info["size"])) if s > 0},
                        "picked when it helps": P[helps[on]].mean(), "picked when it does not": P[~helps[on]].mean()}
    frame = lambda x: pd.DataFrame(x).T.rename_axis("rule")
    put("Forecast accuracy of the rules", frame(rows), 4)
    put("Mean RMSSE by what was simulated", frame(where), 4, "mean RMSSE")
    put("Share of series in which the rule adds the block", frame(picked), 3, "share of series with the block added")
    gain = {}
    for j, b in enumerate(D.blocks):
        g, m = A - D.rmsse[:, D.single[j]], D.miss[:, 0] - D.miss[:, D.single[j]]
        for kind in ("none", "mult", "warp", "drift", *D.blocks):
            for s in sorted(set(info["size"][info.kind == kind])):
                w = ((info.kind == kind) & (info["size"] == s)).to_numpy()
                row = {}
                for v in sorted(set(info.noise)):
                    x = g[w & (info.noise == v).to_numpy()]
                    row[f"gain, noise {v}"], row[f"s.e., noise {v}"] = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
                gain[f"{b} added, {kind} {s:g}"] = {**row, "helps the mean forecast": (m[w] > 0).mean(),
                                                   "adjusted, raw": D.adj["raw"][w, j].mean(), "adjusted, onestep": D.adj["onestep"][w, j].mean()}
    put("Gain in RMSSE from adding one block (all series; description)", pd.DataFrame(gain).T.rename_axis("block, simulated"), 4)
    size = {}
    for i in ("raw", "onestep"):
        for null in ("spectrum", "weeks", "p F"):
            for phi in sorted(set(info.phi)):
                w = none & (info.phi == phi).to_numpy()
                size[f"{null}, {i}, phi {phi}"] = {b: (D.p[i, null][w, j] <= 0.05).mean() for j, b in enumerate(D.blocks)}
    put("Rejections at 5% without interaction or trap (all series)", pd.DataFrame(size).T.rename_axis("test"), 3, "rejection rate at 5%")
    q = {}
    for i in ("raw", "onestep"):
        for j, b in enumerate(D.blocks):
            x, g = D.adj[i][:, j], A - D.rmsse[:, D.single[j]]
            q[f"{b}, {i}"] = {"no interaction: 95% point": np.quantile(x[none], 0.95), "no interaction: maximum": x[none].max(),
                              "trap: 95% point": np.quantile(x[trap], 0.95), "rank correlation with the gain, all": pd.Series(x).corr(pd.Series(g), method="spearman")}
    put("Adjusted strength without the interaction", pd.DataFrame(q).T.rename_axis("block"), 5)
    cost = pd.DataFrame([r["cpu"] for r in D.R]).median()
    put("CPU seconds per series (median, in the parallel run)", cost.to_frame("seconds"), 3)
    own, first = np.array([r["predict"] for r in D.R]), D.test[:, 0, 0]
    checks = {"mean RMSSE at the first origin, predict()": own.mean(), "the same, solve without blocks": first.mean(),
              "95% point of the difference of the forecasts": np.quantile([r["repeat"] for r in D.R], 0.95), "largest difference of the solve without blocks from predict()": max(r["repeat"] for r in D.R),
              "alpha at its bound": np.mean([r["alpha"] > 0.999 for r in D.R]),
              "defaults have cross terms": np.mean([r["cross"] > 0 for r in D.R])}
    put("Checks", pd.Series(checks).to_frame("value"), 4)
    refit = [x for r in D.R for x in r.get("refit", [])]
    if refit:
        x = np.array(refit)
        put("Refit at the origin against held clocks, mean RMSSE", pd.DataFrame({"refitted": x[:, [0, 2]].mean(0), "held": x[:, [1, 3]].mean(0),
            "mean absolute difference": np.abs(x[:, [0, 2]] - x[:, [1, 3]]).mean(0)}, index=["A", "all blocks"]), 4)
    return text, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series")
    ap.add_argument("--tables")
    args = ap.parse_args()
    records, text, results = load(args.series), [], []
    for freq in BLOCKS:
        t, r = evaluate(Data(records, freq))
        text += t
        results += r
    failed = [r for r in records if "failed" in r]
    text.append(f"Failed series: {len(failed)}. " + "; ".join(sorted({r["failed"] for r in failed})[:5]))
    out = "\n\n".join(text) + "\n"
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))
        (Path(os.environ["CLAIMSET_RUN_DIR"]) / "tables.md").write_text(out)
    if args.tables:
        path = Path(args.tables)
        top = path.read_text().split(MARK)[0] if path.exists() else ""     # the text above the mark is by hand
        path.write_text(top + MARK + "\n\n" + out)
    print(len(records), "series,", len(failed), "failed")


if __name__ == "__main__":
    main()
