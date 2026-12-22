# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Comparisons of two methods in the electricity experiment, separate from the comparison of all
the methods (run_experiment.py): warp="power" against warp="tan" (common.TAN_PAIRS) and TwistGlobal
against TwistTS. Each is computed when both its methods were run, on the series both have.

The loss of a method at a series and origin is its RMSSE averaged over the seeds that ran, NA when
none did. A series and origin is used only when neither method is NA there; the rest are counted.
* Regret (verification/regret.py) of the mean RMSSE over cells = series x frequency x horizon set,
  each cell's mean over the origins used. A cell with no origin left is skipped and counted.
* Wilcoxon signed-rank test per frequency and horizon set, two-sided (H0: no difference). The pairs
  are set by PAIR_UNIT: "origin" is one pair per origin (matched by label), the mean over the series
  used at that origin; "cell" is one pair per series and origin. Zero differences are dropped; the
  p-value is exact when no absolute differences are tied. Holm adjustment over the four sets of a
  comparison; a set with no test (no pairs, or only zero differences) counts there as p = 1.
* Direction: the Hodges-Lehmann estimate (median of the Walsh averages) of the difference second
  minus first method, and the share of pairs where the first is better (lower RMSSE). Both use all
  pairs, zero differences included."""
import sys
from pathlib import Path

import numpy as np

from common import FREQS, SCHEMES, TAN_PAIRS

sys.path.append(str(Path(__file__).resolve().parents[2] / "verification"))
import regret                                           # noqa: E402

ALPHA = 0.01
PAIR_UNIT = "origin"                                    # or "cell"
# (first method, second method, their short names in the result variables)
COMPARISONS = tuple((*pair, "power", "tan") for pair in TAN_PAIRS) + (("twistglobal", "twistts", "global", "local"),)


def wilcoxon_test(d):
    """(statistic, two-sided p-value, exact) for the differences d, or None when none is nonzero."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return None
    # "auto" would use the normal approximation above 50 pairs; with ties it chooses what is valid
    exact = len(np.unique(np.abs(d))) == len(d)
    r = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="exact" if exact else "auto")
    return float(r.statistic), float(r.pvalue), exact


def hodges_lehmann(d):
    """Median of the Walsh averages (d_i + d_j) / 2, i <= j."""
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


def compare_pair(df, first, second, a, b, unit=None):
    """Result rows of one comparison. df: rows of read_forecasts; a, b: short names of the methods."""
    unit = unit or PAIR_UNIT
    if unit not in ("origin", "cell"):
        raise ValueError(f"unknown pairing unit {unit!r}")
    res = []

    def add(variable, value, **cond):
        res.append({"variable": f"{a} against {b}: {variable}", "value": value,
                    "conditions": {"pair": f"{first} against {second}", **cond}})

    series = set(df[df.method == first].series) & set(df[df.method == second].series)
    sub = df[df.method.isin([first, second]) & df.series.isin(series)]
    loss = sub.groupby(["freq", "scheme", "series", "origin", "method"]).rmsse.mean()      # over the seeds that ran
    loss = loss.unstack("method").reset_index()
    used = loss.dropna(subset=[first, second])

    names = ("series", "frequency", "horizon set")
    cell = ["series", "freq", "scheme"]
    losses = {c: {m: g[m].to_numpy() for m in (first, second)} for c, g in used.groupby(cell)}
    for r in regret.rows(losses, "RMSSE", cell_names=names):
        if "regret" in r["variable"]:
            add(r["variable"], r["value"], **r["conditions"])
    for c, by in losses.items():
        add(f"ratio of the mean RMSSE, {b} to {a}", float(by[second].mean() / by[first].mean()), **dict(zip(names, c)))
    add("number of cells (series x frequency x horizon set)", len(losses))
    add("number of cells skipped (no origin where both methods have a forecast)", loss.groupby(cell).ngroups - len(losses))
    add("series x origins dropped (a method is NA), all sets", len(loss) - len(used))

    tests = {}
    for freq in FREQS:
        for scheme in SCHEMES:
            c = {"frequency": freq, "horizon set": scheme}
            everything = loss[(loss.freq == freq) & (loss.scheme == scheme)]
            sub = used[(used.freq == freq) & (used.scheme == scheme)]
            pairs = sub.groupby("origin")[[first, second]].mean() if unit == "origin" else sub[[first, second]]
            d = (pairs[second] - pairs[first]).to_numpy()
            add("series x origins used", len(sub), **c)
            add("series x origins dropped (a method is NA)", len(everything) - len(sub), **c)
            add("number of origins without a pair", everything.origin.nunique() - sub.origin.nunique(), **c)
            add("number of pairs", len(d), **{"pairing unit": unit}, **c)
            add("number of pairs with zero difference (dropped by the Wilcoxon test)", int((d == 0).sum()), **c)
            if len(d):
                for m in (first, second):
                    add("RMSSE, mean over the pairs", float(pairs[m].mean()), method=m, **c)
                add(f"mean RMSSE difference, {b} minus {a}", float(d.mean()), **c)
                add(f"Hodges-Lehmann estimate of the RMSSE difference, {b} minus {a}", hodges_lehmann(d), **c)
                add(f"share of pairs where {a} is better", float((d > 0).mean()), **c)
            tests[freq, scheme] = wilcoxon_test(d)
            add("Wilcoxon test not computable (1: no pairs or only zero differences)",
                int(tests[freq, scheme] is None), **c)
    adj = holm([1.0 if r is None else r[1] for r in tests.values()])
    for ((freq, scheme), r), p in zip(tests.items(), adj):
        if r is not None:
            c = {"frequency": freq, "horizon set": scheme}
            add("Wilcoxon signed-rank statistic (the smaller rank sum)", r[0], **c)
            add("Wilcoxon p-value, two-sided", r[1], **c)
            add("Wilcoxon p-value is exact (0: ties, scipy's choice)", int(r[2]), **c)
            add("Wilcoxon p-value, Holm-adjusted over the four sets", float(p), **c)
    add("number of sets with a computable Wilcoxon test", sum(r is not None for r in tests.values()))
    add(f"number of sets with Holm-adjusted p-value below {ALPHA}", int((adj < ALPHA).sum()))
    return res


def evaluate(df):
    """Result rows of every comparison whose two methods are in df."""
    res = []
    for first, second, a, b in COMPARISONS:
        if {first, second} <= set(df.method):
            res += compare_pair(df, first, second, a, b)
    return res
