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
  are set by PAIR_UNIT: "cell" (default) is one pair per series and origin; "origin" is one pair per
  origin (matched by label), the mean over the series used at that origin. Pairs of the same origin
  are dependent (the series share the weather) and the test takes the pairs as independent, so with
  "cell" the p-values, those of the equivalence test included, are likely too small; the unit was
  chosen knowing this. Zero differences are dropped; the p-value is exact (given independent pairs)
  when no absolute differences are tied. Holm adjustment over the four sets of a
  comparison; a set with no test (no pairs, or only zero differences) counts there as p = 1.
* Direction: the Hodges-Lehmann estimate (median of the Walsh averages) of the difference second
  minus first method, and the share of pairs where the first is better (lower RMSSE). Both use all
  pairs, zero differences included.
* Equivalence test per frequency and horizon set, on the same pairs, with the margin
  m = EQUIVALENCE_MARGIN relative to the RMSSE: two one-sided Wilcoxon signed-rank tests (TOST). With
  x and y the RMSSE of the first and second method, one tests y - (1 + m) x (H0: y is worse by m or
  more), the other x - (1 + m) y (H0: x is worse by m or more), both with the alternative "less". The
  equivalence p-value is the larger of the two, and the set is equivalent when it is below ALPHA.
  There is no Holm adjustment: equivalence of the two methods is claimed only when all four sets are
  equivalent (an intersection-union test), so the number of equivalent sets is not a claim about
  single sets. When either one-sided test has no pairs or only zero differences, the equivalence test
  is not computable: it counts as p = 1 and no p-values are reported.
* Size relative to the margin: the Hodges-Lehmann estimate of the ratio y / x, the median of the Walsh
  averages of log(y / x), exponentiated, over all pairs (left out if an RMSSE is zero). It weights
  all pairs alike, the tests rank absolute differences, so the two need not agree near the margin.
* Margins of the four sets (common.MARGINS): the pair counts, both tests and the estimates again on
  the pairs of two sets pooled: hourly and daily (each over both horizon sets), weekly and monthly
  (each over both frequencies). A pair stays within its set: with "origin" the mean is over the
  series of one set. Holm adjustment over the four margins. These rows are descriptive: a margin
  pools the hourly and daily versions of the same series (weekly, monthly) or overlapping origins
  (hourly, daily), so its pairs are more dependent than those of one set, and every pair has the
  same weight, so the weekly sets, with more origins, weigh more. They have names of their own
  ("pooled over two sets: ...") and the condition margin instead of frequency and horizon set, and
  the numbers of sets above count the four sets only.
* Exact p-values below about 1e-14 are at the rounding error of scipy and may be reported as 0."""
import sys
from pathlib import Path

import numpy as np

from common import FREQS, MARGINS, SCHEMES, TAN_PAIRS

sys.path.append(str(Path(__file__).resolve().parents[2] / "verification"))
import regret                                           # noqa: E402

ALPHA = 0.01
POOLED_TWO = "pooled over two sets: "                   # starts the names of the marginal rows
PAIR_UNIT = "cell"                                      # or "origin"
EQUIVALENCE_MARGIN = 0.01                               # relative to the RMSSE
# (first method, second method, their short names in the result variables)
COMPARISONS = tuple((*pair, "power", "tan") for pair in TAN_PAIRS) + (("twistglobal", "twistts", "global", "local"),)


def wilcoxon_test(d, alternative="two-sided"):
    """(statistic, p-value, exact) for the differences d, or None when none is nonzero."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return None
    # "auto" would use the normal approximation above 50 pairs; with ties it chooses what is valid
    exact = len(np.unique(np.abs(d))) == len(d)
    r = wilcoxon(d, zero_method="wilcox", alternative=alternative, method="exact" if exact else "auto")
    return float(r.statistic), float(r.pvalue), exact


def equivalence_test(x, y, margin=EQUIVALENCE_MARGIN):
    """(p-value of H0 "y is worse by the margin or more", p-value of H0 "x is worse by the margin or
    more", both exact) for the paired losses x and y, or None when either test is not computable."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    tests = [wilcoxon_test(y - (1 + margin) * x, "less"), wilcoxon_test(x - (1 + margin) * y, "less")]
    if None in tests:
        return None
    return tests[0][1], tests[1][1], tests[0][2] and tests[1][2]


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


def paired_tests(loss, groups, first, second, a, b, unit, add, family):
    """Pair counts, estimates, difference and equivalence tests in each group (rows of loss, conditions
    of its results), passed to add; Holm adjustment over the groups. Returns the results of the
    difference tests and of the equivalence tests (None: not computable) and the adjusted p-values."""
    origin = ["freq", "scheme", "origin"]              # the sets share origin labels
    margin = f"{EQUIVALENCE_MARGIN:.0%}"
    tests, equivalence = [], []
    for rows, c in groups:
        everything = loss[rows]
        sub = everything.dropna(subset=[first, second])
        pairs = sub.groupby(origin)[[first, second]].mean() if unit == "origin" else sub[[first, second]]
        d = (pairs[second] - pairs[first]).to_numpy()
        add("series x origins used", len(sub), **c)
        add("series x origins dropped (a method is NA)", len(everything) - len(sub), **c)
        add("number of origins without a pair", everything.groupby(origin).ngroups - sub.groupby(origin).ngroups, **c)
        add("number of pairs", len(d), **{"pairing unit": unit}, **c)
        add("number of pairs with zero difference (dropped by the Wilcoxon test)", int((d == 0).sum()), **c)
        if len(d):
            for m in (first, second):
                add("RMSSE, mean over the pairs", float(pairs[m].mean()), method=m, **c)
            add(f"mean RMSSE difference, {b} minus {a}", float(d.mean()), **c)
            add(f"Hodges-Lehmann estimate of the RMSSE difference, {b} minus {a}", hodges_lehmann(d), **c)
            add(f"share of pairs where {a} is better", float((d > 0).mean()), **c)
        tests.append(wilcoxon_test(d))
        add("Wilcoxon test not computable (1: no pairs or only zero differences)",
            int(tests[-1] is None), **c)
        x, y = pairs[first].to_numpy(), pairs[second].to_numpy()
        if len(d) and min(x.min(), y.min()) > 0:
            add(f"Hodges-Lehmann estimate of the RMSSE ratio, {b} to {a}",
                float(np.exp(hodges_lehmann(np.log(y / x)))), **c)
        e = equivalence_test(x, y, EQUIVALENCE_MARGIN)
        equivalence.append(e)
        add("equivalence test not computable (1: no pairs or only zero differences in a one-sided test)",
            int(e is None), **c)
        if e is not None:
            add(f"equivalence test, one-sided Wilcoxon p-value (H0: {b} worse by {margin} or more)", e[0], **c)
            add(f"equivalence test, one-sided Wilcoxon p-value (H0: {a} worse by {margin} or more)", e[1], **c)
            add(f"equivalence p-value, margin {margin} (the larger of the two one-sided)", max(e[:2]), **c)
            add("equivalence p-value is exact (0: ties in a one-sided test, scipy's choice)", int(e[2]), **c)
    adj = holm([1.0 if r is None else r[1] for r in tests])
    for (_, c), r, p in zip(groups, tests, adj):
        if r is not None:
            add("Wilcoxon signed-rank statistic (the smaller rank sum)", r[0], **c)
            add("Wilcoxon p-value, two-sided", r[1], **c)
            add("Wilcoxon p-value is exact (0: ties, scipy's choice)", int(r[2]), **c)
            add(f"Wilcoxon p-value, Holm-adjusted over {family}", float(p), **c)
    return tests, equivalence, adj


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

    sets = [((loss.freq == f) & (loss.scheme == h), {"frequency": f, "horizon set": h}) for f in FREQS for h in SCHEMES]
    tests, equivalence, adj = paired_tests(loss, sets, first, second, a, b, unit, add, "the four sets")
    margin = f"{EQUIVALENCE_MARGIN:.0%}"
    add("number of sets with a computable Wilcoxon test", sum(r is not None for r in tests))
    add(f"number of sets with Holm-adjusted p-value below {ALPHA}", int((adj < ALPHA).sum()))
    add("number of sets with a computable equivalence test", sum(e is not None for e in equivalence))
    add(f"number of sets equivalent within {margin} (equivalence p-value below {ALPHA})",
        sum(e is not None and max(e[:2]) < ALPHA for e in equivalence))

    def add_margin(variable, value, **cond):
        add(POOLED_TWO + variable, value, **cond)

    margins = [(loss[column] == level, {"margin": level}) for level, column in MARGINS]
    paired_tests(loss, margins, first, second, a, b, unit, add_margin, "the four margins")
    return res


def evaluate(df):
    """Result rows of every comparison whose two methods are in df."""
    res = []
    for first, second, a, b in COMPARISONS:
        if {first, second} <= set(df.method):
            res += compare_pair(df, first, second, a, b)
    return res
