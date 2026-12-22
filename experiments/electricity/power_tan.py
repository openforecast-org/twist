# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""warp="power" against warp="tan" in the electricity experiment, separate from the comparison of
the methods (run_experiment.py). Computed for each pair of common.TAN_PAIRS that was run.

A pair of forecasts (same series, origin and seed) is used only when both arms have a forecast.
* Regret (verification/regret.py) of the mean RMSSE over cells = series x frequency x horizon set.
* Test of equal mean accuracy per frequency and horizon set: d_o is the mean over series and seeds
  of RMSSE(tan) - RMSSE(power) at origin o, H0: E[d] = 0, two-sided. Diebold-Mariano statistic with
  the Newey-West variance (Bartlett weights, q lags), the small-sample factor of Harvey, Leybourne &
  Newbold (1997) with h = q + 1 and the t distribution with (origins - 1) degrees of freedom. q is
  the number of later origins whose forecast window (from the origin to the last step forecast, the
  gap month included) overlaps that of an origin, the maximum over the series. Holm adjustment
  over the four sets of a pair.
* The test of a set is not computed when some origin has no pair (the origins would not be evenly
  spaced) or when all d_o are equal (zero variance). It then counts as p = 1 in the Holm adjustment."""
import sys
from pathlib import Path

import numpy as np

from common import FREQS, SCHEMES, TAN_PAIRS, origins

sys.path.append(str(Path(__file__).resolve().parents[2] / "verification"))
import regret                                           # noqa: E402

ALPHA = 0.01
PREFIX = "power against tan: "


def overlap_lags(windows):
    """Largest number of later windows that overlap a window; windows: [(start, stop)] in time order."""
    return max(sum(b[0] < a[1] for b in windows[i + 1:]) for i, a in enumerate(windows))


def set_lags(data, series, freq, scheme, max_origins=None):
    """q of a frequency and horizon set: the maximum of overlap_lags over the series."""
    return max(overlap_lags([(o["origin"], o["origin"] + o["H"])
                             for o in origins(s, data[freq][s][0], freq, scheme, max_origins)])
               for s in series)


def dm_test(d, q):
    """(statistic, two-sided p-value) for H0: E[d] = 0, or None when all d are equal."""
    from scipy.stats import t
    d = np.asarray(d, float)
    n, h = len(d), q + 1
    if np.ptp(d) == 0:
        return None
    e = d - d.mean()
    v = e @ e / n + 2 * sum((1 - j / h) * (e[j:] @ e[:-j]) / n for j in range(1, h))
    stat = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * t.sf(abs(stat), n - 1))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


def compare_pair(df, power, tan, lags):
    """Result rows of one pair. df: rows of read_forecasts; lags: {(freq, scheme): q}."""
    res = []
    pair = {"pair": f"{tan} against {power}"}

    def add(variable, value, **cond):
        res.append({"variable": PREFIX + variable, "value": value, "conditions": {**pair, **cond}})

    key = ["freq", "scheme", "series", "origin", "seed"]
    w = df[df.method.isin([power, tan])].pivot(index=key, columns="method", values=["rmsse", "failed"])
    failed = w["failed"].astype(bool).any(axis=1)
    both = w["rmsse"].astype(float).reset_index()
    used = both[~failed.to_numpy()]

    losses = {c: {m: g[m].to_numpy() for m in (power, tan)}
              for c, g in used.groupby(["series", "freq", "scheme"])}
    names = ("series", "frequency", "horizon set")
    for r in regret.rows(losses, "RMSSE", cell_names=names):
        if "regret" in r["variable"]:
            add(r["variable"], r["value"], **r["conditions"])
    for c, by in losses.items():
        add("ratio of the mean RMSSE, tan to power", float(by[tan].mean() / by[power].mean()), **dict(zip(names, c)))
    add("number of cells (series x frequency x horizon set)", len(losses))
    add("pairs of forecasts dropped (an arm failed or is missing), all sets", int(failed.sum()))

    tests = {}
    for freq in FREQS:
        for scheme in SCHEMES:
            c = {"frequency": freq, "horizon set": scheme}
            everything = both[(both.freq == freq) & (both.scheme == scheme)]
            sub = used[(used.freq == freq) & (used.scheme == scheme)]
            by_origin = sub.groupby("origin")[[power, tan]].mean().sort_index()     # w01.., m01..: in time order
            d = (by_origin[tan] - by_origin[power]).to_numpy()
            lost = everything.origin.nunique() - len(d)
            q = lags[freq, scheme]
            add("pairs of forecasts used", len(sub), **c)
            add("pairs of forecasts dropped (an arm failed or is missing)", len(everything) - len(sub), **c)
            add("number of origins with a pair", len(d), **c)
            add("number of origins without a pair (if any, the Diebold-Mariano test is missing)", lost, **c)
            add("lags q in the variance of the Diebold-Mariano statistic", q, **c)
            if len(d):
                for m in (power, tan):
                    add("RMSSE, mean over origins, series and seeds", float(by_origin[m].mean()), method=m, **c)
                add("mean RMSSE difference, tan minus power", float(d.mean()), **c)
            add("all origin differences equal, zero variance (if 1, the Diebold-Mariano test is missing)",
                int(len(d) > 0 and np.ptp(d) == 0), **c)
            tests[freq, scheme] = dm_test(d, q) if len(d) and not lost else None
    adj = holm([1.0 if r is None else r[1] for r in tests.values()])
    for ((freq, scheme), r), a in zip(tests.items(), adj):
        if r is not None:
            c = {"frequency": freq, "horizon set": scheme}
            add("Diebold-Mariano statistic, tan minus power", r[0], **c)
            add("Diebold-Mariano p-value, two-sided", r[1], **c)
            add("Diebold-Mariano p-value, Holm-adjusted over the four sets", float(a), **c)
    add("number of sets with a Diebold-Mariano test", sum(r is not None for r in tests.values()))
    add(f"number of sets with Holm-adjusted p-value below {ALPHA}", int((adj < ALPHA).sum()))
    return res


def evaluate(df, data, max_origins=None):
    """Result rows of every pair whose two methods are in df."""
    res = []
    for power, tan in TAN_PAIRS:
        if {power, tan} <= set(df.method):
            series = df[df.method == tan].series.unique()
            lags = {(f, s): set_lags(data, series, f, s, max_origins) for f in FREQS for s in SCHEMES}
            res += compare_pair(df, power, tan, lags)
    return res
