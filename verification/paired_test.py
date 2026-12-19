# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Paired one-sided Wilcoxon signed-rank tests on per-series log ratios, with Holm's correction
over the comparisons of one family. Used by the confirmatory mode of verification/level_trends.py
and verification/harmonics.py.

For each comparison, x = log(error of the tested method / error of the comparator), one value per
series. "lower" tests that x is located below 0 (the tested method has the lower error), "higher"
that it is located above 0; each direction is Holm-corrected over the family on its own. Zero
differences are kept (zero_method="zsplit"), so no series is left out."""
import numpy as np
from scipy.stats import wilcoxon


def holm(p):
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(p, dtype=float)
    k = len(p)
    adj, run = np.empty(k), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (k - i) * p[j]))
        adj[j] = run
    return adj


def rows(logratios, tested, measure, key="comparator"):
    """Claimset result rows for a family {comparator: array of per-series log ratios}."""
    names = list(logratios)
    xs = [np.asarray(logratios[m], dtype=float) for m in names]
    p = {s: [wilcoxon(x, alternative=a, zero_method="zsplit").pvalue for x in xs]
         for s, a in (("lower", "less"), ("higher", "greater"))}
    adj = {s: holm(v) for s, v in p.items()}
    out = []
    for i, (m, x) in enumerate(zip(names, xs)):
        n = len(x)
        r = np.argsort(np.argsort(np.abs(x))) + 1.0        # ranks of |x| (ties: no float ties expected)
        rb = float((r[x > 0].sum() - r[x < 0].sum()) / (n * (n + 1) / 2))
        c = {key: m}
        out += [
            {"variable": f"mean log {measure} ratio, {tested} to comparator", "value": float(x.mean()), "conditions": c},
            {"variable": f"median log {measure} ratio, {tested} to comparator", "value": float(np.median(x)), "conditions": c},
            {"variable": f"geometric mean {measure} ratio, {tested} to comparator", "value": float(np.exp(x.mean())), "conditions": c},
            {"variable": f"rank-biserial correlation of the log {measure} ratio, {tested} to comparator", "value": rb, "conditions": c},
            {"variable": "number of series in the paired test", "value": n, "conditions": c},
            {"variable": "series with a zero difference in the paired test", "value": int((x == 0).sum()), "conditions": c},
        ]
        for s in ("lower", "higher"):
            out += [{"variable": f"p-value, one-sided Wilcoxon signed-rank, {tested} {s}", "value": float(p[s][i]), "conditions": c},
                    {"variable": f"Holm-adjusted p-value, one-sided Wilcoxon signed-rank, {tested} {s}",
                     "value": float(adj[s][i]), "conditions": c}]
    return out
