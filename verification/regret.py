# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Minimax regret over design cells (Savage 1951), for choosing a default among methods compared on
simulated cells. Used by the confirmatory mode of verification/level_trends.py and
verification/harmonics.py.

For method m in cell c, with L[m, c] the mean loss over the cell's series,
    regret[m, c] = L[m, c] / min_k L[k, c]     (1 for the best method of the cell),
and each method is summarised by its maximum and its mean regret over the cells. The Monte Carlo
standard error of each L[m, c] (standard deviation over the cell's series / sqrt(number of series))
is reported as a check that enough series were drawn."""
import numpy as np


def rows(losses, measure, key="method", cell_names=("cell",)):
    """Claimset result rows. losses: {cell (tuple of cell_names values): {method: array of per-series losses}}."""
    out, regret = [], {}
    for cell, by in losses.items():
        cond = dict(zip(cell_names, cell))
        mean = {m: float(np.mean(v)) for m, v in by.items()}
        best = min(mean.values())
        for m, v in by.items():
            v = np.asarray(v, dtype=float)
            c = dict(cond, **{key: m})
            regret.setdefault(m, []).append(mean[m] / best)
            out += [{"variable": f"mean {measure} over the series of the cell", "value": mean[m], "conditions": c},
                    {"variable": f"Monte Carlo standard error of the mean {measure} of the cell",
                     "value": float(v.std(ddof=1) / np.sqrt(len(v))), "conditions": c},
                    {"variable": "number of series in the cell", "value": len(v), "conditions": c},
                    {"variable": f"regret, mean {measure} relative to the lowest of the cell", "value": mean[m] / best,
                     "conditions": c}]
    for m, r in regret.items():
        out += [{"variable": "maximum regret over the cells", "value": float(max(r)), "conditions": {key: m}},
                {"variable": "mean regret over the cells", "value": float(np.mean(r)), "conditions": {key: m}}]
    return out
