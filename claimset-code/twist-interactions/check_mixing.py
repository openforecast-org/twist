# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Checks of mixing_layer.py on two simulated series (seed 20261229), before any comparison:
  1 a power node at d = 1 gives the forecasts of the model without it: Basic, with only the signals that Basic has;
    with the ridge of the package (the weight of 1 + s is shared with its parts) and, with none, by the least-norm solution;
  2 a power node at d = 2 gives those of the square node with the same weights;
  3 square nodes with weights set by hand give the forecasts of a fit on the product columns they span:
    (a) the squares of a + b and a - b against a^2 + b^2 and ab; (b) one square of a + b, a and b first harmonics whose
    second harmonics are in the head, against ab; both with the ridge of the package and with none;
  4 exact slopes against central differences;
  5 Basic of this code against TwistTS.predict."""
import json
import os
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import numpy as np

import mixing_layer as ml
import second_layer as sl
from dgp import SETUP, simulate

out = []


def put(what, value, **cond):
    print(what, cond, f"{value:.3g}", flush=True)
    out.append({"variable": what, "value": float(value), "conditions": cond})


def main():
    from twist import TwistTS
    for freq, kind in (("hourly", "day-year"), ("daily", "week-year")):
        s = SETUP[freq]
        y, _, n = simulate(freq, kind, 0.2, 0.9, 0.02, [20261229, 1])
        t, H = np.arange(len(y), dtype=float), s["H"]
        m = TwistTS(periods=s["lags"][:-1], seed=1).fit(t[:n], y[:n])
        x, sd = sl.Series(y, t, n, s["lags"], m.get_params()), y[:n].std()
        rng, windows = np.random.default_rng(1), [(0, n), (31 * s["per_day"], n + 31 * s["per_day"])]
        far = lambda a, b: np.abs(a - b).max() / sd

        def fc(head, nodes, ridge=1e-6):
            kept, solve, sl.RIDGE = sl.RIDGE, sl.solve, ridge
            try:
                W = np.vstack([head, nodes])
                if not ridge:                               # columns may depend on each other: the least-norm solution
                    sl.solve = lambda G, size: np.linalg.pinv(G[1:, 1:], rcond=1e-11, hermitian=True) @ G[1:, 0]
                return ml.Windows(x.alpha, y, W, windows, H).forecast(np.arange(len(W)), (), len(nodes))
            finally:
                sl.RIDGE, sl.solve = kept, solve
        for signals in ("own", "all"):
            M = ml.Model(x, old.ORDERS[freq], signals)
            head = M.head(x.start)
            w = rng.standard_normal(M.p)
            node = lambda kind, row: M.nodes(ml.Layer(kind, [row], x.start.phi, x.start.s), head[M.at])[0]
            row = lambda d: ml.power_row(0.9 * w / np.abs(w).sum(), d)
            for ridge in (1e-6, 0.0):
                put("largest difference of forecasts, in standard deviations of the series", far(fc(head, node("power", row(1.0)), ridge), fc(head, head[:0], ridge)),
                    check="power node at d = 1 against no node", data=freq, signals=signals, ridge=ridge)
            put("largest difference of forecasts, in standard deviations of the series", far(fc(head, node("power", row(2.0))), fc(head, node("square", w))),
                check="power node at d = 2 against square node", data=freq, signals=signals)
        put("largest difference of forecasts, in standard deviations of the series",
            far(ml.Windows(x.alpha, y, x.rows(x.waves(x.start, x.terms)), windows[:1], H).forecast(np.arange(2 * len(x.terms)))[0], m.predict(t[n:n + H])),
            check="Basic of this code against TwistTS.predict", data=freq, signals="own")
        X, at = head[M.at], [M.inputs.index(r) for r in M.inputs]
        year = 2 * at[-2]                                   # sine of the first yearly harmonic; 0: of the shortest cycle
        a, b = X[0], X[year]
        two = np.array([a + b, a - b]) ** 2
        for ridge in (1e-6, 0.0):
            put("largest difference of forecasts, in standard deviations of the series", far(fc(head, two, ridge), fc(head, np.array([a * a + b * b, a * b]), ridge)),
                check="two square nodes against their two columns", data=freq, ridge=ridge)
            put("largest difference of forecasts, in standard deviations of the series", far(fc(head, two[:1], ridge), fc(head, (a * b)[None], ridge)),
                check="one square node against the product column", data=freq, ridge=ridge)
        T = ml.Training(M, True)
        for kind in ("square", "power"):
            V = rng.standard_normal((2, M.p))
            V = V if kind == "square" else np.array([ml.power_row(0.5 * w / np.abs(w).sum(), d) for w, d in zip(V, (3.0, 0.4))])
            th, kept, sl.RIDGE = ml.Layer(kind, V, x.start.phi + 0.01, x.start.s + 0.2), sl.RIDGE, 1e-12
            g, E = T.normal(T.state(th))[0], 1e-4 * np.eye(V.size + 2 * x.C)
            num = np.array([(T.state(th.moved(e, True))["f"] - T.state(th.moved(-e, True))["f"]) / 2e-4 for e in E])
            sl.RIDGE = kept
            put("largest difference of a slope from central differences, share of the largest slope", np.abs(num + 2 * g).max() / np.abs(num).max(), data=freq, node=kind)
    put("values at the floor of the power", ml.FLOOR_HITS[0])
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
