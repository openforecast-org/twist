# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Checks of second_layer.py against the package and against the earlier solve, one series per frequency. Differences
of forecasts are the largest over the test origins, divided by the RMSSE scale.

Usage: python check_layers.py      Writes the numbers to $CLAIMSET_RESULTS.
"""
import json
import os
import warnings
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import numpy as np
import rank_one_prototype as r1
import second_layer as sl
from dgp import ORIGINS, SETUP, STEP, simulate


def main():
    import torch
    from twist import TwistTS
    from twist.ts import _warp_tan
    torch.set_num_threads(1)
    out = []

    def put(what, freq, value):
        print(freq, what, f"{value:.3g}", flush=True)
        out.append({"variable": what, "value": float(value), "conditions": {"data": freq}})
    u = np.linspace(0, 1, 1001)[:-1]
    far = max(np.abs(sl.moebius(np.exp(2j * np.pi * u), (k - 1) / (k + 1)) - np.exp(2j * (_warp_tan(torch.tensor(np.pi * (u - 0.5)), k).numpy() + np.pi / 2))).max()
              for k in (0.1, 0.5, 1.0, 3.0, 10.0))
    put("warp as Moebius map against the package, largest difference", "all", far)
    for freq in SETUP:
        s = SETUP[freq]
        y, _, n = simulate(freq, "week-year", 0.06, 0.5, 0.02, [7, 7])
        t, H, scale = np.arange(len(y), dtype=float), s["H"], np.sqrt(np.mean(np.diff(y[:n]) ** 2))
        m = TwistTS(periods=s["lags"][:-1], seed=1).fit(t[:n], y[:n])
        p = m.get_params()
        x = sl.Series(y, t, n, s["lags"], p)
        test = [(j * STEP * s["per_day"], n + j * STEP * s["per_day"]) for j in range(ORIGINS)]
        nodes = [new.node(freq, a, b, 1, sign, h) for a, b, h in new.PAIRS[freq] for sign in (1, -1)]
        plain = sl.Layers(x.start.phi, x.start.s, nodes)
        # the same model as cross terms of the package: every harmonic q of a node is the term q (a + sign b)
        rows = x.terms + x.year + [tuple(q * (v[2] if c == v[0] else v[3] if c == v[1] else 0) for c in range(x.C))
                                   for v in nodes for q in range(1, v[4] + 1)]
        K = len(rows)
        par = {"warp": "tan", "m": np.array(s["lags"]), "k": np.exp(x.start.s), "t0": (x.start.phi - 0.5) * np.array(s["lags"]),
               "N": np.array(rows), "c0": 0.0, "a": np.zeros(K), "e": np.zeros(K)}
        cross = TwistTS(periods=s["lags"], harmonics=1).set_params(par)
        # sines, then centred cosines; terms with an odd sum of multipliers have the other sign in the package (second_layer.py, CLOCKS)
        P = r1.base_waves(cross, t) * np.tile((-1.0) ** np.array(rows).sum(1), 2)
        W = x.columns(plain, x.terms + x.year)
        gap = np.concatenate([W[0::2].T - P[:, :K], (W[1::2].T - P[:, K:]) - (W[1::2].T - P[:, K:]).mean(0)], axis=1)
        put("columns at shapes 1 against cross terms of the package, up to a constant", freq, np.abs(gap).max())
        solver, fc = sl.Windows(x.alpha, y, W, test, H), []
        mine = solver.forecast(np.arange(len(W)))
        for lo, o in test:                                                  # slow and separate: r1's filter and forecast
            E = r1.one_step(x.alpha, np.column_stack([y[lo:o], P[lo:o]]))
            G = E.T @ E / len(E)
            c = np.linalg.solve(G[1:, 1:] + sl.RIDGE * np.diag(np.tile(np.diag(G)[1:].reshape(2, K).sum(0), 2)), G[1:, 0])
            fc.append(r1.forecast(x.alpha, t[lo:o], y[lo:o], t[o:o + H], P[lo:o], P[o:o + H], c))
        put("forecasts at shapes 1 against the cross-term fit, same solve", freq, np.abs(mine - fc).max() / scale)
        held = TwistTS(periods=s["lags"], harmonics=0, cross_terms=[{c: v for c, v in enumerate(r) if v} for r in rows],
                       n_restarts=1, n_steps=0, lbfgs=False, screen_steps=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            held.fit(t[:n], y[:n], start={k: v for k, v in par.items()})
        put("package fit of these cross terms with clocks held: alpha less that of A", freq, held.level_["alpha"] - x.alpha)
        own = sl.Windows(held.level_["alpha"], y, W, test[:1], H).forecast(np.arange(len(W)))[0]
        put("forecasts at shapes 1 against the package fit with clocks held", freq, np.abs(own - held.predict(t[n:n + H])).max() / scale)
        # Fa against the earlier study
        got = new.forecasts(x, freq, {"W2 k=1": plain}, test, H)[0]
        before, sets = old.Solver(m, freq, len(y)), old.subsets(freq)
        both = [before.window(y, lo, o, [sets[0], sets[-1]])[0] for lo, o in test]
        for i, a in enumerate(("A", "Fa")):
            put(f"forecasts of {a} against simulate.py", freq, np.abs(got[a] - [b[i][0] for b in both]).max() / scale)
        # slopes of the objective against finite differences, all parameters free
        rng = np.random.default_rng(1)
        th = sl.Layers(x.start.phi, x.start.s + 0.1, nodes, rng.normal(0, 0.5, (len(nodes), 2)),
                       {(i, b): rng.normal(0, 0.3, 2) for i in range(x.C - 1) for b in range(i + 1, x.C)})
        free = (new.names("S", range(len(nodes))) + new.names("phi", range(x.C), False) + new.names("s", range(x.C), False)
                + [("mod", i, (b, j)) for i, b in th.mod for j in (0, 1)])
        problem = sl.Training(x, x.terms + x.year, th, free)
        st = problem.state(th)
        g = -2 * problem.inverse_rows(st, problem.slopes(st))[0] @ np.r_[1.0, -st["c"]]
        num = np.array([(problem.state(th.add(free, h))["f"] - problem.state(th.add(free, -h))["f"]) / 2e-5 for h in 1e-5 * np.eye(len(free))])
        put("slopes of the objective against finite differences, largest relative error", freq, np.abs(g - num).max() / np.abs(num).max())
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
