# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Experiment: the smooth warp (warp="tan") against the power warp (warp="power").

1. Stuck shifts: the series of verification/seasonal_kink.py (hourly, 8 weeks, daily power
   warp d = 1.8, plain weekly sine), fitted with each warp on default settings: how many of
   20 restarts end with a shift exactly on the sampling grid, and their MSE.
2. Cross-fit: series simulated from each warp (hourly, periods 24 and 168, harmonics 1-3 and
   1-2, random shifts off the grid, random head, noise at 10% of the signal's sd), 3 draws
   per warp; 8 weeks to fit, the next 2 weeks to test. Both warps are fitted to every series
   on default settings; the measure is the out-of-sample MSE over the noise variance.

Usage:  python verification/smooth_warp.py run        (14 fits in parallel)
        python verification/smooth_warp.py summary
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from twist import SeasonalTwist  # noqa: E402
from seasonal_kink import CFG, data as kink_data  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
PERIODS, HARM = [24.0, 168.0], [[1, 2, 3], [1, 2]]
TRUTH = {"power": {"d": [1.8, 0.7]}, "tan": {"k": [0.4, 2.0]}}
T_FIT, T_TEST = 24 * 7 * 8, 24 * 7 * 2


def on_grid(v):
    return bool(abs(v - round(v)) < 1e-6)


def simulate(warp, draw):
    rng = np.random.default_rng(1000 * (warp == "tan") + draw)
    rows = [[n, 0] for n in HARM[0]] + [[0, n] for n in HARM[1]]
    params = {"warp": warp, "m": np.array(PERIODS), "t0": rng.uniform(0, 1, 2) * np.array(PERIODS),
              "N": np.array(rows), "c0": 0.0, "a": rng.normal(size=len(rows)),
              "e": rng.normal(size=len(rows)), **{k: np.array(v) for k, v in TRUTH[warp].items()}}
    t = np.arange(float(T_FIT + T_TEST))
    signal = SeasonalTwist(periods=PERIODS, harmonics=[[]] * 2, warp=warp).set_params(params).predict(t)
    sd = 0.1 * np.std(signal)
    y = signal + sd * rng.normal(size=t.size)
    return t, y, signal, sd ** 2, params


def job(spec):
    torch.set_num_threads(1)
    kind, warp = spec[0], spec[1]
    if kind == "kink":
        t, y = kink_data()
        m = SeasonalTwist(level=None, **CFG, warp=warp, screen_steps=None).fit(t, y)
        rows = [{"end_t0": np.asarray(r["t0"]).tolist(), "shape": np.asarray(r["exponents"]).tolist(),
                 "mse": r["mse"], "on_grid": [on_grid(v) for v in r["t0"]]}
                for r in m.diagnostics_["restarts"]]
        return {"kind": kind, "warp": warp, "best": m.best_restart_, "restarts": rows}
    truth, draw = spec[2], spec[3]
    t, y, signal, noise_var, params = simulate(truth, draw)
    m = SeasonalTwist(level=None, periods=PERIODS, harmonics=HARM, warp=warp, screen_steps=None).fit(t[:T_FIT], y[:T_FIT])
    pred = m.predict(t[T_FIT:])
    return {"kind": kind, "warp": warp, "truth": truth, "draw": draw, "noise_var": noise_var,
            "mse_fit": float(m.diagnostics_["mse"]),
            "mse_test": float(np.mean((y[T_FIT:] - pred) ** 2)),
            "mse_test_signal": float(np.mean((signal[T_FIT:] - pred) ** 2)),
            "true_shape": next(np.asarray(v).tolist() for k, v in params.items() if k in ("d", "k")),
            "true_t0": params["t0"].tolist(),
            "fit_shape": np.asarray(m.report()["exponents"]).tolist(), "fit_t0": m.report()["t0"].tolist()}


def run():
    specs = [("kink", w) for w in ("power", "tan")]
    specs += [("cross", w, truth, draw) for truth in ("power", "tan") for draw in range(3)
              for w in ("power", "tan")]
    with Pool(len(specs)) as pool:
        res = pool.map(job, specs)
    json.dump(res, open(os.path.join(OUT, "smooth_warp.json"), "w"), indent=1)


def summary():
    res = json.load(open(os.path.join(OUT, "smooth_warp.json")))
    print("Stuck shifts (kink series, 20 restarts):")
    print("| warp | daily t0 on grid | weekly t0 on grid | MSE of restarts on grid (weekly), median | "
          "MSE of the others, median | best MSE | best t0 | best shape |")
    print("|---|---|---|---|---|---|---|---|")
    for r in (x for x in res if x["kind"] == "kink"):
        R = r["restarts"]
        on = [x["mse"] for x in R if x["on_grid"][1]]
        off = [x["mse"] for x in R if not x["on_grid"][1]]
        b = R[r["best"]]
        med = lambda v: f"{np.median(v):.5f} ({len(v)})" if v else "- (0)"  # noqa: E731
        print(f"| {r['warp']} | {sum(x['on_grid'][0] for x in R)}/{len(R)} | "
              f"{sum(x['on_grid'][1] for x in R)}/{len(R)} | {med(on)} | {med(off)} | "
              f"{b['mse']:.5f} | {np.round(b['end_t0'], 4).tolist()} | {np.round(b['shape'], 3).tolist()} |")
    print("\nCross-fit: out-of-sample MSE / noise variance (2 test weeks), per draw")
    print("| simulated from | fitted with | draw 0 | draw 1 | draw 2 | in-sample MSE / noise, median |")
    print("|---|---|---|---|---|---|")
    cross = [x for x in res if x["kind"] == "cross"]
    for truth in ("power", "tan"):
        for warp in ("power", "tan"):
            xs = sorted((x for x in cross if x["truth"] == truth and x["warp"] == warp), key=lambda x: x["draw"])
            print(f"| {truth} | {warp} | " + " | ".join(f"{x['mse_test'] / x['noise_var']:.3f}" for x in xs)
                  + f" | {np.median([x['mse_fit'] / x['noise_var'] for x in xs]):.3f} |")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    run() if sys.argv[1] == "run" else summary()
