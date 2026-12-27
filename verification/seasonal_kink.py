# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Experiment: does the seasonal objective have a kink in the start shift t0 when a sampled
time sits exactly on a cycle boundary, and do starts off the sampling grid stop t0 sticking?

Data: the seasonal series of examples/example.py (hourly, 8 weeks, daily warp d = 1.8,
plain weekly sine, noise sd 0.15).

Usage:  python verification/seasonal_kink.py profile
        python verification/seasonal_kink.py fit on|off      (off_grid False / True)
        python verification/seasonal_kink.py summary
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twist import TwistTS  # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), "results")
CFG = dict(periods=[24, 168], harmonics=[3, 2])


def data():
    rng = np.random.default_rng(0)
    rng.normal(size=200)                       # the general example's draws come first
    T, d_day = 24 * 7 * 8, 1.8
    t = np.arange(T, dtype=float)
    u = (t % 24) / 24
    y = (np.sin(2 * np.pi * u ** d_day) + 0.5 * np.cos(4 * np.pi * u ** d_day)
         + 0.6 * np.sin(2 * np.pi * t / 168) + 0.15 * rng.normal(size=T))
    return t, y


def profile():
    """Objective as training sees it (head re-solved) against the weekly t0 near a grid
    point, with the other parameters fixed: one-sided difference quotients at the point."""
    t, y = data()
    base = TwistTS(smoother=None, warp="power", **CFG, n_restarts=1, n_steps=0, lbfgs=False).fit(t, y)
    prep = base._prep_train
    out = []
    for d_week in (0.6, 0.95, 1.0, 1.3):
        for k in (-2.0, 30.0):
            params = {"m": np.array([24.0, 168.0]), "t0": np.array([0.3, k]),
                      "d": np.array([1.8, d_week]), "N": np.array(base.multipliers),
                      "c0": 0.0, "a": np.zeros(len(base.multipliers)), "e": np.zeros(len(base.multipliers))}

            def L(t0w):
                p = dict(params, t0=np.array([0.3, t0w]))
                net = base._net_from_params(p)
                with torch.no_grad():
                    return base._objective(net, prep)[0].item()
            L0 = L(k)
            for h in (1e-2, 1e-4, 1e-6):
                right, left = (L(k + h) - L0) / h, (L0 - L(k - h)) / h
                out.append({"d_week": d_week, "grid_point": k, "h": h, "left_slope": left,
                            "right_slope": right, "local_min": bool(left <= 0 <= right)})
    return {"profile": out}


def fit(arm):
    t, y = data()
    m = TwistTS(smoother=None, warp="power", **CFG, off_grid=(arm == "off"), screen_steps=None).fit(t, y)
    starts = m.start_shifts(t)
    rows = []
    for r, run in zip(m.diagnostics_["restarts"], starts):
        t0 = np.asarray(r["t0"])
        rows.append({"start_t0": run.tolist(), "end_t0": t0.tolist(), "d": np.asarray(r["exponents"]).tolist(),
                     "mse": r["mse"], "on_grid": [bool(abs(v - round(v)) < 1e-6) for v in t0],
                     "start_on_grid": [bool(abs(v - round(v)) < 1e-9) for v in run]})
    return {"arm": arm, "best_restart": m.best_restart_, "restarts": rows}


def summary():
    prof = json.load(open(os.path.join(OUT, "kink_profile.json")))["profile"]
    print("| weekly d | grid point | h | left slope | right slope | local min at grid point |")
    print("|---|---|---|---|---|---|")
    for p in prof:
        print(f"| {p['d_week']} | {p['grid_point']} | {p['h']:.0e} | {p['left_slope']:.3g} | "
              f"{p['right_slope']:.3g} | {p['local_min']} |")
    for arm in ("on", "off"):
        f = os.path.join(OUT, f"kink_fit_{arm}.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        R = r["restarts"]
        start_on = sum(any(x["start_on_grid"]) for x in R)
        end_on = [sum(x["on_grid"][c] for x in R) for c in range(2)]
        ends_d1 = [x for x in R if x["d"][1] < 1]
        best = R[r["best_restart"]]
        print(f"\noff_grid={arm == 'off'}: restarts starting on grid {start_on}/{len(R)}; ending on grid "
              f"daily {end_on[0]}/{len(R)}, weekly {end_on[1]}/{len(R)}; ending on grid with weekly d<1 "
              f"{sum(x['on_grid'][1] for x in ends_d1)}/{len(ends_d1)}; best restart t0={np.round(best['end_t0'], 6)} "
              f"d={np.round(best['d'], 3)} mse={best['mse']:.5f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1]
    if what == "profile":
        json.dump(profile(), open(os.path.join(OUT, "kink_profile.json"), "w"), indent=1)
    elif what == "fit":
        json.dump(fit(sys.argv[2]), open(os.path.join(OUT, f"kink_fit_{sys.argv[2]}.json"), "w"), indent=1)
    else:
        summary()
