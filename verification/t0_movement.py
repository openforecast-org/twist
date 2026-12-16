# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""How far do the seasonal start shifts t0 move during training, and are known shifts
recovered?  Simulated hourly series, two years, daily / weekly / yearly warped clocks
(d != 1 everywhere, so every t0 changes the fit and is identified modulo its period).

Usage:  python verification/t0_movement.py ARM      (ARM: a label; extra SeasonalTwist
                                                     keyword arguments as key=value)
        python verification/t0_movement.py summary
"""
import json
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twist import SeasonalTwist  # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), "results")
PERIODS = [24.0, 168.0, 8766.0]
TRUE = {"t0": np.array([5.0, 100.0, 2190.0]), "d": np.array([1.6, 0.7, 1.5])}
HARM = [[1, 2], [1, 2], [1, 2]]


def simulate():
    rows = [[n if c == k else 0 for c in range(3)] for k in range(3) for n in HARM[k]]
    rng = np.random.default_rng(11)
    params = {"m": np.array(PERIODS), "t0": TRUE["t0"], "d": TRUE["d"], "N": np.array(rows),
              "c0": 0.0, "a": rng.normal(0, 1, len(rows)), "e": rng.normal(0, 1, len(rows))}
    t = np.arange(2 * 8766.0)
    y = SeasonalTwist(periods=[1]).set_params(params).predict(t)
    return t, y + 0.1 * np.std(y) * rng.normal(size=t.size)


def circ(a, b, m):
    d = np.remainder(np.asarray(a) - np.asarray(b), m)
    return np.minimum(d, m - d)


def run(arm, kw):
    t, y = simulate()
    tic = time.time()
    m = SeasonalTwist(level=None, periods=PERIODS, harmonics=HARM, **{"screen_steps": None, **kw}).fit(t, y)
    starts = m.start_shifts(t)
    rows = []
    for r, s in zip(m.diagnostics_["restarts"], starts):
        mid, end = np.asarray(r["before_polish"]["t0"]), np.asarray(r["t0"])
        rows.append({"start": s.tolist(), "after_adam": mid.tolist(), "end": end.tolist(),
                     "moved_adam": np.abs(mid - s).tolist(), "moved_total": np.abs(end - s).tolist(),
                     "t0_error": circ(end, TRUE["t0"], np.array(PERIODS)).tolist(),
                     "d": np.asarray(r["exponents"]).tolist(), "mse": r["mse"]})
    out = {"arm": arm, "kwargs": kw, "seconds": time.time() - tic, "best": m.best_restart_,
           "noise_var": float((0.1 * np.std(y)) ** 2), "restarts": rows}
    json.dump(out, open(os.path.join(OUT, f"t0_{arm}.json"), "w"), indent=1)


def summary():
    names = ["daily", "weekly", "yearly"]
    for f in sorted(os.listdir(OUT)):
        if not (f.startswith("t0_") and f.endswith(".json")):
            continue
        r = json.load(open(os.path.join(OUT, f)))
        R = r["restarts"]
        A, T = np.array([x["moved_adam"] for x in R]), np.array([x["moved_total"] for x in R])
        E, D = np.array([x["t0_error"] for x in R]), np.array([x["d"] for x in R])
        mse = np.array([x["mse"] for x in R])
        b = r["best"]
        print(f"\n== arm {r['arm']} {r['kwargs']}  ({r['seconds']:.0f} s), noise variance {r['noise_var']:.4g}")
        print("| clock | moved in Adam: median / max (h) | moved in total: median / max (h) | "
              "best restart: t0 error (h), d (true) | restarts with t0 error < 1% of period |")
        print("|---|---|---|---|---|")
        for c, nm in enumerate(names):
            ok = int((E[:, c] < 0.01 * PERIODS[c]).sum())
            print(f"| {nm} | {np.median(A[:, c]):.2f} / {A[:, c].max():.2f} | {np.median(T[:, c]):.2f} / "
                  f"{T[:, c].max():.2f} | {E[b, c]:.2f}, {D[b, c]:.3f} ({TRUE['d'][c]}) | {ok}/{len(R)} |")
        print(f"best-restart MSE {mse[b]:.5g}; median MSE {np.median(mse):.5g}; "
              f"restarts with all three t0 within 1% of period and MSE < 1.1 x noise: "
              f"{int(((E < 0.01 * np.array(PERIODS)).all(1) & (mse < 1.1 * r['noise_var'])).sum())}/{len(R)}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        kw = {}
        for a in sys.argv[2:]:
            k, v = a.split("=")
            kw[k] = json.loads(v)
        os.makedirs(OUT, exist_ok=True)
        run(sys.argv[1], kw)
