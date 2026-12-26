# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Validation of restart screening in TwistTS: screened fits (screen_steps=200,
n_finish=2, the defaults) against full fits (screen_steps=None) from the same 20 starts.

The settings were chosen on verification/screening.py (seeds 0-2); here the seeds are 10-12
and the pow series are new draws. Also Taylor's half-hourly demand (experiments/taylor),
matched cut-off K = 1, 3, 7, on levels and first differences, seed 0.

Usage:  python verification/screening_compare.py run       (needs fcompdata for Taylor)
        python verification/screening_compare.py summary
"""
import json
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (os.path.join(HERE, "..", "experiments", "taylor"), HERE, os.path.join(HERE, "..")):
    sys.path.insert(0, d)
from twist import TwistTS  # noqa: E402
from seasonal_series import series  # noqa: E402

FILE = os.path.join(HERE, "results", "screening_compare.json")
ARMS = {"full": {"screen_steps": None}, "screened": {}}
SIM = ["kink", "year", "sea1", "sea2", "pow3", "pow4", "pow5"]
WORKERS = 28


def job(spec):
    torch.set_num_threads(1)
    kind, name, seed, arm = spec
    out = {"kind": kind, "name": name, "seed": seed, "arm": arm}
    if kind == "sim":
        t, y, cfg, _ = series(name)
        tic = time.time()
        m = TwistTS(smoother=None, warp="power", **cfg, seed=seed, **ARMS[arm]).fit(t, y)
        out["seconds"] = time.time() - tic
        out.update(mse=float(m.diagnostics_["mse"]), var=float(np.var(y)), d=m.get_params()["d"].tolist())
        return out
    import curve_taylor as C
    K, target = name
    x, xx = C.R.load()
    info = {}

    def fit(t, y, tn):
        tic = time.time()
        m = TwistTS(smoother=None, warp="power", periods=[C.R.DAY, C.R.WEEK], harmonics=C.harmonics(K), seed=seed, **ARMS[arm]).fit(t, y)
        info.update(seconds=time.time() - tic, mse=float(m.diagnostics_["mse"]), var=float(np.var(y)),
                    d=m.get_params()["d"].tolist())
        return m.predict(t), m.predict(tn)
    _, fc = C.R.forecast_on(target, fit, x)
    out.update(info, holdout_rmse=float(C.R.rmse(fc, xx)), name=f"taylor K={K} {target}")
    return out


def run():
    jobs = [("taylor", (K, g), 0, a) for K in (7, 3, 1) for g in ("y", "dy") for a in ARMS]
    jobs += [("sim", s, seed, a) for s in ["year"] + [x for x in SIM if x != "year"]
             for seed in (10, 11, 12) for a in ARMS]
    res = []
    with Pool(WORKERS) as pool:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(r)
            json.dump(res, open(FILE, "w"), indent=1)


def summary():
    res = json.load(open(FILE))
    key = lambda r: (r["kind"], r["name"], r["seed"])  # noqa: E731
    full = {key(r): r for r in res if r["arm"] == "full"}
    scr = {key(r): r for r in res if r["arm"] == "screened"}
    print("| series | seed | MSE full | MSE screened | ratio | seconds full | seconds screened | speed-up | holdout RMSE full / screened |")
    print("|---|---|---|---|---|---|---|---|---|")
    worse, speed = 0, []
    for k in sorted(full, key=str):
        if k not in scr:
            continue
        a, b = full[k], scr[k]
        # noise-free series: MSE at rounding level counts as equal
        tiny = 1e-8 * a["var"]
        ratio = 1.0 if max(a["mse"], b["mse"]) < tiny else b["mse"] / max(a["mse"], 1e-300)
        worse += ratio > 1.01
        speed.append(a["seconds"] / b["seconds"])
        hold = f"{a['holdout_rmse']:.1f} / {b['holdout_rmse']:.1f}" if "holdout_rmse" in a else ""
        print(f"| {k[1]} | {k[2]} | {a['mse']:.6g} | {b['mse']:.6g} | {ratio:.4f} | {a['seconds']:.0f} | "
              f"{b['seconds']:.0f} | {speed[-1]:.1f} | {hold} |")
    print(f"\n{len(speed)} pairs; screened more than 1% worse: {worse}; median speed-up {np.median(speed):.1f} "
          f"(range {min(speed):.1f} to {max(speed):.1f})")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else summary()
