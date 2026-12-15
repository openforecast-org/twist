# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Experiment: restarts of SeasonalTwist fail mostly by putting a clock's exponent on the
wrong side of 1. Do starting exponents on both sides of 1, and a flip step after the
restarts, make fits with few restarts succeed?

Arms (power warp, default settings otherwise):
  A  every restart starts at d = 1 (the current behaviour)
  B  exponent_starts=(0.9, 1.1)
  C  exponent_starts=(0.6, 1.6)
  D  exponent_starts=(0.9, 1.1), flip_exponents=True
Series: kink (verification/seasonal_kink.py), year (verification/t0_movement.py), sea1 and
sea2 (noise-free, verification/self_recovery.py), pow0..2 (verification/smooth_warp.py).
Per arm and series: one fit with 20 restarts (per-restart success; not for D, whose
restarts are those of B) and five fits with 4 restarts, seeds 0..4 (fit success).
Success: sea1, sea2: every exponent within 0.05 of the truth; year: MSE within 1% of the
best found by any arm, exponents within 0.05 and shifts within 1% of the period; kink and
pow: MSE within 1% of the best found by any arm.

Usage:  python verification/exponent_starts.py run
        python verification/exponent_starts.py summary
"""
import json
import math
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from twist import SeasonalTwist  # noqa: E402
import seasonal_kink  # noqa: E402
import self_recovery  # noqa: E402
import smooth_warp  # noqa: E402
import t0_movement  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
SERIES = ["kink", "year", "sea1", "sea2", "pow0", "pow1", "pow2"]
ARMS = {"A": {}, "B": {"exponent_starts": (0.9, 1.1)}, "C": {"exponent_starts": (0.6, 1.6)},
        "D": {"exponent_starts": (0.9, 1.1), "flip_exponents": True}}
SMALL_R, SEEDS = 4, range(5)


def series(name):
    """t, y, model config, true parameters (or None)."""
    if name == "kink":
        t, y = seasonal_kink.data()
        return t, y, dict(seasonal_kink.CFG), None
    if name == "year":
        t, y = t0_movement.simulate()
        truth = {"m": np.array(t0_movement.PERIODS), "t0": t0_movement.TRUE["t0"], "d": t0_movement.TRUE["d"]}
        return t, y, dict(periods=t0_movement.PERIODS, harmonics=t0_movement.HARM), truth
    if name.startswith("sea"):
        params, t, cfg = self_recovery.seasonal_truth(name)
        y = SeasonalTwist(periods=[1]).set_params(params).predict(t)
        return t, y, cfg, params
    t, y, _, _, params = smooth_warp.simulate("power", int(name[-1]))
    t, y = t[:smooth_warp.T_FIT], y[:smooth_warp.T_FIT]
    return t, y, dict(periods=smooth_warp.PERIODS, harmonics=smooth_warp.HARM), params


def record(mse, d, t0, truth):
    row = {"mse": float(mse), "d": np.asarray(d).tolist(), "t0": np.asarray(t0).tolist()}
    if truth is not None:
        m_ = np.asarray(truth["m"], dtype=float)
        row["d_ok"] = bool(np.max(np.abs(np.asarray(d) - truth["d"])) < 0.05)
        err = np.abs((np.asarray(t0) - truth["t0"] + m_ / 2) % m_ - m_ / 2)
        row["t0_ok"] = bool(np.all(err < 0.01 * m_))
    return row


def job(spec):
    torch.set_num_threads(1)
    name, arm = spec
    t, y, cfg, truth = series(name)
    out = {"series": name, "arm": arm}
    if arm != "D":
        tic = time.time()
        m = SeasonalTwist(**cfg, **ARMS[arm]).fit(t, y)
        out["seconds_20"] = time.time() - tic
        out["restarts"] = [record(r["mse"], r["exponents"], r["t0"], truth) for r in m.diagnostics_["restarts"]]
    small = []
    for seed in SEEDS:
        tic = time.time()
        m = SeasonalTwist(**cfg, **ARMS[arm], n_restarts=SMALL_R, seed=seed).fit(t, y)
        p = m.get_params()
        row = record(m.diagnostics_["mse"], p["d"], p["t0"], truth)
        row["seconds"] = time.time() - tic
        row["flips_kept"] = sum(f["kept"] for f in m.diagnostics_.get("flips", []))
        small.append(row)
    out["small"] = small
    return out


def run():
    specs = [(s, a) for s in SERIES for a in ARMS]
    with Pool(len(specs)) as pool:
        res = pool.map(job, specs)
    json.dump(res, open(os.path.join(OUT, "exponent_starts.json"), "w"), indent=1)


def needed(p):
    if p >= 1:
        return 1
    return "inf" if p <= 0 else math.ceil(math.log(0.05) / math.log(1 - p))


def summary():
    res = json.load(open(os.path.join(OUT, "exponent_starts.json")))
    print("| series | arm | successful restarts (of 20) | restarts for 95% | "
          f"successful fits with {SMALL_R} restarts (of {len(SEEDS)}) | flips kept | seconds per fit |")
    print("|---|---|---|---|---|---|---|")
    for name in SERIES:
        arms = [r for r in res if r["series"] == name]
        best = min(x["mse"] for r in arms for x in r.get("restarts", []) + r["small"])

        def ok(x):
            if name.startswith("sea"):
                return x["d_ok"]
            good = x["mse"] <= 1.01 * best
            return good and x["d_ok"] and x["t0_ok"] if name == "year" else good
        for r in sorted(arms, key=lambda r: r["arm"]):
            R = r.get("restarts")
            per = f"{sum(map(ok, R))}/{len(R)}" if R else "(as B)"
            need = needed(sum(map(ok, R)) / len(R)) if R else ""
            S = r["small"]
            print(f"| {name} | {r['arm']} | {per} | {need} | {sum(map(ok, S))}/{len(S)} | "
                  f"{sum(x['flips_kept'] for x in S)} | {np.mean([x['seconds'] for x in S]):.0f} |")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    run() if sys.argv[1] == "run" else summary()
