# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal(smoother='twist'): partial pooling of the trend (trend_pooling=True, the default)
against per-series trends (trend_pooling=False). Simulated data only.

Hourly panels, daily cycle (two harmonics, a shift per series), noise sd 0.3, every series ending
at the panel's end; horizon 48, RMSE per series over h = 1..48, default settings (harmonics='auto').

* common: four long series (40 days) and one short (8 days) sharing a smooth trend curve
  (two slow waves on the panel's span plus a line), each with its own level and amplitude.
  Question: does pooling help the short series?
* unrelated: four long series (40 days), each with its own trend curve (random amplitudes and
  phases). Question: does pooling hurt the long series?

  .venv/bin/python verification/trend_pooling.py REPS OUT.json
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twist import TwistGlobal  # noqa: E402

torch.set_num_threads(1)
N, SHORT, H, SD = 24 * 40, 24 * 8, 48, 0.3


def curve(t, rng):
    """A smooth trend on the panel's span: a line and two slow waves of random phase."""
    a1, a2 = rng.uniform(0.8, 1.5), rng.uniform(0.3, 0.7)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    return (rng.uniform(-1, 1) * t / N + a1 * np.sin(2 * np.pi * t / (1.3 * N) + p1)
            + a2 * np.sin(2 * np.pi * t / (0.6 * N) + p2))


def panel(kind, rep):
    rng = np.random.default_rng(20261221 + rep)
    common = curve(np.arange(N + H, dtype=float), rng)
    lengths = [N] * 4 + ([SHORT] if kind == "common" else [])
    T, Y, S = [], [], []
    for i, n in enumerate(lengths):
        t = np.arange(N - n, N + H, dtype=float)
        trend = common[N - n:] * rng.uniform(0.7, 1.3) if kind == "common" else curve(t, rng)
        season = np.sin(2 * np.pi * (t + 3 * i) / 24) + 0.4 * np.cos(4 * np.pi * (t + 3 * i) / 24)
        T.append(t)
        Y.append(10 + 2 * i + trend + season + SD * rng.standard_normal(len(t)))
        S.append(np.full(len(t), i))
    return T, Y, S


def run(reps):
    out = {}
    for kind in ("common", "unrelated"):
        rows = []
        for rep in range(reps):
            T, Y, S = panel(kind, rep)
            fit = [np.concatenate([v[:-H] for v in w]) for w in (T, Y, S)]
            row = {}
            for pool in (True, False):
                m = TwistGlobal(periods=(24,), warp="power", smoother="twist", trend_pooling=pool).fit(*fit)
                row["pooled" if pool else "separate"] = {
                    "rmse": [float(np.sqrt(np.mean((m.predict(t[-H:], s[-H:]) - y[-H:]) ** 2)))
                             for t, y, s in zip(T, Y, S)],
                    "terms": np.asarray(m.multipliers).tolist(), "lambda": m.lambda_,
                    "lambda_trend": m.lambda_trend_ if pool else None}
            rows.append(row)
            print(kind, rep, {k: np.round(v["rmse"], 3).tolist() for k, v in row.items()}, flush=True)
        summary = {k: np.mean([r[k]["rmse"] for r in rows], axis=0).tolist() for k in ("pooled", "separate")}
        out[kind] = {"reps": rows, "mean_rmse": summary}
        print(kind, "mean RMSE per series", {k: np.round(v, 3).tolist() for k, v in summary.items()}, flush=True)
    return out


if __name__ == "__main__":
    reps, path = int(sys.argv[1]), sys.argv[2]
    result = run(reps)
    with open(path, "w") as f:
        json.dump({"N": N, "short": SHORT, "horizon": H, "noise_sd": SD, "reps": reps, **result}, f, indent=1)
