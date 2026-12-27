# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Ablations of smoother='twist' (trend clock) on the simulated cells of level_trends.py (RN15 draws,
master seed 20261223). Simulated data only. Results in verification/results/trend_clock_diagnosis.md.

  .venv/bin/python verification/trend_clock_diagnosis.py n48 0,3,6,9,12,15 OUT.json
      -> harmonics [1, 1] (as RN15), [1, 0] (a + b t), [1, 1] with the trend d held at 1, [1, 2], [1, 2] d = 1
  .venv/bin/python verification/trend_clock_diagnosis.py auto CELL OUT.json
      -> harmonics 'auto' (as RN15), ['auto', 0], 'auto' with the trend d held at 1
  .venv/bin/python verification/trend_clock_diagnosis.py leverage
      -> forecast sd of the fitted mean from the noise alone (in noise sds), line + daily cycle + trend clock
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


def leverage():
    def design(t, n, K, d):
        u = t / (2 * n)
        c = [np.ones(len(t)), u, np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24)]
        c += [f(2 * np.pi * k * u ** d) for k in range(1, K + 1) for f in (np.sin, np.cos)]
        return np.column_stack(c)
    for n in (48, 96, 240):
        t, th, out = np.arange(n), np.arange(n, n + 24), []
        for K in (0, 1, 2, 4):
            for d in ((1,) if K == 0 else (1, 4)):
                H, V = design(th, n, K, d), np.linalg.inv(design(t, n, K, d).T @ design(t, n, K, d))
                out.append(f"K{K} d{d} {np.sqrt(np.mean(np.einsum('ij,jk,ik->i', H, V, H))):.2f}")
        print(n, " | ".join(out))


def ablate(mode, cells, out):
    import torch

    import level_trends as L
    import twist.ts as T
    from twist import TwistTS
    L.first.MASTER = 20261223
    torch.set_num_threads(1)
    free = T.SeasonalNet.exponents

    def trend_d_one(self):
        e = torch.exp(self.delta)
        return torch.cat([e[:-1], torch.ones(1, dtype=e.dtype)]) if self.has_trend else e
    variants = ({"default": ([1, 1], False), "K0 (a+bt)": ([1, 0], False), "K1 d=1": ([1, 1], True),
                 "K2": ([1, 2], False), "K2 d=1": ([1, 2], True)} if mode == "n48" else
                {"default": ("auto", False), "trend K0": (["auto", 0], False), "auto d=1": ("auto", True)})
    res = {}
    for c in cells:
        for v, (h, fix) in variants.items():
            T.SeasonalNet.exponents = trend_d_one if fix else free
            r = []
            for rep in range(50):
                t, y, _, th, yh = L.series(c, rep)
                m = TwistTS(periods=[24], warp="power", smoother="twist", harmonics=h, seed=rep).fit(t, y)
                r.append(float(np.sqrt(np.mean((m.predict(th) - yh) ** 2)) / np.sqrt(np.mean(np.diff(y) ** 2))))
                if v == "default" and mode == "auto":
                    print("  ", rep, round(r[-1], 2), m.term_labels, round(m.level_["d"], 2), flush=True)
            res[f"{L.CELLS[c]}|{v}"] = r
            print(L.CELLS[c], v, "mean", round(np.mean(r), 3), "max", round(max(r), 2), flush=True)
    with open(out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    if sys.argv[1] == "leverage":
        leverage()
    else:
        ablate(sys.argv[1], [int(c) for c in sys.argv[2].split(",")], sys.argv[3])
