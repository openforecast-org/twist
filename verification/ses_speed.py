# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""CPU time of TwistTS and TwistGlobal fits with smoother "theta" (the SSOE theta of 0.31.0),
"theta_msoe" (the Whittaker theta of 0.30.x) and "ses", on simulated series, one process, one
thread. Also the level alone (one smoothing of y) on the hourly series. Simulated data only.

Series (seeds fixed here, not those of any confirmatory plan):
* hourly: two years (17532 h) of verification/level_lambda.py, cell walk/white, rep 0, master
  seed 20261228; periods (24, 168, 8766), harmonics ["auto", "auto", 3];
* daily: three years (1096 days), level a random walk (step sd 0.1) plus 0.01 per day, a weekly
  cycle (2 harmonics) and a yearly one (2 harmonics), noise sd 1; periods (7, 365.25), harmonics
  ["auto", 3];
* panel: TwistGlobal, 5 hourly series of 8 weeks (random-walk levels, a shared daily and weekly
  shape with series' own phases and scales), periods (24, 168), harmonics "auto".
Forecast RMSE over the next 168 h (hourly, panel) or 28 days (daily) is printed beside, one
series each: an illustration, not an evaluation.

Usage: nice -n 19 .venv/bin/python verification/ses_speed.py   -> verification/results/ses_speed.md"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
torch.set_num_threads(1)

import twist  # noqa: E402
from twist import TwistGlobal, TwistTS  # noqa: E402
from twist.level import first_pass_columns, fit_level, ses_fit  # noqa: E402

ARMS = ("theta", "theta_msoe", "ses")


def hourly():
    import level_lambda
    t, y, *_ = level_lambda.simulate(2, 0, level_lambda.N + 168, master=20261228)
    return t, y, level_lambda.N, (24, 168, 8766), ["auto", "auto", 3]


def daily():
    rng = np.random.default_rng(20261228)
    n = 1096 + 28
    t = np.arange(n, dtype=float)
    level = 50 + 0.01 * t + np.cumsum(rng.normal(0, 0.1, n))
    cyc = sum(a * np.sin(2 * np.pi * k * t / m + p) for m, k, a, p in
              ((7, 1, 2.0, 0.4), (7, 2, 1.0, 1.0), (365.25, 1, 5.0, 0.3), (365.25, 2, 2.0, 2.0)))
    return t, level + cyc + rng.normal(0, 1, n), 1096, (7, 365.25), ["auto", 3]


def panel():
    rng = np.random.default_rng(20261229)
    n, S = 24 * 7 * 8, 5
    t = np.arange(n + 168, dtype=float)
    T, Y, L = [], [], []
    for s in range(S):
        level = 10 + s + np.cumsum(rng.normal(0, 0.05, len(t)))
        y = level + (1 + 0.2 * s) * (np.sin(2 * np.pi * (t + 2 * s) / 24) + 0.5 * np.cos(2 * np.pi * t / 168)) \
            + rng.normal(0, 0.3, len(t))
        T.append(t), Y.append(y), L.append(np.full(len(t), s))
    return np.array(T), np.array(Y), np.array(L), n


def cpu(f):
    start = time.process_time()
    out = f()
    return out, time.process_time() - start


def main():
    lines = ["# Speed of smoother 'theta' (SSOE, 0.31.0), 'theta_msoe' and 'ses' (simulated)", "",
             f"twist {twist.__version__}, `verification/ses_speed.py` (design in its docstring). CPU seconds "
             "(`time.process_time`), one process, one thread per library, nice 19, one fit each.", "",
             "| series | smoother | CPU s of the fit | ratio to theta_msoe | forecast RMSE | alpha | lambda | slope |",
             "|---|---|---|---|---|---|---|---|"]
    for name, make in (("hourly, 2 years", hourly), ("daily, 3 years", daily)):
        t, y, n, periods, harmonics = make()
        out = {}
        for arm in ARMS:
            m, sec = cpu(lambda: TwistTS(periods=periods, harmonics=harmonics, smoother=arm).fit(t[:n], y[:n]))
            rmse = float(np.sqrt(np.mean((m.predict(t[n:]) - y[n:]) ** 2)))
            out[arm] = sec
            lv = m.level_
            lines.append(f"| {name} | {arm} | {sec:.1f} | {{{arm}}} | {rmse:.3f} | {lv.get('alpha', float('nan')):.4g} | "
                         f"{lv.get('lambda', float('nan')):.4g} | {lv.get('slope', 0.0):.3g} |")
            print(lines[-1], flush=True)
        for arm in ARMS:
            lines = [x.replace(f"{{{arm}}}", f"{out[arm] / out['theta_msoe']:.2f}") if x.startswith(f"| {name} |") else x
                     for x in lines]
        if name.startswith("hourly"):
            _, s_ses = cpu(lambda: ses_fit(t[:n], y[:n], "theta", first_pass_columns(t[:n], periods)))
            _, s_msoe = cpu(lambda: fit_level(t[:n] + 1e-9 * np.pi, y[:n], "theta", periods=periods))  # no cache hit
            level_line = (f"Level alone on the hourly series (one smoothing of y): `ses_fit` with drift and the "
                          f"first-pass columns (the REML set) {s_ses:.2f} s; `fit_level(trend='theta')` (REML, "
                          f"12-per-period harmonics) {s_msoe:.2f} s.")
    T, Y, L, n = panel()
    tr, yr, sr = (a[:, :n].ravel() for a in (T, Y, L))
    th, yh, sh = (a[:, n:].ravel() for a in (T, Y, L))
    out = {}
    for arm in ARMS:
        g, sec = cpu(lambda: TwistGlobal(periods=(24, 168), harmonics="auto", smoother=arm).fit(tr, yr, sr))
        rmse = float(np.sqrt(np.mean((g.predict(th, sh) - yh) ** 2)))
        out[arm] = sec
        lines.append(f"| TwistGlobal, 5 x 8 weeks | {arm} | {sec:.1f} | {{{arm}}} | {rmse:.3f} | | | |")
        print(lines[-1], flush=True)
    for arm in ARMS:
        lines = [x.replace(f"{{{arm}}}", f"{out[arm] / out['theta_msoe']:.2f}") for x in lines]
    lines += ["", level_line]
    path = os.path.join(HERE, "results", "ses_speed.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
