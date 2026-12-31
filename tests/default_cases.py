# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Simulated fits whose forecasts must not change when a new option is added (bit for bit).

tests/data/default_cases.npz: the cases with given harmonics (ts1, ts2, ts3, gl1) as run by
version 0.28.0 (commit fd6985a), before smoother='twist' existed; those with harmonics="auto" (ts0,
ts4, ts5) as run by 0.33.0, whose search trains with exact derivatives; gl0 and gl2 as run by 0.35.0,
which merges rows (panel._merge_rows; with TwistGlobal._merge = False they are still those of 0.28.0
and 0.33.0). test_twist_trend.py compares the current package with it.
The cases use warp="power", the default of those versions, except ts3 (warp="tan"), which is as run
by 0.38.0: 0.37.0 centred the waves, which moved c0 and nothing else beyond rounding, and 0.38.0
moved the zero of the clock by half a period, which changed the signs of the coefficients of the
odd harmonics and nothing else beyond rounding.
Regenerate only on purpose (a change that is meant to alter these fits), and say so in NEWS:

    PYTHONPATH=<checkout of the reference version> python tests/default_cases.py <out.npz>"""

import sys

import numpy as np
import torch


def compute():
    from twist import TwistGlobal, TwistTS
    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    t = np.arange(24 * 7 * 6, dtype=float)
    y = 5 + 0.01 * t + np.sin(2 * np.pi * t / 24) + 0.5 * np.cos(2 * np.pi * t / 168) + 0.2 * rng.standard_normal(len(t))
    h = np.arange(t[-1] + 1, t[-1] + 49)
    out = {}
    cases = [dict(smoother="theta_msoe"), dict(smoother=None, harmonics=[2, 1]), dict(smoother="rw", harmonics=[2, 1]),
             dict(smoother="lowess", harmonics=[2, 1], warp="tan"), dict(smoother="theta_msoe", harmonics="auto"),
             dict(smoother=None, harmonics=["auto", 1], alias_penalty=0.1)]
    for i, kw in enumerate(cases):
        m = TwistTS(periods=(24, 168), n_restarts=3, n_steps=150, screen_steps=50, **{"warp": "power", **kw}).fit(t, y)
        out[f"ts{i}"] = np.r_[m.predict(np.r_[t, h]), m.coef_.numpy()]
    ts, ys, ss = [], [], []
    for s in range(3):
        tt = np.arange(24 * 7 * 5, dtype=float)
        ts.append(tt)
        ss.append(np.full(len(tt), s))
        ys.append(10 + s + 0.005 * s * tt + np.sin(2 * np.pi * (tt + 3 * s) / 24) + 0.3 * np.cos(2 * np.pi * tt / 168)
                  + 0.2 * rng.standard_normal(len(tt)))
    T, Y, S = map(np.concatenate, (ts, ys, ss))
    for i, kw in enumerate([dict(smoother="theta_msoe", harmonics=[2, 1]), dict(smoother="rw", harmonics=[1, 1]),
                            dict(harmonics="auto", smoother=None)]):
        g = TwistGlobal(periods=(24, 168), warp="power", **kw).fit(T, Y, S)
        out[f"gl{i}"] = g.predict(np.r_[T, h, h], np.r_[S, np.zeros(48), np.ones(48)])
    return out


if __name__ == "__main__":
    np.savez(sys.argv[1], **compute())
