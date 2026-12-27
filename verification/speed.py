# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Speed and bit-identity of TwistTS and TwistGlobal on the electricity data, fitted as
experiments/electricity/methods.py fits them (the last monthly origin, two-year window).

    python verification/speed.py PACKAGE_ROOT OUT.npz {daily|hourly|global}

PACKAGE_ROOT is the directory holding the twist package to time (for example an export of an
earlier commit: git archive v | tar -x -C old). Run it with two roots and compare the forecasts
with np.array_equal. Single thread; results in verification/results/speed.md."""

import os
import sys
import time
import warnings

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg, out, which = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [os.path.abspath(pkg), os.path.join(REPO, "experiments", "electricity")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import twist  # noqa: E402
from common import FREQS, GEF17, load, origins, time_index, window  # noqa: E402
from twist import TwistGlobal, TwistTS  # noqa: E402

assert twist.__file__.startswith(os.path.abspath(pkg)), twist.__file__
DATA = {f: load([os.path.join(REPO, "experiments", "electricity", "data", f"explore_{f}.csv")])
        for f in ("hourly", "daily")}


def ts_case(series, freq, k=-1):
    times, y = DATA[freq][series]
    o = origins(series, times, freq, "monthly")[k]
    tw, yw = window(times, y, freq, o["origin"])
    t_new = time_index(times[o["origin"]:o["origin"] + 1], freq)[0] + np.arange(o["H"])
    return time_index(tw, freq), yw, t_new


res, secs = {}, {}


def ts(name, series, freq, k=-1, **kw):
    t, y, t_new = ts_case(series, freq, k)
    tic = time.time()
    m = TwistTS(periods=kw.pop("periods", FREQS[freq]["periods"]), seed=0, warp="power", **kw).fit(t, y)
    res[name], secs[name] = m.predict(t_new), time.time() - tic


def panel(name, freq, **kw):
    times = DATA[freq][GEF17[0]][0]
    o = origins(GEF17[0], times, freq, "monthly")[-1]
    parts = [(z, *window(*DATA[freq][z], freq, o["origin"])) for z in GEF17]
    t = np.concatenate([time_index(p[1], freq) for p in parts])
    y = np.concatenate([p[2] for p in parts])
    lab = np.concatenate([[p[0]] * len(p[1]) for p in parts])
    t_new = time_index(times[o["origin"]:o["origin"] + 1], freq)[0] + np.arange(o["H"])
    tic = time.time()
    m = TwistGlobal(periods=FREQS[freq]["periods"], seed=0, warp="power", **kw).fit(t, y, lab)
    res[name] = np.array([m.predict(t_new, np.full(len(t_new), z)) for z in GEF17])
    secs[name] = time.time() - tic


warnings.simplefilter("ignore")
if which == "daily":
    for s, sm in [("GEF14", "theta"), ("ME", "whittaker"), ("VIC", "local"), ("CT", "rw"), ("NH", None),
                  ("TOTAL", "ma"), ("RI", "drift"), ("MASS", "lowess")]:
        ts(f"ts_d_{s}_{sm}", s, "daily", smoother=sm)
    ts("ts_d_GEF14_k3", "GEF14", "daily", harmonics=3, periods=(7.0, 365.25))
    panel("gl_d_theta", "daily")
    panel("gl_d_local", "daily", smoother="local")
    panel("gl_d_rw", "daily", smoother="rw")
elif which == "hourly":
    ts("ts_h_GEF14_theta", "GEF14", "hourly")
    ts("ts_h_VIC_whittaker", "VIC", "hourly", smoother="whittaker")
    ts("ts_h_ME_theta_k5", "ME", "hourly", -5)
    ts("ts_h_CT_drift", "CT", "hourly", smoother="drift")
else:
    panel("gl_h_theta", "hourly")
np.savez(out, **res)
print({k: round(v, 1) for k, v in secs.items()}, "total", round(sum(secs.values()), 1))
