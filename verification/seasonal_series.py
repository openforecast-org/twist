# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Simulated series shared by the seasonal restart experiments: kink (seasonal_kink.py), year
(t0_movement.py), sea1 and sea2 (noise-free, self_recovery.py), pow<draw> (smooth_warp.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from twist import SeasonalTwist  # noqa: E402
import seasonal_kink  # noqa: E402
import self_recovery  # noqa: E402
import smooth_warp  # noqa: E402
import t0_movement  # noqa: E402

SERIES = ["kink", "year", "sea1", "sea2", "pow0", "pow1", "pow2"]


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
