# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal(smoother='twist') with series that end at different times: the trend clock is on
the panel's calendar and frozen for every series at its own last observed time."""

import numpy as np
import pytest
import torch

from twist import TwistGlobal

from test_twist_trend import global_panel

DAY = 24
SPANS = [(0, 20 * DAY), (5 * DAY, 16 * DAY), (0, 12 * DAY)]      # first time and end (excluded) of every series


def ragged_panel():
    """Hourly: a common line and slow wave, a daily cycle; every series on its own SPANS."""
    rng = np.random.default_rng(8)
    T, Y, S = [], [], []
    for i, (first, stop) in enumerate(SPANS):
        t = np.arange(first, stop, dtype=float)
        trend = 20 + 3 * i + 0.003 * t + 1.2 * np.sin(2 * np.pi * t / (28 * DAY))
        T.append(t)
        Y.append(trend + np.sin(2 * np.pi * (t + 2 * i) / DAY) + 0.2 * rng.standard_normal(len(t)))
        S.append(np.full(len(t), i))
    return [np.concatenate(v) for v in (T, Y, S)]


def test_equal_ends_as_before():
    """Series of 10 and 20 days that end together: the numbers of version 0.33.2."""
    T, _, S, fit = global_panel([10 * DAY, 20 * DAY])
    model = TwistGlobal(periods=(24,), warp="power", harmonics=[2, 3], smoother="twist", trend_slope="half").fit(*fit)
    now = np.concatenate([model.predict(t, s) for t, s in zip(T, S)])[[239, 287, 767, 815]]   # ends and 48 ahead
    np.testing.assert_allclose(model.get_params()["d"], [1.0910428407152082], rtol=1e-10)
    np.testing.assert_allclose(model.own_, [[31.193640407993158, -8.486908389172692],
                                            [25.124572330290977, -6.238087419053969]], rtol=1e-10)
    np.testing.assert_allclose(now, [19.99917944447571, 19.845474210209833, 23.607909056196625, 23.449939041282406],
                               rtol=1e-10)


@pytest.mark.parametrize("pooling, slope, harmonics", [(True, "full", "auto"), (True, "half", [2, 4]),
                                                       (False, "half", [2, 4])])
def test_frozen_at_own_end(pooling, slope, harmonics):
    """A panel with different ends fits and predicts; for the fitted parameters the trend waves of
    a series are constant from its own end on and its line has the slope factor * b_i there."""
    t, y, s = ragged_panel()
    model = TwistGlobal(periods=(24,), harmonics=harmonics, smoother="twist", trend_pooling=pooling,
                        trend_slope=slope).fit(t, y, s)
    factor = {"full": 1.0, "half": 0.5}[slope]
    assert np.sqrt(np.mean((model.predict(t, s) - y) ** 2)) < 0.35                  # noise sd 0.2
    M, K = 2.0 * 20 * DAY, 2 * len(model._trend_k)
    for i, (first, stop) in enumerate(SPANS):
        end, level = stop - 1.0, model.level_[i]
        assert (level["start"], level["M"], level["end"]) == (0.0, M, end)          # one calendar, own end
        ahead = end + np.arange(0.0, 15 * DAY)                                      # past the panel's end too
        rows = np.full(len(ahead), i)
        prep = {"t": torch.tensor(ahead), "series": torch.as_tensor(rows),
                "linear": torch.tensor(model._linear(ahead, rows, factor))}
        W = model._waves(prep).numpy()
        assert np.all(W[:, 1:K + 1] == W[0, 1:K + 1])
        np.testing.assert_allclose(np.diff(W[:, 0]), factor / M, rtol=0, atol=1e-14)
        assert W[0, 0] == end / M
        # so forecasts one cycle apart differ by the line alone
        f = model.predict(ahead, rows)
        np.testing.assert_allclose(f[DAY:] - f[:-DAY], factor * model.scale_[i] * model.slope_[i] * DAY,
                                   rtol=0, atol=1e-10)
        # before its end the waves are those of the calendar clock
        inside = np.arange(first, stop, dtype=float)
        rows = np.full(len(inside), i)
        g = model.net_({"t": torch.tensor(inside), "series": torch.as_tensor(rows)}).detach().numpy()
        trend = model._trend_terms.numpy()
        np.testing.assert_allclose(g[:, trend], 2 * np.pi * np.outer(inside / M, model._trend_k), rtol=0, atol=1e-10)
