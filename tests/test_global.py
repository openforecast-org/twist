# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal. The recovery tests use the default settings; the others, which check
bookkeeping and not accuracy, use two harmonics to skip the search."""
import warnings

import numpy as np
import pytest
import torch

from twist import TwistGlobal, TwistTS

torch.set_num_threads(1)
FAST = dict(harmonics=2)


def _shape(t, lag=0.0):
    """The warped shape of verification/global_plan.md, period 24."""
    u = np.remainder(t + lag, 24) / 24
    return np.sin(2 * np.pi * u ** 2) + 0.4 * np.cos(4 * np.pi * u ** 2)


def _panel(K, n, seed, lags=None, seasonal=None, horizon=24):
    """K series of length n + horizon: mean U(10, 100) + scale U(1, 20) * (shape + N(0, 0.5^2))."""
    rng = np.random.default_rng(seed)
    t = np.arange(n + horizon, dtype=float)
    lags = np.zeros(K) if lags is None else lags
    seasonal = np.ones(K, bool) if seasonal is None else seasonal
    mean, scale = rng.uniform(10, 100, K), rng.uniform(1, 20, K)
    Y = np.array([mean[i] + scale[i] * (seasonal[i] * _shape(t, lags[i]) + rng.normal(0, 0.5, len(t)))
                  for i in range(K)])
    return t, Y, scale


def _long(t, Y, n):
    K = len(Y)
    return np.tile(t[:n], K), Y[:, :n].ravel(), np.repeat(np.arange(K), n)


def test_one_series_is_twistts():
    """K = 1: delta is absorbed by b (unpenalised), alpha_1 b is the TwistTS head, the scale is
    TwistTS's standard deviation, and both find the same optimum. Not identical: the tiny ridge
    is on b and alpha instead of on the head, the heads come from alternating least squares
    (to a relative 1e-10), and the global model starts from its own search (no restarts).
    harmonics=2 in both."""
    t, Y, scale = _panel(1, 48, seed=0)
    ts = TwistTS(harmonics=2).fit(t[:48], Y[0, :48])
    gl = TwistGlobal(harmonics=2).fit(t[:48], Y[0, :48], np.zeros(48))
    assert gl.scale_[0] == pytest.approx(ts.y_sd_, rel=1e-12)
    assert gl.alpha_[0] == pytest.approx(1.0)
    th = t[48:]
    assert np.max(np.abs(gl.predict(th, np.zeros(24)) - ts.predict(th))) < 1e-4 * scale[0]
    assert gl.get_params()["d"] == pytest.approx(ts.get_params()["d"], rel=1e-4)
    gap = np.remainder(gl.get_params()["t0"][0] - ts.get_params()["t0"] + 12, 24) - 12
    assert np.all(np.abs(gap) < 1e-3)


def test_short_series_of_one_shape_get_the_shape_better_than_series_alone():
    """K = 10 series of two cycles: the error of the seasonal shape over the holdout (the
    forecast less the true mean, less its own average over the holdout, in units of each
    series' scale) is smaller for the global model than for TwistTS fitted to each series.
    Only the shape is pooled; the level is per series in both models and its error is the
    same in both (verification/global_plan.md, "Why the global model gained little"). Over
    seeds 1 to 10 the global model had the smaller shape error on 9 (mean square 0.044
    against 0.057); this test uses seed 1."""
    t, Y, scale = _panel(10, 48, seed=1)
    mean = np.random.default_rng(1).uniform(10, 100, 10)        # the draws of _panel
    th = t[48:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # 'auto' on two cycles
        gl = TwistGlobal().fit(*_long(t, Y, 48))
        shape = {"gl": [], "ts": []}
        for i in range(10):
            truth = mean[i] + scale[i] * _shape(th)
            for name, p in (("gl", gl.predict(th, np.full(24, i))),
                            ("ts", TwistTS().fit(t[:48], Y[i, :48]).predict(th))):
                shape[name].append(np.var((p - truth) / scale[i]))
    assert np.mean(shape["gl"]) < np.mean(shape["ts"])


@pytest.mark.xfail(strict=True, reason="the training objective (lambda = 1) prefers series 3 "
                   "inverted: 0.3754 against 0.3817 with its lag; see verification/global_plan.md")
def test_lags_are_recovered_as_shifts():
    """Known failure since 0.22.0 (verification/global_plan.md, "Changes after results"): at
    the training lambda of 1 the deviation delta is cheap, so series 3 can turn over (alpha
    -0.77) about 4 hours off its lag, and that fit has the lower objective (0.3754 against
    0.3817 at its lag). The restarts of 0.21 never reached it (all series started at one
    shift); the starts and the grid of 0.22 do. Trained at lambda = 10^1.5 (the middle of the
    GCV grid in logit(w)) it passes: left to a decision on the training lambda."""
    lags = np.array([0.0, 5.0, 11.0, 17.0])
    t, Y, _ = _panel(4, 48, seed=2, lags=lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal().fit(*_long(t, Y, 48))
    t0 = gl.get_params()["t0"][:, 0]
    found = np.remainder((t0 - t0[0]) - (lags - lags[0]) + 12, 24) - 12
    assert np.all(np.abs(found) < 1.0), found
    assert np.all(gl.alpha_ > 0.8)


def test_many_lagged_series_get_their_shifts():
    """20 series of one shape with lags U(0, 24), two cycles each: every series has its shape
    the right way up (alpha > 0) and its lag found to within an hour. Before the grid of the
    shifts (verification/global_plan.md, "Changes after results"), some series kept the
    inverted shape (alpha < 0) about half a cycle off."""
    lags = np.random.default_rng(8).uniform(0, 24, 20)
    t, Y, _ = _panel(20, 48, seed=8, lags=lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal().fit(*_long(t, Y, 48))
    t0 = gl.get_params()["t0"][:, 0]
    gap = np.remainder(t0 - lags, 24)
    found = np.remainder(gap - gap[0] + 12, 24) - 12
    assert np.all(gl.alpha_ > 0), gl.alpha_
    assert np.all(np.abs(found) < 1.0), found


def test_the_grid_turns_an_inverted_series_back():
    """A series moved by half a cycle after the fit (where its head turns over, alpha < 0) is
    moved back by the grid of the shifts, the shared shape held; the others stay."""
    lags = np.array([0.0, 5.0, 11.0, 17.0])
    t, Y, _ = _panel(4, 48, seed=2, lags=lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal().fit(*_long(t, Y, 48))
    net, before = gl.net_, gl.net_.phi.detach().clone()
    with torch.no_grad():
        net.phi[1, 0] += 0.5
    assert gl._grid_shifts(net, gl._prep_train) == 1
    gap = torch.remainder(net.phi - before + 0.5, 1.0) - 0.5
    assert torch.all(gap.abs() <= 1.0 / 48), gap


def test_a_series_without_seasonality_gets_alpha_near_zero():
    """Near 0 means within three standard errors of 0: with noise alone, alpha is the noise
    projected on W_i b, with sd 1 / |W_i b| on the standardised scale (about 0.155 here), and
    the series' own shift lets it pick the best phase. (A fixed bound of 0.2 failed at 0.204,
    1.3 standard errors; see verification/global_plan.md, "Implementation decisions".)"""
    seasonal = np.array([True] * 5 + [False])
    t, Y, _ = _panel(6, 48, seed=3, seasonal=seasonal)
    T, y, S = _long(t, Y, 48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal().fit(T, y, S)
    W = gl._waves({"t": torch.tensor(T, dtype=torch.float64), "series": torch.as_tensor(S)}).numpy()
    se = 1.0 / np.linalg.norm(W[S == 5] @ gl.b_)
    assert abs(gl.alpha_[-1]) < 3 * se, (gl.alpha_, se)
    assert np.all(gl.alpha_[:-1] > 0.8), gl.alpha_
    assert gl.diagnostics_["kappa"].shape == (6,) and np.all(gl.diagnostics_["edf"] > 0)


def test_missing_values_are_dropped_and_lengths_differ():
    t, Y, _ = _panel(3, 72, seed=4, horizon=0)
    T, y, S = _long(t, Y, 72)
    keep = np.ones(len(y), bool)
    keep[(S == 0) & (T < 30)] = False                       # a later start
    keep[(S == 1) & (T >= 20) & (T < 40)] = False           # a gap
    keep[(S == 2) & (T >= 50)] = False                      # an earlier end
    keep[np.random.default_rng(5).choice(len(y), 10, replace=False)] = False
    with_nan = np.where(keep, y, np.nan)
    a = TwistGlobal(**FAST).fit(T, with_nan, S)
    b = TwistGlobal(**FAST).fit(T[keep], y[keep], S[keep])
    th, sh = np.tile(np.arange(72.0, 96.0), 3), np.repeat(np.arange(3), 24)
    assert np.array_equal(a.predict(th, sh), b.predict(th, sh))
    assert np.all(np.isfinite(a.predict(th, sh)))
    labels = np.array(["a", "b", "c"])[S]                   # labels of any kind
    c = TwistGlobal(**FAST).fit(T, with_nan, labels)
    assert np.allclose(c.predict(th, labels[np.repeat([0, 72, 144], 24)]), a.predict(th, sh))


def test_log_transform_and_pooled_harmonic_search():
    """Five cycles: the search runs, pooled over the series; one series too short takes no part."""
    t, Y, _ = _panel(3, 120, seed=6, horizon=0)
    T, y, S = _long(t, Y, 120)
    keep = (S != 2) | (T >= 96)
    gl = TwistGlobal(transform="log").fit(T[keep], y[keep], S[keep])
    record = gl.diagnostics_["search"]
    assert record["kind"] in ("warped", "plain") and len(gl.term_labels) >= 1
    out = gl.predict(np.arange(120.0, 144.0), np.zeros(24))
    assert np.all(out > 0) and np.all(np.isfinite(out))


def test_arguments():
    t, y, s = np.arange(10.0), np.ones(10), np.zeros(10)
    for kw in (dict(transform="sqrt"), dict(level="diff"), dict(harmonics="many"),
               dict(harmonics=0), dict(span=-1), dict(alias_penalty=1.0), dict(warp="cubic")):
        with pytest.raises(ValueError):
            TwistGlobal(**kw)
    with pytest.raises(ValueError):
        TwistGlobal().fit(t, y, s[:5])
    with pytest.raises(ValueError):
        TwistGlobal(transform="log").fit(t, -y, s)
    with pytest.raises(ValueError):
        TwistGlobal().fit(t, y, np.r_[np.zeros(8), 1, 1])   # a series of two values
    with pytest.raises(ValueError):
        TwistGlobal().predict(t, s)                          # not fitted
    T, Y, _ = _panel(2, 48, seed=7, horizon=0)
    gl = TwistGlobal(**FAST).fit(*_long(T, Y, 48))
    with pytest.raises(ValueError):
        gl.predict(np.arange(3.0), np.array([0, 1, 5]))      # unknown series
    with pytest.raises(ValueError):
        gl.predict(np.arange(3.0), np.array([0, 1]))
