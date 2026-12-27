# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal. The recovery tests use the default settings; the others, which check
bookkeeping and not accuracy, use two harmonics to skip the search."""
import math
import warnings

import numpy as np
import pytest
import torch

from twist import TwistGlobal, TwistTS, panel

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


def _rw_panel(K, n, seed, horizon=24):
    """_panel with a random-walk level: steps N(0, (scale / 2)^2) added up over time."""
    t, Y, scale = _panel(K, n, seed, horizon=horizon)
    steps = np.random.default_rng(seed + 100).normal(0, 0.5, Y.shape) * scale[:, None]
    return t, Y + np.cumsum(steps, axis=1), scale


@pytest.mark.parametrize("smoother", ["theta", "rw"])
def test_one_series_is_twistts(smoother):
    """K = 1: b + delta is the TwistTS head, the scale is TwistTS's standard deviation (of the
    changes with 'rw'), and both find the same optimum. Not identical: the tiny ridge is on b
    instead of on the head (and delta has its penalty lambda), and the global model starts from
    its own starts (no restarts). harmonics=2 in both."""
    t, Y, scale = _panel(1, 48, seed=0)
    ts = TwistTS(harmonics=2, smoother=smoother).fit(t[:48], Y[0, :48])
    gl = TwistGlobal(harmonics=2, smoother=smoother).fit(t[:48], Y[0, :48], np.zeros(48))
    assert gl.scale_[0] == pytest.approx(ts.y_sd_, rel=1e-12)
    th = t[48:]
    assert np.max(np.abs(gl.predict(th, np.zeros(24)) - ts.predict(th))) < 1e-4 * scale[0]
    k, k_ts, turn = gl.get_params()["k"], ts.get_params()["k"], 0.0
    if (k[0] > 1) != (k_ts[0] > 1):                       # (k, t0) and (1/k, t0 + m/2) are the same warp
        k, turn = 1 / k, 12.0
    assert k == pytest.approx(k_ts, rel=1e-4)
    gap = np.remainder(gl.get_params()["t0"][0] + turn - ts.get_params()["t0"] + 12, 24) - 12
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
        warnings.simplefilter("ignore", UserWarning)        # two cycles: one harmonic (the old fallback)
        gl = TwistGlobal(harmonics=1).fit(*_long(t, Y, 48))
        shape = {"gl": [], "ts": []}
        for i in range(10):
            truth = mean[i] + scale[i] * _shape(th)
            for name, p in (("gl", gl.predict(th, np.full(24, i))),
                            ("ts", TwistTS(harmonics=1).fit(t[:48], Y[i, :48]).predict(th))):
                shape[name].append(np.var((p - truth) / scale[i]))
    assert np.mean(shape["gl"]) < np.mean(shape["ts"])


def _shape_error(gl, t, Y, scale, mean, lags, n=48):
    """Per series: variance over the holdout of (forecast - true mean) / scale, for TwistGlobal
    and for TwistTS fitted to the series alone."""
    th, out = t[n:], {"gl": [], "ts": []}
    for i in range(len(Y)):
        truth = mean[i] + scale[i] * _shape(th, lags[i])
        for name, p in (("gl", gl.predict(th, np.full(len(th), i))),
                        ("ts", TwistTS(harmonics=1).fit(t[:n], Y[i, :n]).predict(th))):
            out[name].append(np.var((p - truth) / scale[i]))
    return {k: np.array(v) for k, v in out.items()}


def test_lags_are_recovered_as_shifts(monkeypatch):
    """Four series of one shape with lags 0, 5, 11 and 17 hours, two cycles each. The shift of
    a series is identified only through the common head: at small lambda its own deviation
    delta_i can rotate the head and stand in for the shift, which costs nothing in forecasts.
    So (1) the default fit (lambda by GCV) forecasts the shape better than TwistTS on each
    series alone, and (2) the pooled fit (lambda = inf, the GCV grid reduced to that end, so
    every series has the common head b) recovers the lags as shifts, to within an hour."""
    lags = np.array([0.0, 5.0, 11.0, 17.0])
    t, Y, scale = _panel(4, 48, seed=2, lags=lags)
    mean = np.random.default_rng(2).uniform(10, 100, 4)         # the draws of _panel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal(harmonics=1).fit(*_long(t, Y, 48))
        err = _shape_error(gl, t, Y, scale, mean, lags)
        assert np.mean(err["gl"]) < np.mean(err["ts"]), err
        monkeypatch.setattr(panel, "LAMBDAS", np.array([np.inf]))
        pooled = TwistGlobal(harmonics=1).fit(*_long(t, Y, 48))
    assert math.isinf(pooled.lambda_) and np.all(pooled.delta_ == 0)
    t0 = pooled.get_params()["t0"][:, 0]
    found = np.remainder((t0 - t0[0]) - (lags - lags[0]) + 12, 24) - 12
    assert np.all(np.abs(found) < 1.0), found


def test_many_lagged_series_get_their_shifts():
    """20 series of one shape with lags U(0, 24), two cycles each: every series has its lag
    found to within an hour. Before the grid of the shifts (verification/global_plan.md,
    "Changes after results"), some series kept the inverted shape (then alpha < 0) about half
    a cycle off."""
    lags = np.random.default_rng(8).uniform(0, 24, 20)
    t, Y, _ = _panel(20, 48, seed=8, lags=lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal(harmonics=1, warp="power").fit(*_long(t, Y, 48))
    t0 = gl.get_params()["t0"][:, 0]
    gap = np.remainder(t0 - lags, 24)
    found = np.remainder(gap - gap[0] + 12, 24) - 12
    assert np.all(np.abs(found) < 1.0), found


def test_the_grid_turns_an_inverted_series_back():
    """A series moved by half a cycle after the fit (where its shape is inverted) is moved back by the grid of the shifts, the shared shape held; the others stay."""
    lags = np.array([0.0, 5.0, 11.0, 17.0])
    t, Y, _ = _panel(4, 48, seed=2, lags=lags)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal(harmonics=1).fit(*_long(t, Y, 48))
    net, before = gl.net_, gl.net_.phi.detach().clone()
    with torch.no_grad():
        net.phi[1, 0] += 0.5
    assert gl._grid_shifts(net, gl._prep_train) == 1
    gap = torch.remainder(net.phi - before + 0.5, 1.0) - 0.5
    assert torch.all(gap.abs() <= 1.0 / 48), gap


def test_a_series_without_seasonality_gets_a_smaller_seasonal_part():
    """Five seasonal series and one of noise alone. Without a free amplitude alpha_i (dropped in
    0.23.0), the non-seasonal series can flatten its seasonal part only through delta_i, against
    one lambda shared by all series. Required: its seasonal part (root mean square of
    W_i (b + delta_i) over its sample, standardised scale) is smaller than that of every seasonal
    series. Near-flat (below half of theirs) held on 5 of seeds 3 to 12 only (ratio to their
    median 0.28 to 0.82, median 0.49; 0.22.0 with alpha: 0.25 to 0.70, median 0.31); see
    verification/global_plan.md, "Changes after results"."""
    seasonal = np.array([True] * 5 + [False])
    t, Y, _ = _panel(6, 48, seed=3, seasonal=seasonal)
    T, y, S = _long(t, Y, 48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal(harmonics=1).fit(T, y, S)
    W = gl._waves({"t": torch.tensor(T, dtype=torch.float64), "series": torch.as_tensor(S)}).numpy()
    amp = np.array([np.sqrt(np.mean((W[S == i] @ (gl.b_ + gl.delta_[i])) ** 2)) for i in range(6)])
    assert amp[-1] < amp[:-1].min(), amp
    assert gl.diagnostics_["kappa"].shape == (6,) and np.all(gl.diagnostics_["edf"] > 0)


def _gaps(T, S):
    """Rows kept: series 0 starts later, series 1 has a gap, series 2 ends earlier, 10 at random."""
    keep = np.ones(len(T), bool)
    keep[(S == 0) & (T < 30)] = False
    keep[(S == 1) & (T >= 20) & (T < 40)] = False
    keep[(S == 2) & (T >= 50)] = False
    keep[np.random.default_rng(5).choice(len(T), 10, replace=False)] = False
    return keep


def test_missing_values_are_dropped_and_lengths_differ():
    t, Y, _ = _panel(3, 72, seed=4, horizon=0)
    T, y, S = _long(t, Y, 72)
    keep = _gaps(T, S)
    with_nan = np.where(keep, y, np.nan)
    a = TwistGlobal(**FAST).fit(T, with_nan, S)
    b = TwistGlobal(**FAST).fit(T[keep], y[keep], S[keep])
    th, sh = np.tile(np.arange(72.0, 96.0), 3), np.repeat(np.arange(3), 24)
    assert np.array_equal(a.predict(th, sh), b.predict(th, sh))
    assert np.all(np.isfinite(a.predict(th, sh)))
    labels = np.array(["a", "b", "c"])[S]                   # labels of any kind
    c = TwistGlobal(**FAST).fit(T, with_nan, labels)
    assert np.allclose(c.predict(th, labels[np.repeat([0, 72, 144], 24)]), a.predict(th, sh))


def test_rw_panel_of_different_lengths_and_gaps():
    """smoother='rw' on random-walk series: the forecasts start from each series' last
    observation (no drift) and are finite; the first observation of every series has no fitted
    value."""
    t, Y, scale = _rw_panel(3, 72, seed=8, horizon=0)
    T, y, S = _long(t, Y, 72)
    keep = _gaps(T, S)
    gl = TwistGlobal(smoother="rw", **FAST).fit(T[keep], y[keep], S[keep])
    assert np.all(gl.c0_ == 0)
    th, sh = np.tile(np.arange(72.0, 96.0), 3), np.repeat(np.arange(3), 24)
    out = gl.predict(th, sh)
    assert np.all(np.isfinite(out))
    for i in range(3):
        rows = keep & (S == i)
        first, last = T[rows].min(), T[rows].max()
        # one period after the last observation the network is where it was: the forecast is it
        assert gl.predict([last + 24], [i])[0] == pytest.approx(y[rows][np.argmax(T[rows])], rel=1e-9)
        assert np.isnan(gl.predict([first], [i])[0]) and np.isfinite(gl.predict([first + 1], [i])[0])


def test_rw_missing_values_and_log():
    """NaN rows are dropped as if absent; with transform='log' the fit is that of log y and the
    forecasts are exp of its forecasts."""
    t, Y, _ = _rw_panel(3, 72, seed=9, horizon=0)
    Y = Y - Y.min() + 10                                    # positive for the log
    T, y, S = _long(t, Y, 72)
    keep = _gaps(T, S)
    a = TwistGlobal(smoother="rw", **FAST).fit(T, np.where(keep, y, np.nan), S)
    b = TwistGlobal(smoother="rw", **FAST).fit(T[keep], y[keep], S[keep])
    th, sh = np.tile(np.arange(72.0, 96.0), 3), np.repeat(np.arange(3), 24)
    assert np.array_equal(a.predict(th, sh), b.predict(th, sh))
    lg = TwistGlobal(smoother="rw", transform="log", **FAST).fit(T[keep], y[keep], S[keep])
    ln = TwistGlobal(smoother="rw", **FAST).fit(T[keep], np.log(y[keep]), S[keep])
    out = lg.predict(th, sh)
    assert np.all(out > 0) and np.allclose(out, np.exp(ln.predict(th, sh)), rtol=1e-12)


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


def test_pooled_search_with_given_harmonics_and_too_short_series():
    """A clock with given harmonics is not searched and keeps them; when no series has more
    than three cycles of a searched period, ValueError (no fallback)."""
    t, Y, _ = _panel(3, 120, seed=6, horizon=0)
    T, y, S = _long(t, Y, 120)
    gl = TwistGlobal(periods=[24, 60], harmonics=["auto", 2]).fit(T, y, S)
    assert [lab for lab in gl.term_labels if 1 in lab] == [{1: 1}, {1: 2}]
    assert gl.diagnostics_["search"]["kind"] in ("warped", "plain")
    with pytest.raises(ValueError, match=r"period 60 repeats 2.00 times.*harmonics=\['auto', 3\]"):
        TwistGlobal(periods=[24, 60]).fit(T, y, S)


def test_arguments():
    t, y, s = np.arange(10.0), np.ones(10), np.zeros(10)
    assert TwistGlobal(smoother="rw").smoother == "rw"
    for kw in (dict(transform="sqrt"), dict(smoother="diff"), dict(harmonics="many"),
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


@pytest.mark.parametrize("warp", ["power", "tan"])
def test_merged_rows_are_the_same_problem(warp):
    """Rows merged by the position in the cycles (panel._merge_rows) against all rows, at the same
    parameters: the objective, its mse and gradient, the heads and the GCV curve. The parameters
    are moved off the optimum, where the gradient is not small. Series of different lengths,
    starts and gaps."""
    t, Y, _ = _panel(3, 24 * 21, seed=5, lags=np.array([0.0, 5.0, 11.0]))
    keep = np.random.default_rng(5).random(Y.shape) < 0.9
    keep[1, :200], keep[2, 24 * 15:] = False, False
    s, k = np.nonzero(keep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gl = TwistGlobal(periods=(24, 168), harmonics=[2, 1], warp=warp).fit(t[k], Y[s, k], s)
    rows = gl._prep_train
    merged = panel._merge_rows(rows["t"].numpy(), rows["series"].numpy(), rows, gl.periods)
    assert len(merged["y"]) <= 3 * 168 < len(rows["y"]) == merged["n"] == int(merged["count"].sum())
    rng = np.random.default_rng(6)
    with torch.no_grad():
        for v in gl.net_.parameters():
            v += torch.tensor(rng.normal(0, 0.1, v.shape))
    results = []
    for prep in (rows, merged):
        gl.net_.zero_grad()
        obj, mse, heads = gl._objective(gl.net_, prep)
        obj.backward()
        grad = torch.cat([v.grad.ravel() for v in gl.net_.parameters() if v.grad is not None])
        results.append([obj.detach().numpy(), mse.detach().numpy(), grad.numpy(), heads.detach().numpy(),
                        np.array(gl._gcv(prep)[0])])
    assert np.abs(results[0][2]).max() > 1e-3
    for a, b in zip(*results):
        np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("case", ["rw", "twist", "period not whole", "no position repeats"])
def test_where_rows_are_not_merged_nothing_changes(case, monkeypatch):
    """Bit for bit the fit on all rows (_merge = False) where the merge does not apply."""
    n = 40 if case == "no position repeats" else 96
    kw = {"rw": dict(smoother="rw"), "twist": dict(smoother="twist"), "period not whole": dict(periods=(24.5,)),
          "no position repeats": dict(periods=(48,), smoother=None)}[case]
    t, Y, _ = _panel(2, n, seed=3)
    fits = []
    for merge in (True, False):
        monkeypatch.setattr(TwistGlobal, "_merge", merge)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gl = TwistGlobal(**{**FAST, **kw}).fit(*_long(t, Y, n))
        fits.append((gl.predict(np.tile(t, 2), np.repeat([0, 1], len(t))), gl.coef_.numpy()))
    for a, b in zip(*fits):          # NaN: the first fitted value of every series with 'rw'
        assert np.array_equal(a, b, equal_nan=True)
