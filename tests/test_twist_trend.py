# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""smoother='twist': the level is a + b t and a trend clock (simulated data only), and the
other smoothers are unchanged by it."""

from pathlib import Path

import numpy as np
import pytest

from twist import TwistGlobal, TwistTS
from twist.search import trend_clock

from default_cases import compute

DATA = Path(__file__).parent / "data" / "default_cases.npz"


def series(n, seed=3, horizon=48):
    """Hourly: a smooth trend (line plus slow waves) and a daily cycle with two harmonics."""
    rng = np.random.default_rng(seed)
    t = np.arange(n + horizon, dtype=float)
    trend = 10 + 0.004 * t + 1.5 * np.sin(2 * np.pi * t / (1.3 * n)) + 0.5 * np.cos(2 * np.pi * t / (0.7 * n))
    season = np.sin(2 * np.pi * t / 24) + 0.4 * np.cos(4 * np.pi * t / 24)
    return t, trend, trend + season + 0.2 * rng.standard_normal(len(t))


def trend_part(model, t):
    """a + b (t - start) and the trend terms of a fitted TwistTS."""
    p = model.get_params()
    g, rows = model.phases(t), p["N"][:, -1] != 0
    return (p["c0"] + p["b"] * (t - model.level_["start"]) + np.sin(g[:, rows]) @ p["a"][rows]
            + np.cos(g[:, rows]) @ p["e"][rows])


def test_k_max_is_the_rayleigh_limit():
    # n = 240 hours, m_max = 24: 2 n / m_max - 2 = 18
    assert trend_clock(np.arange(240.0), (24,)) == (0.0, 480.0, 18)
    assert trend_clock(np.arange(5.0, 41.0), (24, 12)) == (5.0, 72.0, 1)       # n = 36: exactly 1
    assert trend_clock(np.arange(35.0), (24,))[2] == 0                      # 2 * 35 / 24 - 2 < 1
    assert trend_clock(np.arange(10.0), (24,))[2] == 0                      # never negative
    assert trend_clock(np.arange(0.0, 480.0, 2.0), (24,)) == (0.0, 960.0, 38)   # n in time units


def test_recovers_a_smooth_trend_and_cycles():
    n = 24 * 30
    t, trend, y = series(n)
    model = TwistTS(periods=(24,), smoother="twist").fit(t[:n], y[:n])
    level = model.level_
    assert (level["start"], level["M"], level["K_max"]) == (0.0, 2.0 * n, 58)
    assert np.any(model.get_params()["N"][:, -1] != 0)            # the trend clock is used
    assert np.max(model.get_params()["N"][:, -1]) <= level["K_max"]
    assert np.sqrt(np.mean((trend_part(model, t[:n]) - trend[:n]) ** 2)) < 0.05
    assert np.sqrt(np.mean((model.predict(t[n:]) - y[n:]) ** 2)) < 0.3   # noise sd 0.2


def test_given_harmonics_and_round_trip():
    n = 24 * 20
    t, _, y = series(n, seed=4)
    model = TwistTS(periods=(24,), harmonics=[2, 3], smoother="twist", n_restarts=4).fit(t[:n], y[:n])
    assert model.get_params()["N"][:, -1].tolist() == [0, 0, 1, 2, 3]
    other = TwistTS(periods=(24,), harmonics=[2, 3], smoother="twist").set_params(model.get_params())
    assert other.smoother == "twist"
    np.testing.assert_allclose(other.predict(t), model.predict(t), rtol=0, atol=1e-10)
    before = model.predict(t)
    model.refit_head(t[:n], y[:n])                       # the same data: the same head
    np.testing.assert_allclose(model.predict(t), before, rtol=0, atol=1e-8)


def test_k_max_zero_is_a_line():
    t = np.arange(30.0)                                   # n = 30 < 1.5 * 24: K_max = 0
    y = 3 + 0.5 * t + np.sin(2 * np.pi * t / 24)
    model = TwistTS(periods=(24,), harmonics=[1, 0], smoother="twist", n_restarts=2).fit(t, y)
    assert model.level_["K_max"] == 0
    assert model.get_params()["N"].tolist() == [[1, 0]]
    assert model.get_params()["b"] == pytest.approx(0.5, abs=1e-4)
    with pytest.raises(ValueError, match="K_max = 0"):
        TwistTS(periods=(24,), harmonics=[1, 1], smoother="twist").fit(t, y)


def test_errors():
    t, _, y = series(24 * 10)
    with pytest.raises(ValueError, match="does not take features X"):
        TwistTS(periods=(24,), smoother="twist").fit(t, y, X=np.ones((len(t), 1)))
    with pytest.raises(ValueError, match="cross terms with the trend clock"):
        TwistTS(periods=(24,), harmonics=[1, 1], cross_terms=[{0: 1, 1: 1}], smoother="twist")


def test_too_few_cycles_names_the_trend_clock():
    """With three or fewer cycles 'auto' raises; the suggested list has the trend clock's entry
    too (a list of one entry leaves the trend clock 'auto', which raises again)."""
    t, _, y = series(48)
    t, y = t[:48], y[:48]
    with pytest.raises(ValueError, match=r"harmonics=\[3, K\] for periods \(24\) and the trend clock, "
                                         r"K from 0 to K_max = 2"):
        TwistTS(periods=(24,), smoother="twist").fit(t, y)
    with pytest.raises(ValueError, match=r"harmonics=\[3, K\]"):
        TwistTS(periods=(24,), harmonics=[3], smoother="twist").fit(t, y)
    with pytest.raises(ValueError, match=r"harmonics=\[2, K\] .* K_max = 2"):
        TwistTS(periods=(24,), harmonics=[2, "auto"], smoother="twist").fit(t, y)
    with pytest.raises(ValueError, match=r"harmonics=\[3, 1\] for periods \(24\) and the trend clock\."):
        TwistTS(periods=(24,), harmonics=["auto", 1], smoother="twist").fit(t, y)
    with pytest.raises(ValueError, match=r"harmonics=\[3\] for periods \(24\)\."):
        TwistTS(periods=(24,), smoother="theta").fit(t, y)
    TwistTS(periods=(24,), harmonics=[3, 1], smoother="twist", n_restarts=2, n_steps=100).fit(t, y)


def global_panel(lengths, seed=5, common=True, horizon=48):
    """Hourly series ending together at the panel's end (the longest length); trends a line
    and a slow wave, the same curve for all when common, the daily cycle with a shift each."""
    rng = np.random.default_rng(seed)
    N = max(lengths)
    T, Y, S = [], [], []
    for i, n in enumerate(lengths):
        t = np.arange(N - n, N + horizon, dtype=float)
        phase = 0.0 if common else i
        tr = 20 + 3 * i + 0.003 * t + 1.2 * np.sin(2 * np.pi * t / (1.4 * N) + phase)
        T.append(t)
        Y.append(tr + (1 + 0.2 * i) * np.sin(2 * np.pi * (t + 2 * i) / 24) + 0.2 * rng.standard_normal(len(t)))
        S.append(np.full(len(t), i))
    return T, Y, S, [np.concatenate([v[:-horizon] for v in w]) for w in (T, Y, S)]


def test_global_twist():
    T, Y, S, fit = global_panel([24 * 25, 24 * 30, 24 * 35])
    model = TwistGlobal(periods=(24,), smoother="twist").fit(*fit)
    N = 24 * 35
    assert all(lv["M"] == 2.0 * N and lv["start"] == 0.0 and lv["end"] == N - 1 for lv in model.level_)
    assert [lv["K_max"] for lv in model.level_] == [trend_clock(np.arange(n, dtype=float), (24,))[2]
                                                     for n in (24 * 25, 24 * 30, 24 * 35)]
    assert model.own_.shape == (3, 2) and model.slope_.shape == (3,)
    K = 2 * int(np.sum(model.get_params()["N"][:, -1] != 0))
    assert model.beta_.shape == (K,) and model.trend_delta_.shape == (3, K) and model.trend_coef_.shape == (3, K)
    for t, y, s in zip(T, Y, S):
        assert np.sqrt(np.mean((model.predict(t[-48:], s[-48:]) - y[-48:]) ** 2)) < 0.35   # noise sd 0.2
    with pytest.raises(ValueError, match="K_max = 68"):
        TwistGlobal(periods=(24,), harmonics=[1, 69], smoother="twist").fit(*fit)
    ends = [np.r_[fit[0][fit[2] != 2], fit[0][fit[2] == 2][:-5]], np.r_[fit[1][fit[2] != 2], fit[1][fit[2] == 2][:-5]],
            np.r_[fit[2][fit[2] != 2], fit[2][fit[2] == 2][:-5]]]
    with pytest.raises(NotImplementedError, match="end at the same time"):
        TwistGlobal(periods=(24,), harmonics=[1, 1], smoother="twist").fit(*ends)


def test_frozen_trend_clock():
    """Forecasts: the trend waves held at their last value, a + b t continued."""
    n = 24 * 20
    t, _, y = series(n, seed=4)
    model = TwistTS(periods=(24,), harmonics=[2, 3], smoother="twist", n_restarts=2).fit(t[:n], y[:n])
    p, ahead = model.get_params(), t[n:]
    assert model.level_["end"] == t[n - 1]
    waves = trend_part(model, ahead) - p["c0"] - p["b"] * (ahead - model.level_["start"])
    np.testing.assert_allclose(waves, waves[0], rtol=0, atol=1e-12)
    end = trend_part(model, t[n - 1:n]) - p["c0"] - p["b"] * (t[n - 1] - model.level_["start"])
    np.testing.assert_allclose(waves, end[0], rtol=0, atol=1e-12)
    g = model.phases(np.r_[t[n - 1], ahead])[:, p["N"][:, -1] != 0]
    assert np.all(g == g[0])                                       # the trend phases stop


def test_trend_warp_is_fixed():
    n = 24 * 20
    t, _, y = series(n, seed=4)
    model = TwistTS(periods=(24,), harmonics=[2, 3], smoother="twist", n_restarts=2, lambda_exponent=0.0).fit(t[:n], y[:n])
    assert model.level_["d"] == 1.0 and len(model.get_params()["d"]) == 1
    assert model.net_.delta.numel() == 1                          # no trained exponent for the trend clock
    T, Y, S, fit = global_panel([24 * 25, 24 * 30])
    gl = TwistGlobal(periods=(24,), harmonics=[1, 2], smoother="twist").fit(*fit)
    assert [p.numel() for p in gl.net_.exponent_params()] == [1]
    assert all(lv["d"] == 1.0 for lv in gl.level_)


def test_half_slope():
    """trend_slope='half': the same fit, forecasts with half the slope past the end."""
    n = 24 * 20
    t, _, y = series(n, seed=4)
    kw = dict(periods=(24,), harmonics=[2, 3], smoother="twist", n_restarts=2)
    full = TwistTS(trend_slope="full", **kw).fit(t[:n], y[:n])
    half = TwistTS(trend_slope="half", **kw).fit(t[:n], y[:n])
    np.testing.assert_allclose(half.predict(t[:n]), full.predict(t[:n]), rtol=0, atol=1e-10)
    np.testing.assert_allclose(half.predict(t[n:]) - full.predict(t[n:]),
                               -0.5 * full.get_params()["b"] * (t[n:] - t[n - 1]), rtol=0, atol=1e-8)
    T, Y, S, fit = global_panel([24 * 25, 24 * 30])
    kw = dict(periods=(24,), harmonics=[1, 2], smoother="twist")
    gf = TwistGlobal(trend_slope="full", **kw).fit(*fit)
    gh = TwistGlobal(trend_slope="half", **kw).fit(*fit)
    for i, (t, s) in enumerate(zip(T, S)):
        np.testing.assert_allclose(gh.predict(t[:-48], s[:-48]), gf.predict(t[:-48], s[:-48]), rtol=0, atol=1e-10)
        np.testing.assert_allclose(gh.predict(t[-48:], s[-48:]) - gf.predict(t[-48:], s[-48:]),
                                   -0.5 * gf.scale_[i] * gf.slope_[i] * (t[-48:] - t[-49]), rtol=0, atol=1e-8)
    with pytest.raises(ValueError, match="trend_slope"):
        TwistTS(smoother="twist", trend_slope="third")
    with pytest.raises(ValueError, match="trend_slope"):
        TwistGlobal(smoother="twist", trend_slope=0.5)


def test_per_series_cap():
    """A very short series neither limits the trend harmonics of the panel nor gets deviations
    above its own K_max."""
    long = [24 * 30, 24 * 35, 24 * 40]
    _, _, _, fit = global_panel(long)
    alone = TwistGlobal(periods=(24,), smoother="twist").fit(*fit)
    _, _, _, fit = global_panel(long + [30])                   # 30 hours: K_max_i = 0, too short to search
    both = TwistGlobal(periods=(24,), smoother="twist").fit(*fit)
    assert both.level_[-1]["K_max"] == 0
    assert both.get_params()["N"][:, -1].tolist() == alone.get_params()["N"][:, -1].tolist()
    assert np.any(both.get_params()["N"][:, -1] != 0)
    assert np.all(both.trend_delta_[-1] == 0)                      # the short series follows beta
    sep = TwistGlobal(periods=(24,), harmonics=[1, 3], smoother="twist", trend_pooling=False).fit(*fit)
    assert sep.r_ == 8 and np.all(sep.trend_coef_[-1] == 0) and np.all(sep.trend_coef_[2] != 0)
    # the band of the series of 30 days (M_i = 1440 of M = 1920): k M_i / M >= 1 leaves k = 1 out
    assert sep.trend_coef_[0][[0, 3]].tolist() == [0.0, 0.0] and np.all(sep.trend_coef_[0][[1, 2, 4, 5]] != 0)


def _pooling_rmse(lengths, common):
    """Forecast RMSE (48 hours) of every series, pooled and separate trends, seeds 5 to 7."""
    out = {True: [], False: []}
    for seed in (5, 6, 7):
        T, Y, S, fit = global_panel(lengths, seed=seed, common=common)
        for pool in (True, False):
            m = TwistGlobal(periods=(24,), harmonics=[2, 2], smoother="twist", trend_pooling=pool).fit(*fit)
            out[pool].append([np.sqrt(np.mean((m.predict(t[-48:], s[-48:]) - y[-48:]) ** 2)) for t, y, s in zip(T, Y, S)])
    return {k: np.mean(v, axis=0) for k, v in out.items()}


@pytest.mark.xfail(strict=False, reason="not supported by the simulations: pooling helps the short series in 2 "
                   "of these 3 panels and 7 of 10 in verification/results/trend_pooling.md, but its mean "
                   "RMSE is higher (0.246 vs 0.225 here)")
def test_pooling_helps_a_short_series_with_a_common_trend():
    rmse = _pooling_rmse([24 * 40] * 3 + [24 * 8], common=True)
    assert rmse[True][-1] < rmse[False][-1]


def test_pooling_does_not_hurt_unrelated_long_series():
    """Unrelated trends (phases differ): pooled within 5 % of separate trends on average
    (0.215 vs 0.218 at 0.30.0)."""
    rmse = _pooling_rmse([24 * 40] * 3, common=False)
    assert rmse[True].mean() < 1.05 * rmse[False].mean()


def test_other_smoothers_unchanged():
    """Bit for bit: given harmonics as version 0.28.0, "auto" as 0.33.0 (tests/default_cases.py)."""
    reference, now = np.load(DATA), compute()
    assert sorted(reference) == sorted(now)
    for key in reference:
        assert np.array_equal(reference[key], now[key], equal_nan=True), key
