# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The Whittaker level with a trend (drift, theta, local linear trend) against an independent
Kalman filter and disturbance smoother of the local linear trend model (Harvey 1989; Durbin and
Koopman 2012, section 4.4), with the diffuse start and the fixed effects handled by the
augmented filter of de Jong (1991): the first state and the fixed effects are unknown constants
with flat priors, estimated by GLS from the innovations. Slope variance 0 is the local level
model with drift."""

import math

import numpy as np
import pytest

from twist.level import (_counts, _drift_column, _inverse_gaps, llt_criterion, reml_criterion,
                         reml_local, seasonal_columns, smoother, whittaker, whittaker_trend)


def kalman(t, y, lam1, lam2, X=None):
    """Local linear trend over the observations sorted by time: l_k = l_{k-1} + g b_{k-1} + eta,
    b_k = b_{k-1} + zeta, var(eta) = g / lam1, var(zeta) = g / lam2 (0 for lam2 = inf), var(noise)
    = 1, g the gap in median steps between distinct times (0 between observations at the same
    time); y = l + X beta + noise. NaN: no update. Returns (smoothed level and slope per sorted
    observation, -2 log diffuse likelihood with sigma^2 profiled out)."""
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    X = np.zeros((len(t), 0)) if X is None else X[order]
    step = np.median(np.diff(np.unique(t)))
    n, k = len(y), X.shape[1]
    gaps = np.r_[0.0, np.diff(t) / step]

    def T(g):
        return np.array([[1.0, g], [0.0, 1.0]])

    def Q(g):
        return np.diag([g / lam1, 0.0 if math.isinf(lam2) else g / lam2])
    # augmented filter: the state is c + C theta, theta = (first level, first slope, beta)
    c, C, P = np.zeros(2), np.c_[np.eye(2), np.zeros((2, k))], np.zeros((2, 2))
    SEE, SEe, See, slogF, N = np.zeros((2 + k, 2 + k)), np.zeros(2 + k), 0.0, 0.0, 0
    for j in range(n):
        if j:
            c, C, P = T(gaps[j]) @ c, T(gaps[j]) @ C, T(gaps[j]) @ P @ T(gaps[j]).T + Q(gaps[j])
        if np.isfinite(y[j]):
            F = P[0, 0] + 1.0
            e, E = y[j] - c[0], C[0] + np.r_[0.0, 0.0, X[j]]
            K = P[:, 0] / F
            c, C, P = c + K * e, C - np.outer(K, E), P - np.outer(K, P[0])
            SEE, SEe, See, slogF, N = SEE + np.outer(E, E) / F, SEe + E * e / F, See + e * e / F, slogF + math.log(F), N + 1
    theta = np.linalg.solve(SEE, SEe)
    d = 2 + k
    crit = (N - d) * math.log((See - theta @ SEe) / (N - d)) + slogF + np.linalg.slogdet(SEE)[1]
    # disturbance smoother with the first state and beta known (= their GLS estimates)
    z = y - X @ theta[2:]
    a, Pk = theta[:2].copy(), np.zeros((2, 2))
    A, PP, V, FF, L = [], [], [], [], []
    for j in range(n):
        Tn = T(gaps[j + 1]) if j + 1 < n else np.eye(2)
        A.append(a)
        PP.append(Pk)
        if np.isfinite(z[j]):
            F = Pk[0, 0] + 1.0
            v = z[j] - a[0]
            Kn = Tn @ Pk[:, 0] / F
            Ln = Tn - np.outer(Kn, [1.0, 0.0])
            a = Tn @ a + Kn * v
        else:
            F, v, Ln = np.inf, 0.0, Tn
            a = Tn @ a
        Pk = Tn @ Pk @ Ln.T + (Q(gaps[j + 1]) if j + 1 < n else 0)
        V.append(v)
        FF.append(F)
        L.append(Ln)
    r, out = np.zeros(2), np.zeros((n, 2))
    for j in range(n - 1, -1, -1):
        r = np.r_[V[j] / FF[j], 0.0] + L[j].T @ r
        out[j] = A[j] + PP[j] @ r
    smoothed = np.empty((n, 2))
    smoothed[order] = out
    return smoothed, crit


def series(kind, rng, n=120):
    if kind == "regular":
        t = np.arange(n, dtype=float)
    elif kind == "irregular":
        t = np.cumsum(rng.choice([0.5, 1.0, 1.0, 2.5], n))
    elif kind == "gaps":
        t = np.arange(n, dtype=float)
        t = t[(t < 50) | (t >= 70)]
    else:
        t = np.sort(np.r_[np.arange(n, dtype=float), rng.choice(n, 25).astype(float)])
    trend = np.cumsum(np.cumsum(rng.normal(0, 0.01, len(t))) + 0.03)
    y = trend + np.cumsum(rng.normal(0, 0.1, len(t))) + rng.normal(0, 1, len(t)) + np.sin(2 * np.pi * t / 12) + 5
    if kind == "gaps":
        y[rng.choice(len(t), 10, replace=False)] = np.nan
        y[0] = y[-2] = np.nan
    return t, y


KINDS = ["regular", "irregular", "gaps", "repeats"]
PAIRS = [(0.5, 30.0), (20.0, 1e3), (1e4, 50.0), (3.0, math.inf), (300.0, math.inf)]


def fixed_effects(t, y, periods):
    times, w, _, _ = _counts(t, y)
    Z = seasonal_columns(times, w, periods)
    return times, Z[np.searchsorted(times, t)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("periods", [(), (12,)])
def test_trend_levels_are_the_kalman_smoother(kind, periods):
    t, y = series(kind, np.random.default_rng(KINDS.index(kind)))
    times, X = fixed_effects(t, y, periods)
    at = np.searchsorted(times, t)
    step = np.median(np.diff(times))
    last = np.argmax(t)
    for lam1, lam2 in PAIRS:
        trend = "drift" if math.isinf(lam2) else "local"
        lam = lam1 if trend == "drift" else (lam1, lam2)
        times, level, record = whittaker_trend(t, y, trend, lam, periods)
        reference, _ = kalman(t, y, lam1, lam2, X if periods else None)
        np.testing.assert_allclose(level[at], reference[:, 0], rtol=0, atol=1e-7)
        # the forecast slope: the smoothed slope at the last time (the drift for slope variance 0)
        np.testing.assert_allclose(record["slope"] * step, reference[last, 1], rtol=0, atol=1e-9)
        if trend == "drift":
            theta = whittaker_trend(t, y, "theta", lam, periods)
            np.testing.assert_array_equal(theta[1], level)
            assert theta[2]["slope"] == pytest.approx(record["slope"] / 2, abs=1e-15)


@pytest.mark.parametrize("kind", KINDS)
def test_reml_is_the_diffuse_likelihood(kind):
    """The criteria differ from the diffuse likelihood of the augmented filter by one constant,
    the same for the local linear trend and its boundary, the drift model."""
    t, y = series(kind, np.random.default_rng(10 + KINDS.index(kind)))
    times, w, mean, within = _counts(t, y)
    gap = 1 / _inverse_gaps(times)
    Z = seasonal_columns(times, w, (12,))
    X = Z[np.searchsorted(times, t)]
    tau = _drift_column(times, w)
    diffs = []
    for lam1, lam2 in PAIRS:
        ours = (reml_criterion(math.log(lam1), w, 1 / gap, mean, within, np.column_stack([Z, tau]))
                if math.isinf(lam2) else llt_criterion(math.log(lam1), math.log(lam2), w, gap, mean, within, Z))
        diffs.append(ours - kalman(t, y, lam1, lam2, X)[1])
    np.testing.assert_allclose(diffs, diffs[0], rtol=0, atol=1e-7)


def test_the_drift_model_is_the_limit_of_the_local_trend():
    t, y = series("irregular", np.random.default_rng(3))
    times, w, mean, within = _counts(t, y)
    gap = 1 / _inverse_gaps(times)
    Z = seasonal_columns(times, w, (12,))
    tau = _drift_column(times, w)
    drift = reml_criterion(math.log(40.0), w, 1 / gap, mean, within, np.column_stack([Z, tau]))
    gaps = [abs(llt_criterion(math.log(40.0), math.log(b), w, gap, mean, within, Z) - drift) for b in (1e6, 1e8, 1e10)]
    assert gaps[2] < gaps[1] < gaps[0] and gaps[2] < 1e-3


@pytest.mark.parametrize("kind", ["regular", "gaps"])
def test_reml_maximises_the_diffuse_likelihood(kind):
    t, y = series(kind, np.random.default_rng(20 + KINDS.index(kind)))
    times, w, mean, within = _counts(t, y)
    gap = 1 / _inverse_gaps(times)
    Z = seasonal_columns(times, w, (12,))
    X = Z[np.searchsorted(times, t)]
    lam1, lam2 = reml_local(w, gap, mean, within, Z, _drift_column(times, w))
    best = kalman(t, y, lam1, lam2, X)[1]
    grid = np.exp(np.linspace(math.log(1e-3), math.log(1e7), 21))
    others = [kalman(t, y, a, b, X)[1] for a in grid for b in list(grid) + [math.inf]]
    assert best <= min(others) + 1e-6
    for da, db in ((0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05)):
        if math.isinf(lam2) and db:
            continue
        assert best <= kalman(t, y, lam1 * math.exp(da), lam2 * math.exp(db), X)[1] + 1e-6   # fatol


def test_reml_finds_the_boundaries():
    rng = np.random.default_rng(5)
    t = np.arange(200, dtype=float)
    line = 0.05 * t + rng.normal(0, 1, 200)                       # a straight line: no slope changes
    times, w, mean, within = _counts(t, line)
    gap = 1 / _inverse_gaps(times)
    Z, tau = np.zeros((200, 0)), _drift_column(times, w)
    lam1, lam2 = reml_local(w, gap, mean, within, Z, tau)
    assert math.isinf(lam2) and lam1 > 1e4
    # the drift model: drift without changes in the slope
    times, level, record = whittaker_trend(t, line, "drift")
    assert record["slope"] == pytest.approx(0.05, abs=0.01)
    # too few times or a constant y: a straight line
    assert reml_local(w[:3], gap[:2], mean[:3], 0.0, Z[:3], tau[:3]) == (1e8, math.inf)


@pytest.mark.parametrize("trend,lam", [("drift", 7.0), ("theta", 7.0), ("local", (5.0, 300.0)),
                                       ("local", (5.0, math.inf))])
def test_the_operator_is_the_smoother(trend, lam):
    t, y = series("repeats", np.random.default_rng(7))
    y = y[np.isfinite(y)]
    times, level, record = whittaker_trend(t, y, trend, lam)
    S, times2, _ = smoother("whittaker", t, None, lam, trend)
    np.testing.assert_array_equal(times, times2)
    np.testing.assert_allclose(S(y), level, rtol=0, atol=1e-9)
    assert S.slope(y) == pytest.approx(record["slope"], abs=1e-12)
    Y = np.column_stack([y, np.cos(t), t])                       # linear, and a line is kept
    np.testing.assert_allclose(S(Y)[:, 0], level, rtol=0, atol=1e-9)
    np.testing.assert_allclose(S(Y)[:, 2], times, rtol=0, atol=1e-7)
    share = 0.5 if trend == "theta" else 1.0
    assert S.slope(Y)[2] == pytest.approx(share, abs=1e-9)


def test_without_trend_it_is_the_whittaker_level():
    t, y = series("gaps", np.random.default_rng(8))
    times, level, lam = whittaker(t, y, periods=(12,))
    from twist.level import fit_level
    times2, level2, record = fit_level(t, y, None, periods=(12,))
    np.testing.assert_array_equal(level, level2)
    assert record == {"lambda": lam}


@pytest.mark.parametrize("trend", ["drift", "theta", "local"])
def test_twist_ts_forecasts_carry_the_slope(trend):
    from twist import TwistTS
    rng = np.random.default_rng(1)
    t = np.arange(96, dtype=float)
    y = 0.05 * t + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, 96)
    y[[10, 50]] = np.nan
    model = TwistTS(periods=[24], harmonics=1, smoother=trend, n_restarts=2, seed=0).fit(t, y)
    lv = model.level_
    assert lv["trend"] == trend and lv["slope"] > 0
    ahead = np.arange(96, 120, dtype=float)
    network = model._predict_prepared(model._prep(ahead))
    np.testing.assert_allclose(model.predict(ahead) - network, lv["values"][-1] + lv["slope"] * (ahead - 95),
                               rtol=0, atol=1e-10)
    if trend != "theta":
        assert lv["slope"] == pytest.approx(0.05, abs=0.02)
    params = model.get_params()
    again = TwistTS(periods=[24], harmonics=1, smoother="whittaker").set_params(params)
    np.testing.assert_allclose(again.predict(ahead), model.predict(ahead), rtol=0, atol=1e-12)


def test_trend_with_the_harmonic_search_and_features():
    from twist import TwistTS
    rng = np.random.default_rng(2)
    t = np.arange(120, dtype=float)
    x = rng.normal(size=120)
    y = 0.04 * t + np.sin(2 * np.pi * t / 24) + 0.5 * x + rng.normal(0, 0.3, 120)
    model = TwistTS(periods=[24], smoother="local", n_restarts=2, seed=0).fit(t, y, X=x[:, None])
    assert "lambda2" in model.level_ and np.isfinite(model.predict(t[-5:] + 24, X=x[-5:, None])).all()


def test_level_arguments():
    from twist import TwistGlobal, TwistTS
    from twist.level import SMOOTHERS
    assert TwistTS().smoother == "theta" and TwistGlobal().smoother == "theta"
    assert (TwistTS()._method, TwistTS().trend) == SMOOTHERS["theta"] == ("ses", "theta")
    assert SMOOTHERS["theta_msoe"] == ("whittaker", "theta") and SMOOTHERS["ses"] == ("ses", None)
    with pytest.raises(TypeError):
        TwistTS(trend="drift")
    with pytest.raises(TypeError):
        TwistGlobal(trend="drift")
    with pytest.raises(ValueError, match="smoother must be one of"):
        TwistTS(smoother="linear")
    with pytest.raises(ValueError, match="smoother must be one of"):
        TwistGlobal(smoother="diff")
    with pytest.raises(ValueError, match="span is not used"):
        TwistTS(smoother="theta", span=10)
    with pytest.raises(ValueError, match="span is not used"):
        TwistTS(smoother="ses", span=10)
    with pytest.raises(TypeError):
        TwistTS(level="theta")
    with pytest.raises(TypeError):
        TwistGlobal(level="theta")
    with pytest.raises(ValueError, match="smoother must be one of"):
        TwistTS(smoother="diff")
    assert TwistTS(smoother="rw")._method == "diff" and TwistGlobal(smoother="rw")._method == "diff"


def test_twist_global_with_a_trend():
    from twist import TwistGlobal
    rng = np.random.default_rng(4)
    t = np.arange(96, dtype=float)
    T, Y, S = [], [], []
    for s, slope in enumerate((0.03, -0.02)):
        T.append(t)
        Y.append(slope * t + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.2, 96))
        S.append(np.full(96, s))
    model = TwistGlobal(periods=[24], harmonics=1, smoother="drift", n_restarts=1, seed=0)
    model.fit(np.concatenate(T), np.concatenate(Y), np.concatenate(S))
    slopes = [lv["slope"] for lv in model.level_]
    assert slopes[0] == pytest.approx(0.03, abs=0.015) and slopes[1] == pytest.approx(-0.02, abs=0.015)
    ahead = np.r_[96.0, 119.0]
    f = model.predict(np.r_[ahead, ahead], np.r_[0, 0, 1, 1])
    assert np.isfinite(f).all()
