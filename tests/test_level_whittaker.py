# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The Whittaker level against an independent Kalman filter and smoother of the local level
model (random walk plus noise; Harvey 1989, Durbin and Koopman 2012, exact diffuse start), and
the centred moving average against its definition."""

import math

import numpy as np
import pytest

from twist.level import (_counts, _inverse_gaps, ma_matrix, reml_criterion, smooth, smoother,
                         whittaker)


def kalman(t, y, lam):
    """Filter and smoother over the observations sorted by time, var(noise) = 1, var(level step)
    = gap / lam, the gaps in median steps between distinct times (0 between observations at the
    same time). NaN: no update. Exact diffuse start: the filter starts at the first observation
    with level y and variance 1, which does not enter the likelihood.
    Returns (smoothed level per sorted observation, -2 log likelihood with sigma^2 profiled out)."""
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    step = np.median(np.diff(np.unique(t)))
    first = int(np.argmax(np.isfinite(y)))
    n = len(y)
    a, P, Ppred = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    a[first], P[first] = y[first], 1.0
    sv, sf, N = 0.0, 0.0, 1
    for k in range(first + 1, n):
        Ppred[k] = P[k - 1] + (t[k] - t[k - 1]) / step / lam
        if np.isfinite(y[k]):
            F, v = Ppred[k] + 1.0, y[k] - a[k - 1]
            a[k], P[k] = a[k - 1] + Ppred[k] / F * v, Ppred[k] - Ppred[k] ** 2 / F
            sv, sf, N = sv + v * v / F, sf + math.log(F), N + 1
        else:
            a[k], P[k] = a[k - 1], Ppred[k]
    s = a.copy()
    for k in range(n - 2, first - 1, -1):
        s[k] = a[k] + P[k] / Ppred[k + 1] * (s[k + 1] - a[k])
    s[:first] = s[first]
    out = np.empty(n)
    out[order] = s
    return out, (N - 1) * math.log(sv / (N - 1)) + sf


def series(kind, rng):
    n = 150
    if kind == "regular":
        t = np.arange(n, dtype=float)
    elif kind == "irregular":
        t = np.cumsum(rng.choice([0.5, 1.0, 1.0, 2.5], n))
    elif kind == "gaps":                       # missing values and a long gap
        t = np.arange(n, dtype=float)
        t = t[(t < 60) | (t >= 85)]
    else:                                      # repeated times
        t = np.sort(np.r_[np.arange(n, dtype=float), rng.choice(n, 30).astype(float)])
    y = np.cumsum(rng.normal(0, 0.2, len(t))) + rng.normal(0, 1, len(t)) + 5
    if kind == "gaps":
        y[rng.choice(len(t), 12, replace=False)] = np.nan
        y[0] = np.nan                          # the first time without an observation
    return t, y


KINDS = ["regular", "irregular", "gaps", "repeats"]


@pytest.mark.parametrize("kind", KINDS)
def test_level_is_the_kalman_smoother(kind):
    t, y = series(kind, np.random.default_rng(KINDS.index(kind)))
    for lam in (1e-3, 0.7, 25.0, 1e5):
        times, level, _ = whittaker(t, y, lam)
        reference, _ = kalman(t, y, lam)
        at = np.searchsorted(times, t)
        np.testing.assert_allclose(level[at], reference, rtol=0, atol=1e-9 * (1 + lam))


@pytest.mark.parametrize("kind", KINDS)
def test_reml_is_the_diffuse_likelihood(kind):
    t, y = series(kind, np.random.default_rng(10 + KINDS.index(kind)))
    times, w, mean, within = _counts(t, y)
    inv_gap = _inverse_gaps(times)
    grid = np.linspace(math.log(1e-3), math.log(1e6), 40)
    ours = np.array([reml_criterion(x, w, inv_gap, mean, within) for x in grid])
    theirs = np.array([kalman(t, y, math.exp(x))[1] for x in grid])
    np.testing.assert_allclose(ours - ours[0], theirs - theirs[0], atol=1e-7)
    lam = whittaker(t, y)[2]                   # REML: the maximum of the diffuse likelihood
    best = kalman(t, y, lam)[1]
    assert best <= theirs.min() + 1e-9
    for f in (0.97, 1.03):
        assert best <= kalman(t, y, lam * f)[1] + 1e-9


def test_missing_times_change_nothing_at_the_observed_times():
    rng = np.random.default_rng(5)
    t, y = series("gaps", rng)
    seen = np.isfinite(y)
    times, level, lam = whittaker(t, y)
    times2, level2, lam2 = whittaker(t[seen], y[seen])
    assert lam == pytest.approx(lam2, rel=1e-3)
    times3, level3, _ = whittaker(t[seen], y[seen], lam)
    np.testing.assert_allclose(level[np.isin(times, times3)], level3, atol=1e-10)


def test_reml_ends():
    rng = np.random.default_rng(2)
    t = np.arange(120.0)
    assert whittaker(t, np.full(120, 3.0))[2] == 1e8                    # constant: flat
    _, level, lam = whittaker(t, rng.normal(0, 1, 120))                # white noise: nearly flat
    assert lam > 1e3 and np.ptp(level) < 0.2
    y = np.cumsum(rng.normal(0, 1, 120)) + rng.normal(0, 0.01, 120)    # nearly no noise:
    _, level, lam = whittaker(t, y)                                     # the level follows y
    assert lam < 0.5 and np.max(np.abs(level - y)) < 0.5


def test_the_matrices_are_the_smoothers():
    rng = np.random.default_rng(4)
    t = np.r_[np.cumsum(rng.choice([1.0, 1.0, 3.0], 200)), 7.0]
    t = np.sort(np.r_[t, t[5]])
    Z = rng.normal(size=(len(t), 3)).cumsum(0)
    for method, span, lam in (("whittaker", None, 12.5), ("ma", 24, None), ("ma", 7, None)):
        level, times, _ = smoother(method, t, span, lam)
        for k in range(3):
            np.testing.assert_allclose(level(Z)[:, k], smooth(method, t, Z[:, k], span, lam)[1], atol=1e-10)
        np.testing.assert_allclose(level(np.ones(len(t))), 1.0, atol=1e-10)    # keeps constants


def test_moving_average_is_classical_decomposition():
    rng = np.random.default_rng(6)
    for m in (4, 24, 7):
        y = rng.normal(size=100)
        level = ma_matrix(100, m) @ y
        h = m // 2
        for i in range(h, 100 - h):
            window = y[i - h:i + h + 1]
            want = window.mean() if m % 2 else (window[1:-1].sum() + (window[0] + window[-1]) / 2) / m
            assert level[i] == pytest.approx(want, abs=1e-12)
        np.testing.assert_allclose(level[:h], y[:m].mean())
        np.testing.assert_allclose(level[100 - h:], y[-m:].mean())
    np.testing.assert_allclose(ma_matrix(5, 24) @ np.arange(5.0), 2.0)
    t = np.arange(100.0) * 0.5                        # the period in units of t: 12 = 24 steps
    np.testing.assert_allclose(smooth("ma", t, y, 12)[1], ma_matrix(100, 24) @ y)


def dense_reml(t, y, lam, Z):
    """REML of Harville (1974) in dense form: y = c + Z b + r + e, r a random walk from 0 at the
    first time with var(step) = gap / lam (the diffuse start is the fixed c), var(e) = 1."""
    g = np.r_[0, np.cumsum(np.diff(t) / np.median(np.diff(t)))]
    V = np.eye(len(t)) + np.minimum.outer(g, g) / lam
    X = np.column_stack([np.ones(len(t)), Z])
    Vi = np.linalg.inv(V)
    XVX = X.T @ Vi @ X
    P = Vi - Vi @ X @ np.linalg.solve(XVX, X.T @ Vi)
    N, p = len(y), X.shape[1]
    return (N - p) * math.log(y @ P @ y / (N - p)) + np.linalg.slogdet(V)[1] + np.linalg.slogdet(XVX)[1]


@pytest.mark.parametrize("irregular", [False, True])
def test_reml_with_harmonics_is_that_of_harville(irregular):
    from twist.level import seasonal_columns
    rng = np.random.default_rng(7)
    t = np.cumsum(rng.choice([1.0, 1.0, 2.0], 100)) if irregular else np.arange(100.0)
    y = np.sin(2 * np.pi * t / 24) + 0.03 * t + rng.normal(0, 0.3, len(t))
    times, w, mean, within = _counts(t, y)
    Z = seasonal_columns(times, w, [24.0, 7.0])
    assert Z.shape[1] == 2 * (3 + 3)          # at most floor(7 / 2) = 3 harmonics of each (0.31.0)
    lams = (0.05, 1.0, 30.0, 1e4)
    ours = [reml_criterion(math.log(lam), w, _inverse_gaps(times), mean, within, Z) for lam in lams]
    theirs = [dense_reml(t, y, lam, Z) for lam in lams]
    np.testing.assert_allclose(np.diff(ours), np.diff(theirs), atol=1e-8)


def test_level_with_harmonics_minimises_the_penalised_squares():
    from twist.level import seasonal_columns
    rng = np.random.default_rng(8)
    t = np.arange(90.0)
    y = 2 * np.sin(2 * np.pi * t / 24) + np.cumsum(rng.normal(0, 0.1, 90)) + rng.normal(0, 0.3, 90)
    times, level, lam = whittaker(t, y, periods=[24.0])
    _, w, _, _ = _counts(t, y)
    Z = seasonal_columns(times, w, [24.0])
    D = np.diff(np.eye(90), axis=0)
    H = np.block([[np.eye(90) + lam * D.T @ D, Z], [Z.T, Z.T @ Z]])     # normal equations in (l, b)
    want = np.linalg.solve(H, np.r_[y, Z.T @ y])[:90]
    np.testing.assert_allclose(level, want, atol=1e-8)
    plain = whittaker(t, y, lam)[1]                         # without them the level takes the cycle
    assert np.std(plain - level) > 0.5 and np.std(y - level) > 1.0


@pytest.mark.parametrize("level", ["whittaker", "ma"])
def test_twist_ts_with_the_new_levels(level):
    from twist import TwistGlobal, TwistTS
    rng = np.random.default_rng(9)
    t = np.arange(96.0)
    y = np.sin(2 * np.pi * t / 24) + np.cumsum(rng.normal(0, 0.05, 96)) + rng.normal(0, 0.2, 96)
    m = TwistTS(periods=[24], harmonics=1, seed=0, smoother=level).fit(t, y)
    assert ("lambda" in m.level_) == (level == "whittaker")
    ahead = np.arange(96.0, 120.0)
    f = m.predict(ahead)
    truth = np.sin(2 * np.pi * ahead / 24) + m.level_["values"][-1]
    assert np.sqrt(np.mean((f - truth) ** 2)) < 0.3
    m2 = TwistTS(periods=[24], harmonics=1, smoother=level).set_params(m.get_params())
    np.testing.assert_allclose(m2.predict(ahead), f)
    X = rng.normal(size=(96, 1))
    m = TwistTS(periods=[24], harmonics=1, seed=0, smoother=level).fit(t, y + 0.5 * X[:, 0], X=X)
    assert np.all(np.isfinite(m.predict(ahead, X=X[:24])))
    g = TwistGlobal(periods=[24], harmonics=1, smoother=level).fit(np.r_[t, t], np.r_[y, y + 1], np.repeat([0, 1], 96))
    assert np.all(np.isfinite(g.predict(np.r_[ahead, ahead], np.repeat([0, 1], 24))))


def test_span_is_not_taken_with_whittaker():
    from twist import TwistTS
    with pytest.raises(ValueError, match="whittaker"):
        TwistTS(smoother="whittaker", span=24)
