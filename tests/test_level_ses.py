# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""smoother="ses" and "theta" (0.31.0, twist/level.py ses_fit): ETS(A,N,N) with regressors, with
and without a drift, against a direct computation (the recursion over time, all parameters by a
general optimiser); half the drift in the forecasts; the linear map with alpha held; TwistTS
and TwistGlobal. Simulated data only."""

import numpy as np
import pytest
from scipy.optimize import minimize

from twist import TwistGlobal, TwistTS
from twist.level import extend, ses_fit, ses_smoother


def _series(n=300, step=2.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * step + 5
    H = np.column_stack([np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24)])
    y = 10 + 0.03 * np.arange(n) + np.cumsum(rng.normal(0, 0.3, n)) + H @ [2.0, -1.0] + rng.normal(0, 1, n)
    return t, y, H


def _direct(y, H, drift):
    """ETS(A,N,N) with regressors H (and a drift d per step): the recursion over time,
    l_t = l_{t-1} + alpha e_t, y_t = l_{t-1} + d k + H_t b + e_t, alpha, l0, d and b by L-BFGS-B
    on the one-step MSE. (alpha, mse, levels l_t + d k, d)."""
    n = len(y)

    def run(p):
        a, l0, d, b = p[0], p[1], (p[2] if drift else 0.0), p[2 + drift:]
        level, e, out = l0, np.empty(n), np.empty(n)
        for k in range(n):
            e[k] = y[k] - level - d * k - H[k] @ b
            level = level + a * e[k]
            out[k] = level + d * k
        return e, out, d
    x0 = np.r_[0.3, y[0], np.zeros(drift + H.shape[1])]
    r = minimize(lambda p: np.mean(run(p)[0] ** 2), x0, method="L-BFGS-B",
                 bounds=[(1e-4, 1 - 1e-4)] + [(None, None)] * (len(x0) - 1),
                 options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 10000})
    e, level, d = run(r.x)
    return r.x[0], float(np.mean(e ** 2)), level, d


@pytest.mark.parametrize("trend", [None, "theta"])
def test_ses_is_ets_ann_with_regressors(trend):
    t, y, H = _series()
    times, level, record = ses_fit(t, y, trend, H)
    alpha, mse, direct, d = _direct(y, H, trend is not None)
    np.testing.assert_array_equal(times, t)
    assert record["alpha"] == pytest.approx(alpha, abs=1e-5)
    assert record["mse"] <= mse * (1 + 1e-9)
    assert record["mse"] == pytest.approx(mse, rel=1e-8)
    assert np.max(np.abs(level - direct)) < 1e-4
    if trend:   # the drift per unit of t (the step is 2), the forecasts carry half of it
        assert record["drift"] == pytest.approx(d / 2, abs=1e-5)
        assert record["slope"] == 0.5 * record["drift"]
    else:
        assert "slope" not in record


def test_unsorted_times_and_given_alpha():
    t, y, H = _series()
    order = np.random.default_rng(0).permutation(len(t))
    a = ses_fit(t, y, "theta", H)
    b = ses_fit(t[order], y[order], "theta", H[order])
    np.testing.assert_allclose(a[1], b[1], atol=1e-9)
    c = ses_fit(t, y, "theta", H, alpha=a[2]["alpha"])
    np.testing.assert_allclose(a[1], c[1], atol=1e-12)


def test_linear_map_is_the_regression_at_fixed_alpha():
    """(I - S) y on (I - S) H with the map of alpha (start and drift solved per column) gives the
    coefficients of ETS(A,N,N) with H among the regressors at that alpha (Frisch-Waugh-Lovell),
    and the level S (y - H b) is its level."""
    t, y, H = _series()
    alpha = 0.27
    S = ses_smoother(t, alpha, "theta")
    b = np.linalg.lstsq(H - S(H), y - S(y), rcond=None)[0]
    _, level, record = ses_fit(t, y, "theta", H, alpha=alpha)
    _, plain, _ = ses_fit(t, y - H @ b, "theta", None, alpha=alpha)
    np.testing.assert_allclose(S(y - H @ b), level, atol=1e-8)
    np.testing.assert_allclose(plain, level, atol=1e-8)
    assert S.slope(y - H @ b) == pytest.approx(record["slope"], abs=1e-10)
    Z = np.column_stack([y, H])
    np.testing.assert_allclose(S(Z)[:, 0], S(y), atol=1e-12)
    assert np.all(ses_smoother(t, alpha).slope(Z) == 0)


def test_gaps_are_times_without_an_update():
    """A missing time has no error, so the level net of the drift does not move: the fit with
    gaps is the recursion over every step with no update where y is missing (the coefficients
    those that ses_fit solves at the given alpha)."""
    from twist.level import _ses_solve
    t, y, H = _series(120)
    missing = np.zeros(len(t), dtype=bool)
    missing[[7, 30, 31, 32, 80]] = True
    alpha, seen = 0.3, ~missing
    _, lv, _ = ses_fit(t[seen], y[seen], "theta", H[seen], alpha=alpha)
    k = np.arange(len(t), dtype=float)
    _, l0, coef = _ses_solve(alpha, y[seen], np.column_stack([k[seen], H[seen]]))
    level, direct = l0, []
    for j in range(len(t)):
        if seen[j]:
            level = level + alpha * (y[j] - level - coef[0] * j - H[j] @ coef[1:])
            direct.append(level + coef[0] * j)
    np.testing.assert_allclose(lv, direct, atol=1e-10)
    model = TwistTS(periods=(24,), harmonics=1, smoother="theta", n_restarts=1, n_steps=50)
    model.fit(t, np.where(missing, np.nan, y))
    assert len(model.level_["t"]) == seen.sum()


def test_repeated_times_raise():
    t, y, H = _series(60)
    with pytest.raises(ValueError, match="distinct times"):
        ses_fit(np.r_[t, t[:1]], np.r_[y, y[:1]])


def _hourly(seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(24 * 7 * 6, dtype=float)
    mean = lambda t: 5 + 0.01 * t + np.sin(2 * np.pi * t / 24) + 0.5 * np.cos(2 * np.pi * t / 168)  # noqa: E731
    return t, mean(t) + 0.2 * rng.standard_normal(len(t)), np.arange(t[-1] + 1, t[-1] + 49), mean


@pytest.mark.parametrize("smoother", ["theta", "ses"])
def test_twistts_forecasts(smoother):
    """The forecasts are the last level plus the slope (half the drift; none with ses) times
    the time from the last observation, plus the network; with the line and cycles of the
    simulation, theta's forecasts are close to the mean (half the slope over 48 hours costs at
    most 0.24) and ses's slope is zero."""
    t, y, h, mean = _hourly()
    m = TwistTS(periods=(24, 168), harmonics=[2, 1], smoother=smoother, n_restarts=2, n_steps=150).fit(t, y)
    lv = m.level_
    assert lv["method"] == "ses" and 0 < lv["alpha"] < 1 and m.smoother == smoother
    network = m.predict(h) - extend(h, lv["t"], lv["values"], lv.get("slope", 0.0))
    np.testing.assert_allclose(m.predict(h), lv["values"][-1] + lv.get("slope", 0.0) * (h - t[-1]) + network)
    if smoother == "theta":
        assert lv["slope"] == pytest.approx(0.005, rel=0.05)
        assert np.sqrt(np.mean((m.predict(h) - mean(h)) ** 2)) < 0.2
    else:
        assert "slope" not in lv
    again = TwistTS(periods=(24, 168)).set_params(m.get_params())
    assert again.smoother == smoother
    np.testing.assert_allclose(again.predict(h), m.predict(h))


def test_twistglobal_per_series():
    t, y, h, mean = _hourly()
    T, Y, S = np.r_[t, t], np.r_[y, 2 * y], np.r_[np.zeros(len(t)), np.ones(len(t))]
    g = TwistGlobal(periods=(24, 168), harmonics=[2, 1], smoother="theta").fit(T, Y, S)
    for i, k in enumerate((1, 2)):
        lv = g.level_[i]
        assert lv["method"] == "ses" and 0 < lv["alpha"] < 1
        assert lv["slope"] == pytest.approx(0.005 * k, rel=0.05)
    assert np.sqrt(np.mean((g.predict(h, np.zeros(48)) - mean(h)) ** 2)) < 0.2


@pytest.mark.parametrize("trend", [None, "theta"])
@pytest.mark.parametrize("periods, n", [((24, 168), 1200), ((7, 365.25), 900)])
def test_first_pass_profile_is_that_of_the_full_regression(trend, periods, n):
    """On evenly spaced times the MSE from the fixed basis (_ses_mse) is that of the regression on
    the filtered columns (_ses_solve) for every alpha; with a gap there is no basis."""
    from twist.level import _first_pass, _ses_mse, _ses_solve, first_pass_columns
    rng = np.random.default_rng(5)
    t = np.arange(n, dtype=float)
    y = 5 + np.cumsum(rng.normal(0, 0.1, n)) + 2 * np.sin(2 * np.pi * t / periods[0]) + rng.normal(0, 1, n)
    H, Q = _first_pass(t, periods, trend)
    np.testing.assert_array_equal(H, first_pass_columns(t, periods))
    F = np.column_stack([t, H]) if trend else H
    for alpha in (1e-4, 0.01, 0.3, 0.9, 1 - 1e-4):
        np.testing.assert_allclose(_ses_mse(alpha, y, Q[0]), np.mean(_ses_solve(alpha, y, F)[0] ** 2), rtol=1e-9)
        fast, slow = (ses_fit(t, y, trend, alpha=alpha, **k) for k in ({"periods": periods}, {"H": H}))
        np.testing.assert_allclose(fast[1], slow[1], atol=1e-6)
        assert abs(fast[2].get("drift", 0) - slow[2].get("drift", 0)) < 1e-9
    fast, slow = ses_fit(t, y, trend, periods=periods), ses_fit(t, y, trend, H)
    np.testing.assert_allclose(fast[2]["alpha"], slow[2]["alpha"], atol=1e-5)
    np.testing.assert_allclose(fast[1], slow[1], atol=1e-4)
    seen = np.delete(np.arange(n), [100, 101])
    assert _first_pass(t[seen], periods, trend)[1] is None
    np.testing.assert_array_equal(ses_fit(t[seen], y[seen], trend, periods=periods)[1],
                                  ses_fit(t[seen], y[seen], trend, first_pass_columns(t[seen], periods))[1])


@pytest.mark.parametrize("warp", ["power", "tan"])
def test_waves_by_place_are_the_waves_of_every_row(warp):
    from twist import TwistTS
    from twist.search import Path, _clocks, _waves
    t = np.arange(24 * 7 * 8, dtype=float)
    model = TwistTS((24, 168, 1000), harmonics=["auto", "auto", 2], warp=warp)
    path = Path(t, np.sin(t / 5), model, lambda z: np.zeros(len(z)), False, np.r_[0.2, 0.7, 0.4, 0.3, -0.2, 0.1])
    terms = path.terms + [[2, 0, 0], [1, -2, 0]]
    assert path.places is not None
    np.testing.assert_allclose(path.waves(path.theta, terms),
                               _waves(_clocks(path.theta, path.u, warp), np.array(terms, dtype=float)), atol=1e-13)


@pytest.mark.parametrize("smoother", ["theta", "twist"])
@pytest.mark.parametrize("warp", ["power", "tan"])
def test_jacobian_of_the_search_is_that_of_differences(monkeypatch, smoother, warp):
    """The exact derivatives of Path.train against central differences."""
    import twist.search as search
    from twist import TwistTS
    seen = []

    def spy(errors, start, jac, **kw):
        theta = np.array([0.23, 0.61, 0.3, -0.4])
        exact, h = jac(theta), 1e-6
        rough = np.column_stack([(errors(theta + h * v) - errors(theta - h * v)) / (2 * h) for v in np.eye(4)])
        seen.append((exact, rough))
        return real(errors, start, jac=jac, **kw)
    real = search.least_squares
    monkeypatch.setattr(search, "least_squares", spy)
    rng = np.random.default_rng(3)
    t = np.arange(24 * 7 * 6, dtype=float) + 0.37
    y = np.sin(2 * np.pi * (t % 24 / 24) ** 1.4) + np.cos(2 * np.pi * t / 168) + rng.normal(0, 0.3, len(t))
    model = TwistTS((24, 168), harmonics="auto", warp=warp, smoother=smoother)
    path = search.Path(t, y, model, lambda z: np.zeros(len(z)), False, np.array([0.1, 0.2, 0.0, 0.1]))
    path.terms += [[2, 0], [1, -1]] if smoother == "theta" else [[2, 0, 0], [1, -1, 0], [0, 0, 1]]
    path.train([path.theta])
    for exact, rough in seen:
        np.testing.assert_allclose(exact, rough, atol=1e-5 * np.abs(rough).max())
