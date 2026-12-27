# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Behaviour tests. The recovery tests use the default training settings: they are not
tuned to pass, and a failure there is a finding about the model or its defaults."""
import copy
import math

import numpy as np
import pytest
import torch

from twist import TwistTS, Twist

torch.set_num_threads(1)


def _features(n=150, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=n), rng.uniform(-5, 5, size=n)])
    return X, 0.5 * X[:, 0] + np.cos(X[:, 1]) + 0.1 * rng.normal(size=n)


def _angle(x):
    """The first input of a feature, as Twist computes it."""
    s = 2 * (x - x.min()) / np.ptp(x) - 1
    return np.arccos(0.99 * s) / np.pi


# ---------------------------------------------------------------- initialisation
@pytest.mark.parametrize("hidden,positivity,sharing", [
    ((8,), "exp", None),
    ((12, 6), "exp", None),
    ((10, 6, 4), "softplus", ["individual", "individual", "shared"]),
])
def test_init_positive_and_finite_gradients(hidden, positivity, sharing):
    X, y = _features()
    m = Twist(hidden=hidden, positivity=positivity, sharing=sharing, n_restarts=1, n_steps=0,
              lbfgs=False, max_cycles=20).fit(X, y)
    for h in m.hidden_values():
        assert np.all(h > 0), "hidden values must be positive at initialisation"
    for layer in m.net_.layers:
        assert torch.allclose(layer.exponents(), torch.ones_like(layer.exponents()))
    obj, _, _ = m._objective(m.net_, m._prep_train)
    obj.backward()
    for p in m.net_.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
    assert m.diagnostics_["floor_hits_final"] == 0
    g1 = m.hidden_values()[0]                    # phase ranges between 0.5 and max_cycles cycles
    cycles = (g1.max(0) - g1.min(0)) / (2 * math.pi)
    assert cycles.min() >= 0.5 - 1e-9 and cycles.max() <= 20 + 1e-9


def test_mixing_weights_and_dominant_angle_random():
    X, y = _features()
    m = Twist(hidden=(40,), n_restarts=1, n_steps=0, lbfgs=False).fit(X, y)
    p = m.get_params()["layers"][0]["p"]
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-14)
    dominant_first = p[:, 0] > p[:, 1]          # feature 0: theta vs its mirror
    assert 5 < dominant_first.sum() < 35


# ---------------------------------------------------------------- d = 1 -> Fourier
@pytest.mark.parametrize("hidden", [(5,), (6, 4)])
def test_general_fixed_exponents_matches_sinusoid_least_squares(hidden):
    """With d = 1 every phase is linear in the angle of the feature. The small ridge is there
    because some slopes end up almost equal."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, 200)
    y = np.sin(55 * _angle(x)) + 0.7 * np.cos(21 * _angle(x)) + 0.2 * rng.normal(size=x.size)
    m = Twist(hidden=hidden, fix_exponents=True, ridge=1e-6, n_restarts=2, n_steps=300, lbfgs=False).fit(x, y)
    L0, *later = m.get_params()["layers"]
    assert np.all(L0["d"] == 1.0) and all(np.all(L["d"] == 1.0) for L in later)
    slope = L0["A"] * (L0["p"][:, 0] - L0["p"][:, 1])
    for L in later:
        slope = L["w"] @ slope
    f = np.outer(_angle(x), slope)
    Z = np.column_stack([np.ones_like(x), np.sin(f), np.cos(f)])
    penalty = 1e-6 * len(y) * np.diag([0.0] + [1.0] * (2 * len(slope)))
    np.testing.assert_allclose(m.predict(x), Z @ np.linalg.solve(Z.T @ Z + penalty, Z.T @ y), atol=1e-8)


# ---------------------------------------------------------------- seasonal, d = 1 -> HR
def test_seasonal_fixed_exponents_matches_harmonic_regression():
    rng = np.random.default_rng(4)
    t = np.arange(24 * 7 * 6, dtype=float)
    y = (np.sin(2 * np.pi * t / 24) + 0.4 * np.cos(4 * np.pi * t / 24)
         + 0.6 * np.sin(2 * np.pi * t / 168 + 1) + 0.2 * rng.normal(size=t.size))
    terms = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (1, 1)]      # (n_daily, n_weekly)
    m = TwistTS(smoother=None, periods=[24, 168], harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}],
                      fix_exponents=True, ridge=0.0, n_restarts=2, n_steps=200).fit(t, y)
    assert np.all(m.report()["exponents"] == 1.0)

    def design(tt):
        cols = [np.ones_like(tt)]
        for a, b in terms:
            f = 2 * np.pi * (a * tt / 24 + b * tt / 168)
            cols += [np.sin(f), np.cos(f)]
        return np.column_stack(cols)

    coef, *_ = np.linalg.lstsq(design(t), y, rcond=None)
    np.testing.assert_allclose(m.predict(t), design(t) @ coef, atol=1e-8)
    t_new = np.arange(t[-1] + 1, t[-1] + 400)
    np.testing.assert_allclose(m.predict(t_new), design(t_new) @ coef, atol=1e-8)


# ---------------------------------------------------------------- recover d, general
@pytest.mark.parametrize("d_true", [1.5, 0.7])
@pytest.mark.parametrize("hidden", ["auto", (1,)])
def test_general_recovers_exponent(d_true, hidden):
    """One wave with a warp in the angle of a feature, with default settings."""
    rng = np.random.default_rng(1)
    x = np.cos(np.pi * np.linspace(0, 1, 200))
    y = np.sin(2 * np.pi * 3 * _angle(x) ** d_true) + 0.1 * rng.normal(size=200)
    m = Twist(hidden=hidden).fit(x, y)
    assert m.hidden == (1,)
    assert abs(m.report()["exponents"][0][0] - d_true) < 0.1
    assert m.diagnostics_["mse"] < 0.015                          # noise variance is 0.01


# ---------------------------------------------------------------- recover warp, seasonal
def test_seasonal_recovers_warp():
    rng = np.random.default_rng(2)
    t = np.arange(24 * 60, dtype=float)
    u = (t % 24) / 24
    d_true = 1.8
    y = np.sin(2 * np.pi * u ** d_true) + 0.5 * np.cos(4 * np.pi * u ** d_true) + 0.1 * rng.normal(size=t.size)
    m = TwistTS(smoother=None, periods=[24], harmonics=3, warp="power").fit(t, y)           # default settings
    rep = m.report()
    print(f"\nseasonal: d={rep['exponents']}, t0={rep['t0']}, restarts="
          f"{[np.round(r['exponents'], 3).tolist() for r in rep['diagnostics']['restarts']]}")
    assert abs(rep["exponents"][0] - d_true) < 0.1
    assert rep["diagnostics"]["mse"] < 0.012
    assert rep["diagnostics"]["max_phase_step"] < math.pi


# ---------------------------------------------------------------- interface
def test_predict_and_report():
    X, y = _features()
    m = Twist(hidden=(10, 5), n_restarts=2, n_steps=200, lambda_mu=1e-3, lambda_dev=1e-3).fit(X, y)
    X_new = X.copy()
    X_new[:, 0] *= 10          # far outside the training range: clipped
    assert np.all(np.isfinite(m.predict(X_new)))
    rep = m.report()
    for key in ("exponents", "layers", "c0", "a", "e", "diagnostics"):
        assert key in rep
    assert rep["diagnostics"]["phase_range"].shape == (5, 2)
    assert len(rep["diagnostics"]["restarts"]) == 2
    assert np.ptp(rep["exponents"][1]) == 0                     # shared layer
    np.testing.assert_array_equal(rep["layers"][-1]["b"], 0)    # no last-layer offset


def test_get_set_params_roundtrip():
    X, y = _features()
    for hidden in ((6, 3), "auto"):
        m = Twist(hidden=hidden, n_restarts=1, n_steps=50).fit(X, y)
        for m2 in (Twist(hidden=(6, 3)), Twist()):
            np.testing.assert_allclose(m2.set_params(m.get_params()).predict(X), m.predict(X), atol=1e-12)
    with pytest.raises(ValueError, match="time index"):
        Twist().set_params(dict(m.get_params(), t_lo=0.0))
    t = np.arange(200.0)
    s = TwistTS(periods=[24, 168], harmonics=[2, 1], n_restarts=1, n_steps=50).fit(t, np.sin(t / 3))
    s2 = TwistTS(periods=[1]).set_params(s.get_params())
    np.testing.assert_allclose(s2.predict(t), s.predict(t), atol=1e-12)


def test_seasonal_rejects_fractional_multipliers():
    with pytest.raises(ValueError):
        TwistTS(periods=[24], harmonics=[[1, 1.5]])


def test_seasonal_has_no_idle_stage():
    """Freezing exponents and shifts leaves a seasonal fit nothing to train, so stage 1 is
    skipped and every Adam step can change the parameters."""
    rng = np.random.default_rng(0)
    t = np.arange(24 * 20.0)
    y = np.sin(2 * np.pi * ((t % 24) / 24) ** 1.6) + 0.1 * rng.normal(size=t.size)
    m = TwistTS(smoother=None, periods=[24], harmonics=2, n_restarts=1, n_steps=40, lbfgs=False).fit(t, y)
    assert m.diagnostics_["stage1_steps"] == 0
    assert len(m.diagnostics_["loss_path"]) == 40
    assert m.diagnostics_["loss_path"][1] != m.diagnostics_["loss_path"][0]


def test_screening_finishes_only_the_best_restarts():
    """Every restart runs screen_steps Adam steps; the n_finish with the lowest objective then
    run exactly as they would have without screening."""
    rng = np.random.default_rng(0)
    t = np.arange(24 * 20.0)
    y = np.sin(2 * np.pi * ((t % 24) / 24) ** 1.6) + 0.1 * rng.normal(size=t.size)
    kw = dict(periods=[24], harmonics=2, n_restarts=5, n_steps=60)
    full = TwistTS(smoother=None, **kw, screen_steps=None).fit(t, y).diagnostics_["restarts"]
    scr = TwistTS(smoother=None, **kw, screen_steps=20, n_finish=2).fit(t, y).diagnostics_["restarts"]
    best = np.argsort([min(r["loss_path"][:20]) for r in full], kind="stable")[:2]
    assert sorted(best) == [i for i, r in enumerate(scr) if r["finished"]]
    for a, b in zip(full, scr):
        assert len(b["loss_path"]) == (60 if b["finished"] else 20)
        if b["finished"]:
            assert a["mse"] == b["mse"]


def test_choice_of_columns():
    X, y = _features()
    Z = np.column_stack([X, np.arange(150.0)])
    kw = dict(hidden=(2,), n_restarts=1, n_steps=5, lbfgs=False)
    f = Twist(**kw).fit(X, y).predict(X)
    np.testing.assert_array_equal(Twist(**kw).fit(Z, y, features=[0, 1]).predict(Z), f)
    one = Twist(**kw).fit(X[:, 1], y).predict(X[:, 1])
    np.testing.assert_array_equal(Twist(**kw).fit(Z, y, features=1).predict(Z), one)
    with pytest.raises(ValueError, match="no features"):
        Twist(**kw).fit(X, y, features=[])


@pytest.mark.parametrize("ridge", [1e-6, 0.1])
@pytest.mark.parametrize("general", [True, False])
def test_refit_head_on_training_data_reproduces_fit(general, ridge):
    """Same coefficients, with y far from mean 0 and sd 1; the large ridge makes the penalty
    matter, so a penalty on another scale would show."""
    rng = np.random.default_rng(3)
    t, x = np.arange(300.0), rng.uniform(-1, 1, 300)
    y = 30000 + 5000 * (np.sin(2 * np.pi * t / 24) + 0.5 * x + 0.2 * rng.normal(size=300))
    kw = dict(n_restarts=1, n_steps=50, ridge=ridge)
    if general:
        X = np.column_stack([x, t])
        m = Twist(hidden=(6, 4), **kw).fit(X, y)
    else:
        X = t
        m = TwistTS(smoother=None, periods=[24], harmonics=2, **kw).fit(X, y)
    fitted = m.coef_.numpy().copy()
    m.refit_head(X, y)
    np.testing.assert_allclose(m.coef_.numpy(), fitted, rtol=1e-6, atol=1e-6 * y.std())


@pytest.mark.parametrize("general", [True, False])
@pytest.mark.parametrize("lbfgs", [True, False])
def test_saving_the_best_iterate_into_a_buffer_changes_nothing(general, lbfgs):
    """Against a deep copy of the whole state at every improvement: the same objective, loss
    path and coefficients for the same seed. Without the polish the objective returned is the
    lowest one on the path, so the parameters restored are those of the best step."""
    rng = np.random.default_rng(4)
    t = np.arange(240.0)
    y = np.sin(2 * np.pi * t / 24) + 0.2 * rng.normal(size=240)
    base = Twist if general else TwistTS

    class DeepCopy(base):
        @staticmethod
        def _save(net, into=None):
            return copy.deepcopy(net.state_dict())

        @staticmethod
        def _restore(net, saved):
            net.load_state_dict(saved)

    kw = dict(n_restarts=2, n_steps=150, lr=0.05, lbfgs=lbfgs, seed=1, screen_steps=None)
    kw.update(dict(hidden=(4, 2)) if general else dict(periods=[24], harmonics=2))
    new, old = (cls(**kw).fit(t, y) for cls in (base, DeepCopy))
    for a, b in zip(new.diagnostics_["restarts"], old.diagnostics_["restarts"]):
        assert a["objective"] == b["objective"]
        np.testing.assert_array_equal(a["loss_path"], b["loss_path"])
        if not lbfgs:
            assert a["objective"] == pytest.approx(min(a["loss_path"]), rel=1e-9)
    np.testing.assert_array_equal(new.coef_.numpy(), old.coef_.numpy())


@pytest.mark.parametrize("positivity", ["exp", "softplus"])
def test_rprop_keeps_parameters_within_limits(positivity):
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, (600, 2))
    y = np.sin(60 * _angle(X[:, 0])) + 0.5 * X[:, 1] + 0.2 * rng.normal(size=600)
    kw = dict(hidden=(8, 4), n_restarts=2, n_steps=400, lbfgs=False, positivity=positivity)
    m = Twist(optimizer="rprop", **kw).fit(X, y)
    assert np.isfinite(m.predict(X)).all()
    for run in m.runs_:
        for layer in run["net"].layers:
            d = layer.exponents().detach().numpy()
            assert np.all((d > 0.0999) & (d < 10.001))


def test_rprop_in_the_seasonal_model_and_optimizer_names():
    t = np.arange(24 * 20.0)
    y = np.sin(2 * np.pi * (((t + 3) % 24) / 24) ** 1.6)
    m = TwistTS(smoother=None, periods=[24], harmonics=1, n_restarts=10, n_steps=400, optimizer="rprop",
                warp="power").fit(t, y)
    assert m.diagnostics_["mse"] < 1e-8 * np.var(y)
    with pytest.raises(ValueError, match="optimizer"):
        Twist(optimizer="sgd")


def test_rprop_limits_leave_fixed_exponents_alone():
    t = np.arange(200.0)
    m = Twist(hidden=(3, 2), n_restarts=1, n_steps=30, optimizer="rprop", fix_exponents=[1]).fit(t, np.sin(t / 6))
    np.testing.assert_array_equal(m.get_params()["layers"][1]["d"], [1.0, 1.0])


# ------------------------------------------------------------ level
def walk(n=700, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(float(n))
    return t, 50 + np.cumsum(0.2 * rng.normal(size=n)) + np.sin(2 * np.pi * t / 24) + 0.2 * rng.normal(size=n)


@pytest.mark.parametrize("level", ["lowess", "supsmu", "rw"])
def test_level_helps_with_a_random_walk_and_survives_get_params(level):
    t, y = walk()
    kw = dict(periods=[24], harmonics=1, n_restarts=2, n_steps=100, screen_steps=None)
    plain, m = (TwistTS(smoother=v, **kw).fit(t[:600], y[:600]) for v in (None, level))
    error = lambda m: np.sqrt(np.mean((m.predict(t[600:]) - y[600:]) ** 2))  # noqa: E731
    assert error(m) < error(plain)
    inside = m.predict(t[:600])                       # the first observation has no difference
    if level == "rw":                               # the mean of the rest is the drift, left out
        rest = (y[:600] - inside)[1:]
        np.testing.assert_allclose(np.var(rest), m.diagnostics_["mse"], rtol=1e-3)
    again = TwistTS(**kw).set_params(m.get_params())
    np.testing.assert_allclose(again.predict(t), m.predict(t), rtol=1e-10)


def test_level_span_and_flat_forecast():
    t, y = walk()
    kw = dict(periods=[24, 168], harmonics=1, n_restarts=1, n_steps=20)
    for level, width in (("lowess", 253), ("supsmu", 168)):
        s = TwistTS(smoother=level, **kw).fit(t, y)
        assert s.level_["span"] == width
        rest = y - np.interp(t, s.level_["t"], s.level_["values"])
        assert s.diagnostics_["mse"] == pytest.approx(np.mean((y - s.predict(t)) ** 2))
        c = s.coef_.clone()                           # the head is solved for the final level
        np.testing.assert_allclose(s._refit_head_prepared(s._prep_train, rest).coef_, c, rtol=1e-8, atol=1e-10)
        assert TwistTS(smoother=level, span=100, **kw).fit(t, y).level_["span"] == 100
        ahead = np.arange(700.0, 900.0)
        network = s._predict_prepared(s._prep(ahead))
        np.testing.assert_allclose(s.predict(ahead) - network, s.level_["values"][-1])
        s.refit_head(t, y)
        assert np.isfinite(s.predict(ahead)).all()


def test_differences_start_from_the_last_observation_without_a_drift():
    t, y = walk()
    kw = dict(periods=[24], harmonics=2, n_restarts=1, n_steps=20)
    m = TwistTS(smoother="rw", **kw).fit(t, y + 0.5 * t)
    order = np.random.default_rng(0).permutation(100)
    ahead = np.arange(700.0, 800.0)
    f = m.predict(ahead)
    np.testing.assert_allclose(m.predict(ahead[order])[:5], f[order][:5])            # any order, any steps
    network = lambda t: m._predict_prepared(m._prep(t))  # noqa: E731
    np.testing.assert_allclose(f, y[-1] + 0.5 * t[-1] + network(ahead) - network(t[-1:]))
    with pytest.raises(ValueError, match="refit_head"):
        m.refit_head(t, y)
    gap = np.delete(np.arange(700), 300)              # a missing hour
    g = TwistTS(smoother="rw", **kw).fit(t[gap], y[gap])
    assert len(g._prep_train["y"]) == 697
    assert np.isnan(g.predict(t)).tolist() == [True] + [False] * 699


def test_penalties_do_not_depend_on_how_slow_a_unit_is():
    """wave_power makes the ridge act on the changes: a slow cycle is not shrunk more."""
    from twist.layers import ridge_head
    t = torch.arange(5000, dtype=torch.float64)
    pairs = torch.arange(1, 5000), torch.arange(0, 4999)
    for period in (5, 1000):
        g = 2 * np.pi * t[:, None] / period
        y = torch.sin(g[:, 0])
        plain = float(ridge_head(g, y, 0.1)[0][1])
        assert float(ridge_head(g, y[1:] - y[:-1], 0.1, pairs)[0][1]) == pytest.approx(plain, rel=1e-3)


def test_level_arguments():
    with pytest.raises(ValueError, match="smoother"):
        TwistTS(smoother="spline")
    with pytest.raises(ValueError, match="span"):
        TwistTS(smoother="lowess", span=0)
    assert TwistTS().smoother == "theta"
    for name in ("level", "span", "unit_penalty"):               # not for cross-sections
        with pytest.raises(TypeError):
            Twist(**{name: 1})


def test_stl_window_is_that_of_r():
    from twist.level import stl_window
    # R: stl(x, "periodic")$win["t"] for these frequencies, n = 1000
    assert [stl_window(p, 1000) for p in (4, 7, 12, 14, 24, 168)] == [7, 11, 19, 23, 37, 253]


# ------------------------------------------------------------ harmonics="auto"
def daily_weekly(n=840, seed=0):
    t = np.arange(float(n))
    day, week = 2 * np.pi * ((t % 24) / 24) ** 1.5, 2 * np.pi * t / 168
    y = np.sin(day) + 0.6 * np.cos(2 * day) + 0.5 * np.sin(week) + 0.5 * np.sin(day + week)
    return t, y + 0.2 * np.random.default_rng(seed).normal(size=n)


def test_auto_finds_the_harmonics_and_a_cross_term():
    t, y = daily_weekly()
    m = TwistTS(periods=[24, 168], harmonics="auto", warp="power").fit(t, y)
    for term in ({0: 1}, {1: 1}, {0: 2}, {0: 1, 1: 1}):
        assert term in m.term_labels
    assert len(m.term_labels) <= 7
    assert abs(m.report()["exponents"][0] - 1.5) < 0.15
    assert set(m.diagnostics_["search"]["mse"]) == {"warped", "plain"}
    ahead = np.arange(840.0, 900.0)
    again = TwistTS().set_params(m.get_params())
    np.testing.assert_allclose(again.predict(ahead), m.predict(ahead), rtol=1e-8)
    order = np.random.default_rng(1).permutation(840)            # the order of the rows does not matter
    other = TwistTS(periods=[24, 168], harmonics="auto", warp="power").fit(t[order], y[order])
    assert other.term_labels == m.term_labels
    np.testing.assert_allclose(other.predict(ahead), m.predict(ahead), atol=1e-3)
    terms = m.multipliers                                        # a second fit searches again
    assert m.fit(t, y).multipliers == terms


@pytest.mark.parametrize("level", [None, "rw"])
@pytest.mark.parametrize("warp", ["power", "tan"])
def test_the_search_computes_the_same_head_and_fit_as_the_model(warp, level):
    """Also after averaging the observations at the same position in the cycles."""
    from twist.search import Path
    t, y = daily_weekly(500)
    m = TwistTS(periods=[24, 168], harmonics="auto", warp=warp, smoother=level)
    p = Path(t, y, m, lambda z: np.zeros(len(z)), True)
    p.grow()
    assert len(p.u) == 168
    key = "d" if warp == "power" else "k"
    N = np.array(p.terms)
    start = {"warp": warp, "m": [24, 168], "N": N, "t0": p.theta[:2] * [24, 168], key: np.exp(p.theta[2:])}
    m.n_restarts, m.n_steps, m.lbfgs = 1, 0, False               # the head alone
    m.fit(t, y, start=start)
    ahead = np.arange(500.0, 600.0)
    np.testing.assert_allclose(p.forecast(ahead), m.predict(ahead), atol=1e-8)


def test_auto_arguments_and_short_samples():
    with pytest.raises(ValueError, match="auto"):
        TwistTS(harmonics="all")
    with pytest.raises(ValueError, match="auto"):
        TwistTS(periods=[24, 168], harmonics=["auto", "all"])
    with pytest.raises(ValueError, match="one entry per clock"):
        TwistTS(periods=[24, 168], harmonics=["auto"])
    t, y = daily_weekly(400)                                     # under three weeks
    with pytest.raises(ValueError) as e:
        TwistTS(periods=[24, 168]).fit(t, y)                     # auto is the default: no fallback
    message = str(e.value)
    assert "period 168 repeats 2.38 times" in message and "period 24 " not in message
    assert "harmonics=['auto', 3] for periods (24, 168)" in message
    with pytest.raises(ValueError, match=r"harmonics=\['auto', 3\]"):
        TwistTS(periods=[24, 168], harmonics=["auto", "auto"]).fit(t, y)
    given = TwistTS(periods=[24], harmonics="auto", cross_terms=[], fix_exponents=True).fit(t, y)
    np.testing.assert_array_equal(given.report()["exponents"], [1.0])


def test_auto_with_differences():
    """The search finds the terms in the changes of a random walk with cycles; their number is
    chosen less reliably, since every forecast starts from one noisy observation."""
    from twist.search import Path
    t, y = daily_weekly()
    y = y + np.cumsum(0.1 * np.random.default_rng(3).normal(size=840))
    m = TwistTS(periods=[24, 168], smoother="rw").fit(t, y)
    assert np.isfinite(m.predict(np.arange(840.0, 1000.0))).all()
    p = Path(t, y, m, None, True)
    for _ in range(3):
        p.grow()
    assert [2, 0] in p.terms and [1, 1] in p.terms


# ------------------------------------------------------------ hidden="auto"
def test_growth_finds_an_interaction_and_ignores_the_other_features():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(500, 4))
    truth = 8 * (X[:, 0] - 0.5) * (X[:, 1] - 0.5)
    m = Twist().fit(X[:400], truth[:400] + 0.3 * rng.normal(size=400))
    assert np.sqrt(np.mean((m.predict(X[400:]) - truth[400:]) ** 2)) < 0.15
    mse = m.diagnostics_["search"]["mse"]
    assert m.hidden == (int(np.argmin(mse)),) and len(mse) == m.hidden[0] + 5     # patience of 4
    again = Twist().fit(X[:400], truth[:400] + 0.0)              # the settings are restored
    assert again.auto and again.n_restarts == 20 and again.lbfgs


def test_growth_takes_no_units_in_most_noise_series():
    rng = np.random.default_rng(1)
    none = []
    for _ in range(20):
        y = 5 + rng.normal(size=200)
        m = Twist().fit(rng.uniform(size=(200, 3)), y)
        none.append(m.hidden == (0,))
        if none[-1]:
            np.testing.assert_allclose(m.predict(np.zeros((2, 3))), y.mean())
            assert m.report()["exponents"][0].shape == (0,)
    assert np.mean(none) > 0.7


def test_growth_slopes_are_the_derivatives_of_the_phases():
    from twist.growth import Units
    rng = np.random.default_rng(2)
    x = rng.uniform(0.05, 1, (50, 4))
    theta = np.column_stack([rng.uniform(0, 5, (2, 4)), rng.uniform(-0.7, 0.7, 2)])
    _, slopes = Units.phases(theta, x, True)
    for k in range(2):
        for i in range(5):
            h = np.zeros((2, 5))
            h[k, i] = 1e-6
            numeric = (Units.phases(theta + h, x) - Units.phases(theta - h, x))[:, k] / 2e-6
            np.testing.assert_allclose(slopes[k][:, i], numeric, atol=1e-6)


def test_growth_arguments_constant_columns_and_small_samples():
    for kw in (dict(hidden="all"), dict(fix_exponents=True), dict(lambda_exponent=1.0), dict(sharing=["shared"])):
        with pytest.raises(ValueError, match="auto"):
            Twist(**kw)
    with pytest.raises(ValueError, match="TwistTS"):
        Twist(alias_penalty=1.0)
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(12), rng.uniform(size=12), rng.integers(0, 2, 12)])
    assert np.isfinite(Twist().fit(X, X[:, 1]).predict(X)).all()
    np.testing.assert_allclose(Twist().fit(X, np.full(12, 3.0)).predict(X), 3.0)


# ------------------------------------------------------------ features in TwistTS
def heated(n=700, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(float(n))
    slow = np.convolve(rng.normal(size=n + 200), np.exp(-np.arange(201) / 60), "valid")
    X = np.column_stack([12 + 5 * np.sin(2 * np.pi * t / 24 - 2) + 0.9 * slow, rng.uniform(size=n)])
    f = 0.015 * (X[:, 0] - 14) ** 2
    y = np.cumsum(0.03 * rng.normal(size=n)) + np.sin(2 * np.pi * ((t % 24) / 24) ** 1.5) + f
    return t, y + 0.2 * rng.normal(size=n), X, f


@pytest.mark.parametrize("level", ["lowess", "supsmu", "rw"])
def test_features_are_not_taken_over_by_the_level(level):
    t, y, X, f = heated()
    kw = dict(periods=[24], warp="power", harmonics=2, smoother=level, n_restarts=4)     # by hand below: u ** d
    m = TwistTS(**kw).fit(t[:600], y[:600], X[:600])
    assert np.std(m.feature_effect(X[:600]) - f[:600]) < 0.15 * np.std(f[:600])
    p = m.predict(t[600:], X[600:])
    error = lambda p: np.mean((p - y[600:]) ** 2)  # noqa: E731
    assert error(p) < error(TwistTS(**kw).fit(t[:600], y[:600]).predict(t[600:]))
    again = TwistTS().set_params(m.get_params())
    np.testing.assert_allclose(again.predict(t[600:], X[600:]), p, rtol=1e-10)
    # the parts, computed from the parameters
    P, F = m.get_params(), m.get_params()["features"]
    s = 2 * (X[600:] - F["feat_lo"]) / (F["feat_hi"] - F["feat_lo"]) - 1
    th = np.arccos(np.clip(0.99 * s, -0.99, 0.99)) / np.pi
    z = np.stack([th, 1 - th], 2).reshape(100, -1) @ F["w"].T
    g = F["w"].sum(1) * (z / F["w"].sum(1)) ** F["d"]
    c = 2 * np.pi * (((t[600:, None] + P["t0"]) % P["m"]) / P["m"]) ** P["d"] @ P["N"].T
    by_hand = P["c0"] + np.sin(c) @ P["a"] + np.cos(c) @ P["e"] + np.sin(g) @ F["a"] + np.cos(g) @ F["e"]
    np.testing.assert_allclose(p - by_hand, P["level"]["values"][-1] if level != "rw" else (p - by_hand)[0])


def test_features_without_a_level_and_refit():
    t, y, X, f = heated()
    y = y - y + f + np.sin(2 * np.pi * t / 24) + 0.2 * np.random.default_rng(1).normal(size=700)
    m = TwistTS(periods=[24], harmonics=2, smoother=None, n_restarts=4).fit(t, y, X)
    p = m.predict(t, X)
    assert np.mean((y - p) ** 2) == pytest.approx(m.diagnostics_["mse"])
    np.testing.assert_allclose(m.refit_head(t, y, X).predict(t, X), p, atol=1e-6)


def test_features_arguments():
    t, y, X, _ = heated(300)
    m = TwistTS(periods=[24], harmonics=1, n_restarts=2, n_steps=20).fit(t, y, X)
    for bad in (None, X[:, :1], X[:5]):
        with pytest.raises(ValueError, match="X|features"):
            m.predict(t, bad)
    with pytest.raises(ValueError, match="without features"):
        m.fit(t, y).predict(t, X)
    assert "features" not in m.get_params()


@pytest.mark.parametrize("irregular", [False, True])
def test_the_matrix_of_lowess_is_that_of_greybox(irregular):
    from twist.level import smooth, smoother
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 400, 400)) if irregular else np.arange(400.0)
    t = np.r_[t, t[3]]                                           # the same time twice
    Z = rng.normal(size=(401, 2)).cumsum(0)
    for span in (3, 37, 253, 900):
        for method in ("lowess", "supsmu"):
            level, times, _ = smoother(method, t, span)
            for k in range(2):
                np.testing.assert_allclose(level(Z)[:, k], smooth(method, t, Z[:, k], span)[1], atol=1e-9)


def test_the_lowess_window_without_gaps_is_as_before():
    from twist.level import _share
    for n in (5, 40, 400):
        for step in (1.0, 0.25):
            times = np.arange(n) * step
            for span in (2, 37, 253, 1e4):
                before = float(np.clip(span / (times[-1] - times[0]) * (n - 1) / n, min(1.0, 3 / n), 1.0))
                assert _share(times, span) == pytest.approx(before, rel=1e-12)


def test_a_gap_does_not_narrow_the_lowess_window():
    # away from the gap and the ends, the level of a series with a gap is that of the whole series
    from twist.level import smooth
    rng = np.random.default_rng(3)
    t = np.arange(600.0)
    y = rng.normal(size=600).cumsum()
    keep = (t < 250) | (t >= 400)
    span = 37
    full = smooth("lowess", t, y, span)[1]
    gapped = smooth("lowess", t[keep], y[keep], span)[1]
    far = (np.abs(t[keep] - 250) > 2 * span) & (np.abs(t[keep] - 400) > 2 * span) \
        & (t[keep] > 2 * span) & (t[keep] < 600 - 2 * span)
    np.testing.assert_allclose(gapped[far], full[keep][far], atol=1e-9)


def test_missing_values_are_dropped():
    rng = np.random.default_rng(4)
    t = np.arange(300.0)
    y = np.sin(2 * np.pi * t / 12) + 0.05 * t + 0.2 * rng.normal(size=300)
    y[[5, 6, 7, 100, 250]] = np.nan
    seen = np.isfinite(y)
    kw = dict(periods=[12], harmonics=1, n_restarts=2, n_steps=50)
    a = TwistTS(**kw).fit(t, y)
    b = TwistTS(**kw).fit(t[seen], y[seen])
    np.testing.assert_allclose(a.predict(t), b.predict(t), atol=1e-10)
    np.testing.assert_allclose(a.refit_head(t, y).predict(t), b.refit_head(t[seen], y[seen]).predict(t), atol=1e-10)


def test_auto_and_fixed_harmonics_mixed():
    """Two years of hourly data with an annual cycle: too few years to search its harmonics
    (ValueError), but with them given the daily and weekly ones are searched, with origins from
    the week, and the given annual harmonics are recovered."""
    n = 2 * 8766
    t = np.arange(float(n))
    day, week, year = 2 * np.pi * ((t % 24) / 24) ** 1.5, 2 * np.pi * t / 168, 2 * np.pi * t / 8766
    annual = np.cos(year) + 0.5 * np.sin(2 * year) + 0.3 * np.cos(3 * year)
    y = np.sin(day) + 0.6 * np.cos(2 * day) + 0.5 * np.sin(week) + annual
    y = y + 0.2 * np.random.default_rng(0).normal(size=n)
    with pytest.raises(ValueError, match=r"period 8766 repeats 2.00 times.*harmonics=\['auto', 'auto', 3\]"):
        TwistTS(periods=[24, 168, 8766]).fit(t, y)
    m = TwistTS(periods=[24, 168, 8766], harmonics=["auto", "auto", 3]).fit(t, y)
    labels = m.term_labels
    assert [lab for lab in labels if 2 in lab] == [{2: 1}, {2: 2}, {2: 3}]     # as given, no cross terms
    assert {0: 2} in labels and {1: 1} in labels and len(labels) > 5          # searched
    p, g = m.get_params(), m.phases(t)
    yearly = p["N"][:, 2] != 0
    fitted = np.sin(g[:, yearly]) @ p["a"][yearly] + np.cos(g[:, yearly]) @ p["e"][yearly]
    assert np.sqrt(np.mean((fitted - fitted.mean() - annual) ** 2)) < 0.05 * annual.std()


def test_a_list_of_auto_is_auto_and_ints_are_not_searched():
    t, y = daily_weekly()
    ahead = np.arange(840.0, 1000.0)
    auto = TwistTS(periods=[24, 168], harmonics="auto").fit(t, y)
    listed = TwistTS(periods=[24, 168], harmonics=["auto", "auto"]).fit(t, y)
    assert listed.multipliers == auto.multipliers
    np.testing.assert_array_equal(listed.predict(ahead), auto.predict(ahead))
    assert not TwistTS(periods=[24, 168], harmonics=[3, 2]).auto
    m = TwistTS(periods=[24, 168], harmonics=["auto", 2]).fit(t, y)
    assert [lab for lab in m.term_labels if 1 in lab] == [{1: 1}, {1: 2}]       # no cross terms with the week
