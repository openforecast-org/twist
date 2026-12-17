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

from twist.general import on_grid
from twist import SeasonalTwist, Twist

torch.set_num_threads(1)


def _mixed_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float) + 100.0
    x1 = rng.normal(size=n)
    x2 = rng.uniform(-5, 5, size=n)
    y = np.sin(t / 7) + 0.5 * x1 + np.cos(x2) + 0.1 * rng.normal(size=n)
    return np.column_stack([x1, t, x2]), y


# ---------------------------------------------------------------- initialisation
@pytest.mark.parametrize("hidden,positivity,sharing", [
    ((8,), "exp", None),
    ((12, 6), "exp", None),
    ((10, 6, 4), "softplus", ["individual", "individual", "shared"]),
])
@pytest.mark.parametrize("use_time,use_features", [(True, True), (True, False), (False, True)])
def test_init_positive_and_finite_gradients(hidden, positivity, sharing, use_time, use_features):
    X, y = _mixed_data()
    m = Twist(hidden=hidden, positivity=positivity, sharing=sharing, n_restarts=1, n_steps=0,
              lbfgs=False, max_cycles=20)
    m.fit(X, y, features=[0, 2] if use_features else None, time=1 if use_time else None)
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
    if m.init_used_ == "spread":   # phase ranges between 0.5 and max_cycles cycles
        g1 = m.hidden_values()[0]
        cycles = (g1.max(0) - g1.min(0)) / (2 * math.pi)
        assert cycles.min() >= 0.5 - 1e-9 and cycles.max() <= 20 + 1e-9


def test_mixing_weights_and_dominant_angle_random():
    X, y = _mixed_data()
    m = Twist(hidden=(40,), n_restarts=1, n_steps=0, lbfgs=False).fit(X, y, features=[0, 2], time=1)
    p = m.get_params()["layers"][0]["p"]
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-14)
    dominant_first = p[:, 0] > p[:, 1]          # feature 0: theta vs its mirror
    assert 5 < dominant_first.sum() < 35


# ---------------------------------------------------------------- d = 1 -> Fourier
@pytest.mark.parametrize("hidden", [(5,), (6, 4)])
def test_general_fixed_exponents_matches_sinusoid_least_squares(hidden):
    rng = np.random.default_rng(3)
    t = np.arange(10.0, 210.0)
    y = np.sin(2 * np.pi * t / 23) + 0.7 * np.cos(2 * np.pi * t / 61) + 0.2 * rng.normal(size=t.size)
    m = Twist(hidden=hidden, fix_exponents=True, ridge=0.0, n_restarts=2, n_steps=300,
              lbfgs=False).fit(t[:, None], y, time=0)
    P = m.get_params()
    for L in P["layers"]:
        assert np.all(L["d"] == 1.0)
    # with d = 1 every phase is linear in t; its slope is the frequency
    L0 = P["layers"][0]
    slope = L0["A"] / ((1 + L0["s"]) * m.t_range_)
    for L in P["layers"][1:]:
        slope = L["w"] @ slope

    def design(tt):
        return np.column_stack([np.ones_like(tt), np.sin(np.outer(tt, slope)), np.cos(np.outer(tt, slope))])

    coef, *_ = np.linalg.lstsq(design(t), y, rcond=None)
    np.testing.assert_allclose(m.predict(t[:, None]), design(t) @ coef, atol=1e-8)
    t_new = np.arange(10.0, 300.0)            # runs past the end of the training sample
    np.testing.assert_allclose(m.predict(t_new[:, None]), design(t_new) @ coef, atol=1e-8)


# ---------------------------------------------------------------- seasonal, d = 1 -> HR
def test_seasonal_fixed_exponents_matches_harmonic_regression():
    rng = np.random.default_rng(4)
    t = np.arange(24 * 7 * 6, dtype=float)
    y = (np.sin(2 * np.pi * t / 24) + 0.4 * np.cos(4 * np.pi * t / 24)
         + 0.6 * np.sin(2 * np.pi * t / 168 + 1) + 0.2 * rng.normal(size=t.size))
    terms = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (1, 1)]      # (n_daily, n_weekly)
    m = SeasonalTwist(level=None, periods=[24, 168], harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}],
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
def test_general_recovers_exponent(d_true):
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 200)
    y = np.sin(2 * np.pi * 3 * t ** d_true) + 0.1 * rng.normal(size=t.size)
    m = Twist(hidden=(1,)).fit(t[:, None], y, time=0)           # default settings
    d_best = float(m.report()["exponents"][0][0])
    d_all = np.array([r["exponents"][0][0] for r in m.diagnostics_["restarts"]])
    print(f"\nd_true={d_true}: best d={d_best:.3f}; restarts={np.round(d_all, 3)}")
    assert abs(d_best - d_true) < 0.1
    assert (np.abs(d_all - d_true) < 0.1).sum() >= 2, "at least two restarts should agree"
    assert m.diagnostics_["mse"] < 0.015                          # noise variance is 0.01
    assert m.diagnostics_["floor_hits_training"] == 0


# ---------------------------------------------------------------- recover warp, seasonal
def test_seasonal_recovers_warp():
    rng = np.random.default_rng(2)
    t = np.arange(24 * 60, dtype=float)
    u = (t % 24) / 24
    d_true = 1.8
    y = np.sin(2 * np.pi * u ** d_true) + 0.5 * np.cos(4 * np.pi * u ** d_true) + 0.1 * rng.normal(size=t.size)
    m = SeasonalTwist(level=None, periods=[24], harmonics=3).fit(t, y)           # default settings
    rep = m.report()
    print(f"\nseasonal: d={rep['exponents']}, t0={rep['t0']}, restarts="
          f"{[np.round(r['exponents'], 3).tolist() for r in rep['diagnostics']['restarts']]}")
    assert abs(rep["exponents"][0] - d_true) < 0.1
    assert rep["diagnostics"]["mse"] < 0.012
    assert rep["diagnostics"]["max_phase_step"] < math.pi


# ---------------------------------------------------------------- interface
def test_mixed_inputs_predict_and_report():
    X, y = _mixed_data()
    m = Twist(hidden=(10, 5), n_restarts=2, n_steps=200, alias_penalty=1.0,
              lambda_mu=1e-3, lambda_dev=1e-3).fit(X, y, features=[0, 2], time=1)
    assert m.init_used_ == "periodogram"        # regular time, so also next to features
    X_new = X.copy()
    X_new[:, 0] *= 10          # far outside the training range: clipped
    X_new[:, 1] += 150         # time past the end of the sample
    assert np.all(np.isfinite(m.predict(X_new)))
    rep = m.report()
    for key in ("exponents", "layers", "c0", "a", "e", "diagnostics", "shifts_original_units"):
        assert key in rep
    diag = rep["diagnostics"]
    assert diag["phase_range"].shape == (5, 2)
    assert len(diag["restarts"]) == 2 and "max_phase_step_over_pi" in diag
    assert np.ptp(rep["exponents"][1]) == 0                     # shared layer
    np.testing.assert_array_equal(rep["layers"][-1]["b"], 0)    # no last-layer offset


def test_get_set_params_roundtrip():
    X, y = _mixed_data()
    m = Twist(hidden=(6, 3), n_restarts=1, n_steps=50).fit(X, y, features=[0, 2], time=1)
    m2 = Twist(hidden=(6, 3)).set_params(m.get_params(), features=[0, 2], time=1)
    np.testing.assert_allclose(m2.predict(X), m.predict(X), atol=1e-12)
    t = np.arange(200.0)
    s = SeasonalTwist(periods=[24, 168], harmonics=[2, 1], n_restarts=1, n_steps=50).fit(t, np.sin(t / 3))
    s2 = SeasonalTwist(periods=[1]).set_params(s.get_params())
    np.testing.assert_allclose(s2.predict(t), s.predict(t), atol=1e-12)


def test_aliasing_measures_time_derivative_only():
    """Features jumping between consecutive rows must not inflate the aliasing measure."""
    rng = np.random.default_rng(0)
    n = 100
    t = np.arange(n, dtype=float)
    x = rng.uniform(-1, 1, n)                 # wildly different between rows
    m = Twist(hidden=(4,), n_restarts=1, n_steps=0, lbfgs=False, max_cycles=2)
    m.fit(np.column_stack([x, t]), np.sin(t / 5), features=[0], time=1)
    steps = m.net_.phase_steps(m._prep_train)
    with torch.enable_grad():
        prep = dict(m._prep_train)
        t_req = prep["t"].clone().requires_grad_(True)
        prep["t"] = t_req
        g = m.net_(prep)
        dg = torch.autograd.grad(g[:, 0].sum(), t_req)[0]
    np.testing.assert_allclose(steps[:, 0].detach().numpy(), dg.numpy() / (n - 1), rtol=1e-12)


def test_seasonal_rejects_fractional_multipliers():
    with pytest.raises(ValueError):
        SeasonalTwist(periods=[24], harmonics=[[1, 1.5]])


def test_seasonal_has_no_idle_stage():
    """Freezing exponents and shifts leaves a seasonal fit nothing to train, so stage 1 is
    skipped and every Adam step can change the parameters."""
    rng = np.random.default_rng(0)
    t = np.arange(24 * 20.0)
    y = np.sin(2 * np.pi * ((t % 24) / 24) ** 1.6) + 0.1 * rng.normal(size=t.size)
    m = SeasonalTwist(level=None, periods=[24], harmonics=2, n_restarts=1, n_steps=40, lbfgs=False).fit(t, y)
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
    full = SeasonalTwist(level=None, **kw, screen_steps=None).fit(t, y).diagnostics_["restarts"]
    scr = SeasonalTwist(level=None, **kw, screen_steps=20, n_finish=2).fit(t, y).diagnostics_["restarts"]
    best = np.argsort([min(r["loss_path"][:20]) for r in full], kind="stable")[:2]
    assert sorted(best) == [i for i, r in enumerate(scr) if r["finished"]]
    for a, b in zip(full, scr):
        assert len(b["loss_path"]) == (60 if b["finished"] else 20)
        if b["finished"]:
            assert a["mse"] == b["mse"]


def _feature_and_daily_cycle(n=24 * 60):
    rng = np.random.default_rng(3)
    t, x = np.arange(float(n)), rng.normal(size=n)
    return np.column_stack([x, t]), np.sin(2 * np.pi * t / 24 + 0.7) + 0.5 * x + 0.1 * rng.normal(size=n)


def test_auto_start_finds_a_fast_cycle_next_to_a_feature():
    """60 cycles over the sample, far above max_cycles=10: one restart on a small network."""
    X, y = _feature_and_daily_cycle()
    m = Twist(hidden=(4, 4), n_restarts=1, n_steps=300).fit(X, y, features=[0], time=1)
    assert m.init_used_ == "periodogram"
    assert m.diagnostics_["mse"] < 0.02                       # noise variance 0.01


def test_features_default_to_every_column_but_time():
    X, y = _feature_and_daily_cycle(200)
    kw = dict(hidden=(2,), n_restarts=1, n_steps=5, lbfgs=False)
    explicit = Twist(**kw).fit(X, y, features=[0], time=1).predict(X)
    np.testing.assert_array_equal(Twist(**kw).fit(X, y, time=1).predict(X), explicit)
    np.testing.assert_array_equal(Twist(**kw).fit(X, y, time=-1).predict(X), explicit)
    alone = Twist(**kw).fit(X, y, features=[], time=1).predict(X)
    np.testing.assert_array_equal(Twist(**kw).fit(X[:, 1], y, time=0).predict(X[:, 1]), alone)


def _starting_cycles(X, y, **kw):
    """Cycles over the sample with which the first unit starts."""
    m = Twist(n_restarts=1, n_steps=0, lbfgs=False, **kw).fit(X, y, time=1)
    assert m.init_used_ == "periodogram"
    return np.ptp(m.hidden_values(X)[0][:, 0]) / (2 * np.pi)


def test_periodogram_start_survives_gaps_clock_changes_and_irregular_times():
    X, y = _feature_and_daily_cycle()                         # 60 cycles
    rng = np.random.default_rng(0)
    cases = {"complete": (X, y), "one missing": (np.delete(X, 700, 0), np.delete(y, 700))}
    keep = np.sort(rng.permutation(len(y))[:int(0.8 * len(y))])
    cases["20% missing"] = (X[keep], y[keep])
    clock = X.copy()
    clock[500:1000, 1] -= 1                                   # an hour twice, then one missing
    cases["clock change"] = (clock, y)
    t = np.sort(rng.uniform(0, 1440, 1440))
    cases["irregular"] = (np.column_stack([X[:, 0], t]), np.sin(2 * np.pi * t / 24) + 0.5 * X[:, 0])
    for name, (A, b) in cases.items():
        assert abs(_starting_cycles(A, b, hidden=(4, 4)) - 60) < 1, name


def test_on_grid_returns_regular_data_unchanged():
    y = np.random.default_rng(0).normal(size=1001)
    np.testing.assert_array_equal(on_grid(np.linspace(0, 1, 1001), y), y)


def test_time_alone_passes_every_frequency_through_the_layers():
    """Two cycles, two layers: each phase starts at one of the periodogram frequencies."""
    t = np.arange(960.0)
    y = np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 160)
    m = Twist(hidden=(5, 2), n_restarts=1, n_steps=0, lbfgs=False).fit(t, y, time=0)
    cycles = np.ptp(m.phases(t), axis=0) / (2 * np.pi)
    np.testing.assert_allclose(np.sort(cycles), [6, 40], atol=0.1)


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
        m = Twist(hidden=(6, 4), **kw).fit(X, y, time=1)
    else:
        X = t
        m = SeasonalTwist(level=None, periods=[24], harmonics=2, **kw).fit(X, y)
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
    base = Twist if general else SeasonalTwist

    class DeepCopy(base):
        @staticmethod
        def _save(net, into=None):
            return copy.deepcopy(net.state_dict())

        @staticmethod
        def _restore(net, saved):
            net.load_state_dict(saved)

    kw = dict(n_restarts=2, n_steps=150, lr=0.05, lbfgs=lbfgs, seed=1, screen_steps=None)
    kw.update(dict(hidden=(4, 2)) if general else dict(periods=[24], harmonics=2))
    new, old = (cls(**kw).fit(t, y, **({"time": 0} if general else {})) for cls in (base, DeepCopy))
    for a, b in zip(new.diagnostics_["restarts"], old.diagnostics_["restarts"]):
        assert a["objective"] == b["objective"]
        np.testing.assert_array_equal(a["loss_path"], b["loss_path"])
        if not lbfgs:
            assert a["objective"] == pytest.approx(min(a["loss_path"]), rel=1e-9)
    np.testing.assert_array_equal(new.coef_.numpy(), old.coef_.numpy())


@pytest.mark.parametrize("positivity", ["exp", "softplus"])
def test_rprop_fits_more_closely_and_keeps_parameters_within_limits(positivity):
    """Fast cycle next to features, where Adam's steps are too large for the fast units."""
    rng = np.random.default_rng(5)
    t, x = np.arange(600.0), rng.uniform(-1, 1, 600)
    y = np.sin(2 * np.pi * t / 12) + 0.5 * x + 0.2 * rng.normal(size=600)
    X = np.column_stack([x, t])
    kw = dict(hidden=(8, 4), n_restarts=2, n_steps=400, lbfgs=False, positivity=positivity)
    adam, rprop = (Twist(optimizer=o, **kw).fit(X[:500], y[:500], time=1) for o in ("adam", "rprop"))
    assert rprop.diagnostics_["mse"] < adam.diagnostics_["mse"]
    for run in rprop.runs_:
        for layer in run["net"].layers:
            d = layer.exponents().detach().numpy()
            assert np.all((d > 0.0999) & (d < 10.001))
        s = run["net"].layers[0].shifts().detach().numpy()
        assert np.all((s > 0.99e-4) & (s < 10.001))
    assert np.isfinite(rprop.predict(X)).all()


def test_rprop_in_the_seasonal_model_and_optimizer_names():
    t = np.arange(24 * 20.0)
    y = np.sin(2 * np.pi * (((t + 3) % 24) / 24) ** 1.6)
    m = SeasonalTwist(level=None, periods=[24], harmonics=1, n_restarts=10, n_steps=400, optimizer="rprop").fit(t, y)
    assert m.diagnostics_["mse"] < 1e-8 * np.var(y)
    with pytest.raises(ValueError, match="optimizer"):
        Twist(optimizer="sgd")


def test_rprop_limits_leave_fixed_exponents_alone():
    t = np.arange(200.0)
    m = Twist(hidden=(3, 2), n_restarts=1, n_steps=30, optimizer="rprop", fix_exponents=[1]).fit(t, np.sin(t / 6), time=0)
    np.testing.assert_array_equal(m.get_params()["layers"][1]["d"], [1.0, 1.0])


def test_unit_penalty_switches_off_the_units_that_are_not_needed():
    rng = np.random.default_rng(0)
    t = np.arange(400.0)
    y = np.sin(2 * np.pi * t / 25) + 0.3 * rng.normal(size=400)
    kw = dict(hidden=(8,), n_restarts=2, n_steps=800, optimizer="rprop")
    plain, m = Twist(**kw).fit(t[:300], y[:300], time=0), Twist(unit_penalty=1.0, **kw).fit(t[:300], y[:300], time=0)
    on = m.report()["units_on"]
    assert plain.report()["units_on"].all() and 1 <= on.sum() < 8
    truth = np.sin(2 * np.pi * t[300:] / 25)
    assert np.mean((m.predict(t[300:]) - truth) ** 2) < np.mean((plain.predict(t[300:]) - truth) ** 2)
    # the reported error is that of the returned fit, and a refit on the same data changes nothing
    c = m.coef_.clone()
    np.testing.assert_allclose(np.mean((y[:300] - m.predict(t[:300])) ** 2), m.diagnostics_["mse"], rtol=1e-10)
    m.refit_head(t[:300], y[:300])
    np.testing.assert_allclose(m.coef_, c, rtol=1e-6, atol=1e-10)
    assert np.array_equal(m.report()["units_on"], on)


def test_unit_penalty_objective_is_rmse_plus_the_sum_of_amplitudes():
    """At the best gates and noise level the objective is rmse + lam * sum of amplitudes."""
    t = np.arange(200.0)
    y = np.sin(t / 5) + 0.2 * np.random.default_rng(1).normal(size=200)
    m = Twist(hidden=(3,), n_restarts=1, n_steps=1, ridge=0.0, optimizer="rprop", unit_penalty=1.0).fit(t, y, time=0)
    prep, net = m._prep_train, m.net_
    with torch.no_grad():
        g = net(prep)
        for _ in range(3000):      # alternate: coefficients, then gates and noise level
            obj, mse, c = m._head_objective(g, net, prep)
            net.log_gate.copy_(torch.log(m._unit_amplitudes(c, g, prep).clamp(min=1e-12)))
            net.log_noise.copy_(0.5 * torch.log(mse))
    lam = np.sqrt(np.log(200 / 0.1) / 200)
    expected = float(torch.sqrt(mse) + lam * m._unit_amplitudes(c, g, prep).sum())
    assert float(obj) == pytest.approx(expected, rel=1e-6)


def test_unit_penalty_arguments():
    with pytest.raises(ValueError, match="rprop"):
        Twist(unit_penalty=1.0)
    with pytest.raises(ValueError, match="negative"):
        Twist(unit_penalty=-1.0, optimizer="rprop")


# ------------------------------------------------------------ level
def walk(n=700, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(float(n))
    return t, 50 + np.cumsum(0.2 * rng.normal(size=n)) + np.sin(2 * np.pi * t / 24) + 0.2 * rng.normal(size=n)


@pytest.mark.parametrize("level", ["lowess", "supsmu", "diff"])
def test_level_helps_with_a_random_walk_and_survives_get_params(level):
    t, y = walk()
    kw = dict(hidden=(4,), n_restarts=2, n_steps=300)
    plain, m = Twist(**kw).fit(t[:600], y[:600], time=0), Twist(level=level, **kw).fit(t[:600], y[:600], time=0)
    error = lambda m: np.sqrt(np.mean((m.predict(t[600:]) - y[600:]) ** 2))  # noqa: E731
    assert error(m) < error(plain)
    inside = m.predict(t[:600])                       # the first observation has no difference
    rest = (y[:600] - inside)[np.isfinite(inside)]
    if level == "diff":                               # its mean is the drift, which is left out
        rest = rest - rest.mean()
    np.testing.assert_allclose(np.mean(rest ** 2), m.diagnostics_["mse"], rtol=1e-3)
    again = Twist(**kw).set_params(m.get_params(), time=0)
    np.testing.assert_allclose(again.predict(t), m.predict(t), rtol=1e-10)
    s = SeasonalTwist(periods=[24], harmonics=1, n_restarts=2, n_steps=100, screen_steps=None, level=level)
    assert error(s.fit(t[:600], y[:600])) < error(plain)
    s2 = SeasonalTwist(periods=[24], harmonics=1).set_params(s.get_params())
    np.testing.assert_allclose(s2.predict(t), s.predict(t), rtol=1e-10)


def test_level_span_and_flat_forecast():
    t, y = walk()
    kw = dict(hidden=(4,), n_restarts=1, n_steps=50)
    for level, width in (("lowess", 1.75), ("supsmu", 1.0)):
        m = Twist(level=level, **kw).fit(t, y, time=0)
        assert m.level_["span"] == pytest.approx(24 * width, rel=0.02)
        s = SeasonalTwist(periods=[24, 168], harmonics=1, n_restarts=1, n_steps=20, level=level).fit(t, y)
        assert s.level_["span"] == (253 if level == "lowess" else 168)
        rest = y - np.interp(t, s.level_["t"], s.level_["values"])
        assert s.diagnostics_["mse"] == pytest.approx(np.mean((y - s.predict(t)) ** 2))
        c = s.coef_.clone()                           # the head is solved for the final level
        np.testing.assert_allclose(s._refit_head_prepared(s._prep_train, rest).coef_, c, rtol=1e-8, atol=1e-10)
        assert Twist(level=level, span=100, **kw).fit(t, y, time=0).level_["span"] == 100
        ahead = np.arange(700.0, 900.0)
        network = m._predict_prepared(m._encode(None, ahead))
        np.testing.assert_allclose(m.predict(ahead) - network, m.level_["values"][-1])
        m.refit_head(t, y)
        assert np.isfinite(m.predict(ahead)).all()


def test_differences_start_from_the_last_observation_without_a_drift():
    t, y = walk()
    m = Twist(hidden=(4,), n_restarts=1, n_steps=50, level="diff").fit(t, y + 0.5 * t, time=0)
    order = np.random.default_rng(0).permutation(100)
    ahead = np.arange(700.0, 800.0)
    f = m.predict(ahead)
    np.testing.assert_allclose(m.predict(ahead[order])[:5], f[order][:5])            # any order, any steps
    network = lambda t: m._predict_prepared(m._encode(None, t))  # noqa: E731
    np.testing.assert_allclose(f, y[-1] + 0.5 * t[-1] + network(ahead) - network(t[-1:]))
    with pytest.raises(ValueError, match="refit_head"):
        m.refit_head(t, y)
    gap = np.delete(np.arange(700), 300)              # a missing hour
    g = Twist(hidden=(4,), n_restarts=1, n_steps=20, level="diff").fit(t[gap], y[gap], time=0)
    assert len(g._prep_train["y"]) == 697
    assert np.isnan(g.predict(t)).tolist() == [True] + [False] * 699


@pytest.mark.parametrize("unit_penalty", [0.0, 1.0])
def test_differences_are_fitted_by_the_changes_of_the_network(unit_penalty):
    """A feature that acts on the level of y, next to a random walk, with the rows shuffled."""
    t, y = walk()
    x = np.random.default_rng(1).uniform(-1, 1, 700)
    y, X = y + 2 * x ** 2, np.column_stack([x, t])
    mix = np.random.default_rng(2).permutation(600)
    m = Twist(hidden=(6,), n_restarts=2, n_steps=400, optimizer="rprop", level="diff",
              unit_penalty=unit_penalty).fit(X[mix], y[mix], time=1)
    f = m.predict(X)
    assert np.sqrt(np.mean((f[1:] - y[1:]) ** 2)) < 0.45          # noise of the changes: 0.35
    ahead = f[600:624] - 2 * x[600:624] ** 2 - np.sin(2 * np.pi * t[600:624] / 24)
    assert ahead.std() < 0.25                                     # the shape of x^2 and the cycle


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


def test_longest_cycle():
    from twist.level import longest_cycle
    rng = np.random.default_rng(0)
    t = np.arange(2000.0)
    y = np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168) + 0.3 * rng.normal(size=2000)
    assert longest_cycle(t, y) == pytest.approx(168, rel=0.03)
    assert longest_cycle(t / 24, y) == pytest.approx(7, rel=0.03)
    noise = [longest_cycle(t, np.random.default_rng(s).normal(size=2000)) is None for s in range(40)]
    assert np.mean(noise) > 0.8


def test_level_arguments():
    for cls in (Twist, SeasonalTwist):
        with pytest.raises(ValueError, match="level"):
            cls(level="spline")
        with pytest.raises(ValueError, match="span"):
            cls(level="lowess", span=0)
    assert SeasonalTwist().level == "lowess" and Twist().level is None
    with pytest.raises(ValueError, match="time index"):
        Twist(level="diff").fit(np.arange(10.0), np.arange(10.0))


def test_longest_cycle_ignores_alternating_observations():
    from twist.level import longest_cycle
    t = np.arange(300.0)
    y = np.random.default_rng(0).normal(size=300)
    assert longest_cycle(t, 3 * (-1) ** t + y) is None
    assert longest_cycle(t, 3 * np.sin(np.pi * t / 2 + 1) + y) == pytest.approx(4, rel=0.01)     # quarters


def test_stl_window_is_that_of_r():
    from twist.level import stl_window
    # R: stl(x, "periodic")$win["t"] for these frequencies, n = 1000
    assert [stl_window(p, 1000) for p in (4, 7, 12, 14, 24, 168)] == [7, 11, 19, 23, 37, 253]


@pytest.mark.parametrize("pairs", [None, (torch.arange(1, 500), torch.arange(499))])
def test_duplicate_units_are_dropped(pairs):
    t = torch.arange(500, dtype=torch.float64)
    g = torch.stack([t / 4, t / 4 + 1, t / 4 + 2, t / 11, t / 2], 1)     # three times the same cycle
    y = torch.sin(g[:, 0]) + 0.5 * torch.cos(g[:, 3])
    y = y + 0.02 * torch.tensor(np.random.default_rng(0).normal(size=500))
    if pairs is not None:
        y = y[pairs[0]] - y[pairs[1]]
    m = Twist(hidden=(5,), optimizer="rprop", unit_penalty=1.0)
    on = m._drop_units(g, y, torch.ones(5, dtype=torch.bool), pairs)
    assert on[:3].sum() == 1 and on[3:].tolist() == [True, False]
    one = torch.tensor([False, False, False, False, True])               # never the last one
    assert m._drop_units(g, y, one, pairs).tolist() == one.tolist()


# ------------------------------------------------------------ harmonics="auto"
def daily_weekly(n=840, seed=0):
    t = np.arange(float(n))
    day, week = 2 * np.pi * ((t % 24) / 24) ** 1.5, 2 * np.pi * t / 168
    y = np.sin(day) + 0.6 * np.cos(2 * day) + 0.5 * np.sin(week) + 0.5 * np.sin(day + week)
    return t, y + 0.2 * np.random.default_rng(seed).normal(size=n)


def test_auto_finds_the_harmonics_and_a_cross_term():
    t, y = daily_weekly()
    m = SeasonalTwist(periods=[24, 168], harmonics="auto").fit(t, y)
    for term in ({0: 1}, {1: 1}, {0: 2}, {0: 1, 1: 1}):
        assert term in m.term_labels
    assert len(m.term_labels) <= 7
    assert abs(m.report()["exponents"][0] - 1.5) < 0.15
    assert set(m.diagnostics_["search"]["mse"]) == {"warped", "plain"}
    ahead = np.arange(840.0, 900.0)
    again = SeasonalTwist().set_params(m.get_params())
    np.testing.assert_allclose(again.predict(ahead), m.predict(ahead), rtol=1e-8)
    order = np.random.default_rng(1).permutation(840)            # the order of the rows does not matter
    other = SeasonalTwist(periods=[24, 168], harmonics="auto").fit(t[order], y[order])
    assert other.term_labels == m.term_labels
    np.testing.assert_allclose(other.predict(ahead), m.predict(ahead), atol=1e-3)
    terms = m.multipliers                                        # a second fit searches again
    assert m.fit(t, y).multipliers == terms


@pytest.mark.parametrize("level", [None, "diff"])
@pytest.mark.parametrize("warp", ["power", "tan"])
def test_the_search_computes_the_same_head_and_fit_as_the_model(warp, level):
    """Also after averaging the observations at the same position in the cycles."""
    from twist.search import Path
    t, y = daily_weekly(500)
    m = SeasonalTwist(periods=[24, 168], harmonics="auto", warp=warp, level=level)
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
        SeasonalTwist(harmonics="all")
    t, y = daily_weekly(400)                                     # under three weeks
    with pytest.warns(UserWarning, match="three of the longest"):
        m = SeasonalTwist(periods=[24, 168]).fit(t, y)           # auto is the default
    assert m.term_labels == [{0: 1}, {1: 1}] and m.diagnostics_["search"]["mse"] is None
    given = SeasonalTwist(periods=[24], harmonics="auto", cross_terms=[], fix_exponents=True).fit(t, y)
    np.testing.assert_array_equal(given.report()["exponents"], [1.0])


def test_auto_with_differences():
    """The search finds the terms in the changes of a random walk with cycles; their number is
    chosen less reliably, since every forecast starts from one noisy observation."""
    from twist.search import Path
    t, y = daily_weekly()
    y = y + np.cumsum(0.1 * np.random.default_rng(3).normal(size=840))
    m = SeasonalTwist(periods=[24, 168], level="diff").fit(t, y)
    assert np.isfinite(m.predict(np.arange(840.0, 1000.0))).all()
    p = Path(t, y, m, None, True)
    for _ in range(3):
        p.grow()
    assert [2, 0] in p.terms and [1, 1] in p.terms
