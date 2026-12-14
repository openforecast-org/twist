# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import math

import numpy as np
import pytest
import torch

from twist import SeasonalTwist, Twist

torch.set_num_threads(1)


def _mixed_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float) + 100.0
    x1 = rng.normal(size=n)
    x2 = rng.uniform(-5, 5, size=n)
    y = np.sin(t / 7) + 0.5 * x1 + np.cos(x2) + 0.1 * rng.normal(size=n)
    return np.column_stack([x1, t, x2]), y


# ---------------------------------------------------------------- 1. initialisation
@pytest.mark.parametrize("hidden,positivity,sharing", [
    ((8,), "exp", None),
    ((12, 6), "exp", None),
    ((10, 6, 4), "softplus", ["individual", "individual", "shared"]),
])
@pytest.mark.parametrize("use_time,use_features", [(True, True), (True, False), (False, True)])
def test_init_positive_and_finite_gradients(hidden, positivity, sharing, use_time, use_features):
    X, y = _mixed_data()
    m = Twist(hidden=hidden, positivity=positivity, sharing=sharing, n_restarts=1, n_steps=0,
              max_cycles=20)
    m.fit(X, y, features=[0, 2] if use_features else None, time=1 if use_time else None)
    for h in m.hidden_values():
        assert np.all(h > 0), "hidden values must be positive at initialisation"
    for layer in m.net_.layers:
        assert torch.allclose(layer.exponents(), torch.ones_like(layer.exponents()))
        assert torch.all(layer.b[: layer.n_out] >= 0)
    obj, _, _ = m._objective(m.net_, m._prep_train)
    obj.backward()
    for p in m.net_.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
    assert m.diagnostics_["floor_hits_final"] == 0
    # initial phase spread: first-layer units span between ~0.5 and max_cycles cycles
    z = m.net_.layers[0].linear(m._prep_train["x"], m._prep_train.get("t")).detach().numpy()
    cycles = (z.max(0) - z.min(0)) / (2 * math.pi)
    assert cycles.min() >= 0.5 - 1e-9 and cycles.max() <= 20 + 1e-9


# ---------------------------------------------------------------- 2. d = 1 -> Fourier
@pytest.mark.parametrize("hidden", [(5,), (6, 4)])
def test_general_fixed_exponents_matches_sinusoid_least_squares(hidden):
    rng = np.random.default_rng(3)
    t = np.arange(10.0, 210.0)
    y = np.sin(2 * np.pi * t / 23) + 0.7 * np.cos(2 * np.pi * t / 61) + 0.2 * rng.normal(size=t.size)
    m = Twist(hidden=hidden, fix_exponents=True, ridge=0.0, n_restarts=2, n_steps=300,
              max_cycles=12).fit(t[:, None], y, time=0)
    net = m.net_
    for layer in net.layers:
        assert torch.all(layer.exponents() == 1.0)
    # with d = 1 every phase is linear in t: rebuild it by hand in numpy
    L1 = net.layers[0]
    w1 = L1.weights().detach().numpy()[:, -1]
    s1 = L1.shifts().detach().numpy()
    b1 = L1.b.detach().numpy()
    slope, icept = w1 / m.t_range_, w1 * (s1 - m.t_min_ / m.t_range_) + b1
    for layer in net.layers[1:]:
        W = layer.weights().detach().numpy()
        slope, icept = W @ slope, W @ icept + layer.b.detach().numpy()

    def design(tt):
        return np.column_stack([np.ones_like(tt), np.sin(np.outer(tt, slope) + icept)])

    coef, *_ = np.linalg.lstsq(design(t), y, rcond=None)
    np.testing.assert_allclose(m.coef_.numpy(), coef, rtol=1e-6, atol=1e-8)
    t_new = np.arange(10.0, 300.0)            # runs past the end of the training sample
    np.testing.assert_allclose(m.predict(t_new[:, None]), design(t_new) @ coef, atol=1e-8)


# ---------------------------------------------------------------- 3. seasonal, d = 1 -> HR
def test_seasonal_fixed_exponents_matches_harmonic_regression():
    rng = np.random.default_rng(4)
    t = np.arange(24 * 7 * 6, dtype=float)
    y = (np.sin(2 * np.pi * t / 24) + 0.4 * np.cos(4 * np.pi * t / 24)
         + 0.6 * np.sin(2 * np.pi * t / 168 + 1) + 0.2 * rng.normal(size=t.size))
    terms = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (1, 1)]      # (n_daily, n_weekly)
    m = SeasonalTwist(periods=[24, 168], harmonics=[3, 2], cross_terms=[{0: 1, 1: 1}],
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


# ---------------------------------------------------------------- 4. recover d, general
@pytest.mark.parametrize("d_true", [1.5, 0.7])
def test_general_recovers_exponent(d_true):
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 200)
    y = np.sin(2 * np.pi * 3 * t ** d_true) + 0.1 * rng.normal(size=t.size)
    m = Twist(hidden=(1,), n_restarts=8, n_steps=6000, lr=0.005, max_cycles=6).fit(t[:, None], y, time=0)
    d_best = float(m.report()["exponents"][0][0])
    d_all = np.array([r["exponents"][0][0] for r in m.diagnostics_["restarts"]])
    good = np.abs(d_all - d_true) < 0.1
    print(f"\nd_true={d_true}: best d={d_best:.3f}; restarts={np.round(d_all, 2)}")
    assert abs(d_best - d_true) < 0.1
    assert good.sum() >= 2, "at least two restarts should agree on the exponent"
    assert m.diagnostics_["mse"] < 0.015                          # noise variance is 0.01
    assert m.diagnostics_["floor_hits_training"] == 0


# ---------------------------------------------------------------- 5. recover warp, seasonal
def test_seasonal_recovers_warp():
    rng = np.random.default_rng(2)
    t = np.arange(24 * 60, dtype=float)
    u = (t % 24) / 24
    d_true = 1.8
    y = np.sin(2 * np.pi * u ** d_true) + 0.5 * np.cos(4 * np.pi * u ** d_true) + 0.1 * rng.normal(size=t.size)
    m = SeasonalTwist(periods=[24], harmonics=3, n_restarts=3, n_steps=1500, lr=0.02).fit(t, y)
    rep = m.report()
    print(f"\nseasonal: d={rep['exponents']}, t0={rep['t0']}, restarts="
          f"{[np.round(r['exponents'], 2).tolist() for r in rep['diagnostics']['restarts']]}")
    assert abs(rep["exponents"][0] - d_true) < 0.1
    assert rep["diagnostics"]["mse"] < 0.012
    assert rep["diagnostics"]["max_phase_step"] < math.pi


# ---------------------------------------------------------------- interface smoke tests
def test_mixed_inputs_predict_and_report():
    X, y = _mixed_data()
    m = Twist(hidden=(10, 5), n_restarts=2, n_steps=200, alias_penalty=1.0,
              lambda_mu=1e-3, lambda_dev=1e-3).fit(X, y, features=[0, 2], time=1)
    X_new = X.copy()
    X_new[:, 0] *= 10          # far outside the training range: clipped
    X_new[:, 1] += 150         # time past the end of the sample
    p = m.predict(X_new)
    assert np.all(np.isfinite(p))
    rep = m.report()
    for key in ("exponents", "shifts_scaled", "coefficients", "diagnostics"):
        assert key in rep
    diag = rep["diagnostics"]
    assert diag["phase_range"].shape == (5, 2)
    assert len(diag["restarts"]) == 2 and "max_phase_step_over_pi" in diag
    assert len(rep["exponents"][1]) == 5 and np.ptp(rep["exponents"][1]) == 0   # shared layer


def test_seasonal_rejects_fractional_multipliers():
    with pytest.raises(ValueError):
        SeasonalTwist(periods=[24], harmonics=[[1, 1.5]])
