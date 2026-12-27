# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The smooth seasonal warp w(u) = 1/2 + atan(k tan(pi (u - 1/2))) / pi (warp="tan"):
its value and slope at both ends of the cycle, periodicity, continuity and smoothness at
cycle boundaries, the (k, t0) ~ (1/k, t0 + m/2) swap, and finite gradients at u = 0."""
import math

import numpy as np
import pytest
import torch
from torch.func import functional_call

from helpers import random_seasonal_params
from twist import TwistGlobal, TwistTS
from twist.ts import SeasonalNet, _warp_tan

TOL = 1e-10
torch.set_num_threads(1)
KS = [0.3, 1.0, 2.5]


def _tan_params(rng, periods, N, k):
    params = random_seasonal_params(rng, periods, N)
    params["warp"] = "tan"
    params["k"] = np.full(len(periods), k, dtype=float)
    del params["d"]
    return params


def _model(params, **kw):
    return TwistTS(periods=list(params["m"]), harmonics=[[]] * len(params["m"]),
                         warp="tan", **kw).set_params(params)


def _rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


@pytest.mark.parametrize("k", KS)
def test_value_and_slope_at_both_ends(k):
    kk = torch.tensor(k, dtype=torch.float64)
    u = torch.tensor([0.0, 1 - 1e-9, 0.5], dtype=torch.float64, requires_grad=True)
    w = _warp_tan(u, kk)
    assert w[0].item() == 0.0                                   # exactly 0 at u = 0
    assert abs(w[1].item() - 1.0) < 1e-8                        # tends to 1 at the end
    assert abs(w[2].item() - 0.5) < 1e-15
    slope = torch.autograd.grad(w.sum(), u)[0]
    assert abs(slope[0].item() - 1 / k) < 1e-12                 # slope 1/k at the start ...
    assert abs(slope[1].item() - 1 / k) < 1e-6                  # ... and at the end
    assert abs(slope[2].item() - k) < 1e-12                     # k in the middle


@pytest.mark.parametrize("k", KS)
def test_matches_the_tan_formula_and_identity_at_k1(k):
    u = np.linspace(0.001, 0.999, 999)
    w = _warp_tan(torch.tensor(u), torch.tensor(k, dtype=torch.float64)).numpy()
    assert np.max(np.abs(w - (0.5 + np.arctan(k * np.tan(np.pi * (u - 0.5))) / np.pi))) < 1e-13
    assert np.all(np.diff(w) > 0) and np.all((w >= 0) & (w < 1))
    if k == 1.0:
        assert np.max(np.abs(w - u)) < 1e-15


@pytest.mark.parametrize("k", KS)
@pytest.mark.parametrize("m", [24.0, 52.18])
def test_periodicity(k, m):
    rng = np.random.default_rng(int(k * 10))
    model = _model(_tan_params(rng, [m], [[1], [2], [5]], k))
    t = rng.uniform(-3 * m, 10 * m, 300)
    assert _rel(model.predict(t + m), model.predict(t)) < TOL
    assert _rel(model.predict(t + 7 * m), model.predict(t)) < TOL


@pytest.mark.parametrize("k", KS)
def test_continuous_and_smooth_at_boundary(k):
    """At a cycle boundary B the fitted curve is continuous and its left and right slopes
    agree (for warp="power" with d != 1 they differ: the kink)."""
    rng = np.random.default_rng(0)
    m = 24.0
    params = _tan_params(rng, [m], [[1], [2], [3]], k)
    params["t0"] = np.array([5.0])
    model = _model(params)
    for B in (19.0, 43.0, 19.0 + 24 * 40):                     # (B + t0) mod m = 0
        y0 = model.predict([B])[0]
        for h in (1e-3, 1e-5):
            right = (model.predict([B + h])[0] - y0) / h
            left = (y0 - model.predict([B - h])[0]) / h
            scale = max(1.0, abs(right))
            assert abs(right - left) <= 50 * h * scale, (B, h, left, right)
        assert abs(model.predict([B + 1e-9])[0] - model.predict([B - 1e-9])[0]) < 1e-7


@pytest.mark.parametrize("k", [0.3, 2.5])
def test_k_and_inverse_k_with_half_period_shift_fit_the_same(k):
    """w_k(u + 1/2) = w_{1/k}(u) + 1/2 (mod 1), and a constant added to a clock is absorbed by
    the head's sine-cosine pairs, so (k, t0) and (1/k, t0 + m/2) give the same fit."""
    rng = np.random.default_rng(3)
    m = 24.0
    params = _tan_params(rng, [m], [[1], [2], [3]], k)
    t = np.arange(0.0, 24 * 10)
    y = _model(params).predict(t) + 0.1 * rng.normal(size=t.size)
    a = _model(params).refit_head(t, y)
    swapped = dict(params, k=1 / params["k"], t0=params["t0"] + m / 2)
    b = _model(swapped).refit_head(t, y)
    assert _rel(a.predict(t), b.predict(t)) < 1e-9


@pytest.mark.parametrize("k", [0.2, 1.0, 4.0])
def test_gradient_finite_at_zero_position(k):
    rng = np.random.default_rng(0)
    params = _tan_params(rng, [24.0], [[1], [2]], k)
    params["t0"] = np.array([0.0])
    m = _model(params, alias_penalty=1.0)
    t = np.arange(0.0, 24 * 5)                                  # u = 0 at t = 0, 24, 48, ...
    prep = m._prep(t)
    prep["y"] = torch.tensor(rng.normal(size=t.size), dtype=torch.float64)
    obj, _, _ = m._objective(m.net_, prep)
    obj.backward()
    for p in m.net_.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("draw", range(3))
def test_gradcheck_tan_including_boundary_points(draw):
    """The objective is smooth in t0 and k even with samples exactly on cycle boundaries."""
    rng = np.random.default_rng(20 + draw)
    params = _tan_params(rng, [24.0, 168.0], [[1, 0], [2, 0], [0, 1], [1, 1]], 1.0)
    params["k"] = np.exp(rng.uniform(-1, 1, 2))
    params["t0"] = np.array([0.0, 0.0])                          # samples at u = 0
    m = _model(params, lambda_exponent=1e-2, alias_penalty=1.0, ridge=1e-4)
    t = np.arange(0.0, 400.0, 4.0)
    prep = m._prep(t)
    prep["y"] = torch.tensor(rng.normal(size=t.size), dtype=torch.float64)

    net = m.net_
    names = [n for n, _ in net.named_parameters()]
    values = [p.detach().clone().requires_grad_(True) for p in net.parameters()]

    def f(*vals):
        class _Obj(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self):
                return m._objective(self.net, prep)[0]
        return functional_call(_Obj(), {"net." + n: v for n, v in zip(names, vals)}, ())
    assert torch.autograd.gradcheck(f, tuple(values))


def test_tan_is_the_default_and_params_round_trip():
    assert TwistTS().warp == TwistGlobal().warp == "tan"
    rng = np.random.default_rng(1)
    params = _tan_params(rng, [24.0, 168.0], [[1, 0], [0, 1]], 0.5)
    p = _model(params).get_params()
    assert p["warp"] == "tan" and "k" in p and "d" not in p
    np.testing.assert_allclose(p["k"], params["k"])
    np.testing.assert_allclose(p["t0"], params["t0"])
    with pytest.raises(ValueError):
        TwistTS(warp="cubic")
    with pytest.raises(ValueError):
        TwistTS(periods=[24.0, 168.0], harmonics=[[]] * 2, warp="power")._net_from_params(params)


@pytest.mark.parametrize("model", [TwistTS, TwistGlobal])
def test_fixed_exponents_hold_the_identity(model):
    """fix_exponents=True holds k at 1 (not at the starting value 1/2 of the restarts)."""
    t = np.arange(0.0, 24 * 7)
    y = np.sin(2 * np.pi * t / 24) + 0.1 * np.random.default_rng(0).normal(size=len(t))
    m = model(periods=[24], harmonics=2, smoother=None, fix_exponents=True)
    m = m.fit(t, y) if model is TwistTS else m.fit(t, y, np.zeros(len(t)))
    np.testing.assert_array_equal(m.get_params()["k"], [1.0])


def test_tan_restarts_start_away_from_the_identity():
    """At k = 1 every restart would start at the same function; they start at k = 1/2."""
    t = np.arange(0.0, 24 * 7)
    y = np.sin(2 * np.pi * t / 24)
    m = TwistTS(smoother=None, periods=[24.0], harmonics=2, warp="tan", n_restarts=2, n_steps=0,
                      lbfgs=False).fit(t, y)
    for r in m.diagnostics_["restarts"]:
        assert abs(r["exponents"][0] - 0.5) < 1e-12


# ------------------------------------------------------------ centred waves (0.37.0)
FINE = 4096                                   # points of the quadrature over a cycle


@pytest.mark.parametrize("k", [0.2, 0.5, 1.0, 1.9, 5.0])
@pytest.mark.parametrize("shift", [0.0, 3.7])
def test_mean_of_the_waves_in_closed_form(k, shift):
    """The mean over a cycle is rho^n for the cosine, rho = (k - 1) / (k + 1), and 0 for the sine,
    whatever the shift; that of a cross term, over independent phases, is the product."""
    N = [[1, 0], [2, 0], [5, 0], [0, 3], [1, 2], [2, -1]]
    net = SeasonalNet([24.0, 10.0], N, warp="tan")
    net.set_t0([shift, 2 * shift])
    ks = np.array([k, 0.7])
    with torch.no_grad():
        net.delta.copy_(torch.log(torch.tensor(ks)))
    at = np.arange(FINE) / FINE
    one = []                                  # exp(2 pi i w) of each clock at its own fine grid
    for c, m in enumerate((24.0, 10.0)):
        one.append(np.exp(2j * np.pi * net.clocks(torch.tensor(at * m)).detach().numpy()[:, c]))
    # exp(-2 pi i n w) has the conjugate mean
    mean = [np.mean(one[0] ** a) * np.mean(one[1] ** b) for a, b in N]
    rho = (ks - 1) / (ks + 1)
    np.testing.assert_allclose(net.cos_means().detach().numpy(), np.real(mean), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.imag(mean), 0.0, atol=1e-12)
    np.testing.assert_allclose(net.cos_means().detach().numpy(), [rho[0] ** abs(a) * rho[1] ** abs(b) for a, b in N],
                               rtol=0, atol=1e-14)
    # differentiable in k, also at k = 1 (rho = 0)
    slope = torch.autograd.grad(net.cos_means()[0], net.delta)[0].numpy()
    np.testing.assert_allclose(slope, [2 * k / (k + 1) ** 2, 0.0], rtol=0, atol=1e-14)


def _columns(model, t, linear=None):
    """The head's columns without the ones (and the time of smoother="twist")."""
    if isinstance(model, TwistTS):
        return model._waves(t)
    prep = {"t": torch.tensor(t), "series": torch.zeros(len(t), dtype=torch.long)}
    if linear is not None:
        prep["linear"] = torch.zeros(len(t), dtype=torch.float64)
    return model._waves(prep).numpy()[:, 0 if linear is None else 1:]


@pytest.mark.parametrize("smoother", [None, "twist"])
@pytest.mark.parametrize("warp", ["tan", "power"])
@pytest.mark.parametrize("cls", [TwistTS, TwistGlobal])
def test_columns_of_the_cycles_average_to_zero_under_tan_only(cls, warp, smoother):
    """With tan the cycle columns are the waves less their mean and average to zero over a cycle;
    those of the trend clock, and all with power, are the plain sines and cosines."""
    rng = np.random.default_rng(3)
    t = np.arange(240.0)
    y = 7 + np.sin(2 * np.pi * ((t % 24) / 24) ** 1.6) + 0.1 * rng.standard_normal(len(t))
    harmonics = [2] if smoother is None else [2, 1]
    kw = dict(periods=(24,), harmonics=harmonics, warp=warp, smoother=smoother)
    model = (TwistTS(n_restarts=2, n_steps=50, **kw).fit(t, y) if cls is TwistTS
             else TwistGlobal(**kw).fit(t, y, np.zeros(len(t), dtype=int)))
    fine = np.arange(FINE) / FINE * 24.0
    W = _columns(model, fine, None if smoother is None else True)
    with torch.no_grad():
        g = model.net_({"t": torch.tensor(fine), "series": torch.zeros(FINE, dtype=torch.long)})
    trend = model.net_.N.numpy()[:, 1:].any(axis=1)
    order = [~trend] if cls is TwistTS and smoother is None else [trend, ~trend] if cls is TwistGlobal else [trend | True]
    plain = np.hstack([f(g[:, torch.as_tensor(on)]).numpy() for on in order for f in (torch.sin, torch.cos)])
    cycle = np.hstack([np.tile(~trend[on], 2) for on in order])
    np.testing.assert_array_equal(W[:, ~cycle], plain[:, ~cycle])
    if warp == "power":
        np.testing.assert_array_equal(W, plain)
        assert np.abs(W[:, cycle].mean(0)).max() > 0.01
    else:
        assert np.abs(W[:, cycle].mean(0)).max() < 1e-12
        assert np.abs(plain[:, cycle].mean(0)).max() > 0.01
