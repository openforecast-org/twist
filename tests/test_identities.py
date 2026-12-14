# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Check C: identities that must hold to about 1e-10."""
import copy
import math

import numpy as np
import pytest
import torch

from helpers import (general_model, random_general_inputs, random_general_params,
                     random_seasonal_params, seasonal_model, stack)

TOL = 1e-10
torch.set_num_threads(1)


def _rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


# ---------------------------------------------------------------- layer collapse
@pytest.mark.parametrize("draw", range(5))
def test_layer_collapse(draw):
    rng = np.random.default_rng(draw)
    params = random_general_params(rng, 1, True, (5, 4, 3))
    params["layers"][1]["d"] = np.ones(4)
    params["layers"][1]["b"] = np.zeros(4)
    collapsed = copy.deepcopy(params)
    W2, W3 = params["layers"][1]["w"], params["layers"][2]["w"]
    collapsed["layers"] = [params["layers"][0], dict(params["layers"][2], w=W3 @ W2)]
    Xf, t = random_general_inputs(rng, params)
    X = stack(Xf, t)
    assert _rel(general_model(params).predict(X), general_model(collapsed).predict(X)) < TOL


# ---------------------------------------------------------------- reparameterisation
@pytest.mark.parametrize("draw", range(5))
def test_first_layer_matches_old_form(draw):
    """A (sum p x_new)^d + b  ==  (sum w x_old)^d + b, with x_old = theta, pi - theta, tau + s
    and w = A^(1/d) p / pi for angles, A^(1/d) p / (1 + s) for time."""
    rng = np.random.default_rng(draw)
    params = random_general_params(rng, 2, True, (4, 2))
    Xf, t = random_general_inputs(rng, params)
    m = general_model(params)
    h_new = m.hidden_values(stack(Xf, t))[0]
    L0 = params["layers"][0]
    lo, hi = params["feat_lo"], params["feat_hi"]
    xs = np.clip(0.99 * (2 * (Xf - lo) / (hi - lo) - 1), -0.99, 0.99)
    th = np.arccos(xs)
    tau = (t - params["t_lo"]) / (params["t_hi"] - params["t_lo"])
    scale = L0["A"] ** (1 / L0["d"])
    w_ang = scale[:, None] * L0["p"][:, :-1] / math.pi
    w_t = scale * L0["p"][:, -1] / (1 + L0["s"])
    old_inputs = np.empty((len(t), 4))
    old_inputs[:, 0::2], old_inputs[:, 1::2] = th, math.pi - th
    z_old = old_inputs @ w_ang.T + w_t * (tau[:, None] + L0["s"])
    h_old = z_old ** L0["d"] + L0["b"]
    assert _rel(h_new, h_old) < TOL


# ---------------------------------------------------------------- pairs
@pytest.mark.parametrize("draw", range(5))
def test_pair_equals_shifted_sine(draw):
    rng = np.random.default_rng(draw)
    params = random_general_params(rng, 0, True, (5, 3))
    t = np.linspace(10, 160, 80)
    m = general_model(params)
    g = m.phases(t[:, None])
    R, phi = np.hypot(params["a"], params["e"]), np.arctan2(params["e"], params["a"])
    y_single = params["c0"] + (R * np.sin(g + phi)).sum(1)
    assert _rel(m.predict(t[:, None]), y_single) < TOL


# ---------------------------------------------------------------- permutation
@pytest.mark.parametrize("layer", [0, 1, 2])
def test_permutation_of_units(layer):
    rng = np.random.default_rng(layer)
    params = random_general_params(rng, 1, True, (5, 4, 3))
    perm = rng.permutation(len(params["layers"][layer]["d"]))
    q = copy.deepcopy(params)
    for key, v in q["layers"][layer].items():
        if v is not None:
            q["layers"][layer][key] = v[perm]
    if layer + 1 < len(q["layers"]):
        q["layers"][layer + 1]["w"] = q["layers"][layer + 1]["w"][:, perm]
    else:
        q["a"], q["e"] = q["a"][perm], q["e"][perm]
    X = stack(*random_general_inputs(rng, params))
    assert _rel(general_model(params).predict(X), general_model(q).predict(X)) < TOL


# ---------------------------------------------------------------- seasonal periodicity
@pytest.mark.parametrize("d", [0.6, 1.0, 1.7])
@pytest.mark.parametrize("m", [24.0, 52.18])
def test_seasonal_periodicity(d, m):
    rng = np.random.default_rng(int(d * 10))
    params = random_seasonal_params(rng, [m], [[1], [2], [5]])
    params["d"] = np.array([d])
    model = seasonal_model(params)
    t = rng.uniform(-3 * m, 10 * m, 300)
    assert _rel(model.predict(t + m), model.predict(t)) < TOL
    assert _rel(model.predict(t + 7 * m), model.predict(t)) < TOL


# ---------------------------------------------------------------- seasonal continuity
@pytest.mark.parametrize("d", [0.4, 0.8, 1.0, 1.9])
@pytest.mark.parametrize("delta", [1e-4, 1e-7])
def test_seasonal_continuity_at_boundary(d, delta):
    """|y(B + delta) - y(B - delta)| at a cycle boundary B is no larger than the clock's own
    movement over those two half-steps allows: no extra jump at the boundary."""
    rng = np.random.default_rng(0)
    m = 24.0
    N = np.array([[1], [2], [3]])
    params = random_seasonal_params(rng, [m], N.tolist())
    params["d"], params["t0"] = np.array([d]), np.array([5.0])
    model = seasonal_model(params)
    for B in (19.0, 43.0, 19.0 + 24 * 40):          # (B + t0) mod m = 0
        jump = abs(model.predict([B + delta])[0] - model.predict([B - delta])[0])
        u = delta / m
        clock_move = u ** d + (1 - (1 - u) ** d)  # after the boundary + before it
        bound = np.sum((np.abs(params["a"]) + np.abs(params["e"])) * 2 * np.pi * np.abs(N[:, 0])) * clock_move
        assert jump <= bound * (1 + 1e-8) + 1e-12, (jump, bound)


# ---------------------------------------------------------------- mirror and clipping
def test_mirror_and_clipping():
    rng = np.random.default_rng(5)
    params = random_general_params(rng, 3, True, (4, 2))
    m = general_model(params)
    Xf, t = random_general_inputs(rng, params)
    prep = m._encode(Xf, t)
    x = prep["x"].numpy()
    # inputs are theta/pi and (pi - theta)/pi: the angles sum to pi
    assert np.max(np.abs(math.pi * (x[:, 0::2] + x[:, 1::2]) - math.pi)) < 1e-14
    assert np.all(x > 0) and np.all(x < 1)
    lo, hi = params["feat_lo"], params["feat_hi"]
    X_out = stack(np.vstack([lo - 5 * (hi - lo), hi + 7 * (hi - lo)]), t[:2])
    X_edge = stack(np.vstack([lo, hi]), t[:2])
    np.testing.assert_array_equal(m.predict(X_out), m.predict(X_edge))


# ---------------------------------------------------------------- positivity
@pytest.mark.parametrize("draw", range(10))
def test_positivity_random_parameters(draw):
    rng = np.random.default_rng(100 + draw)
    params = random_general_params(rng, int(rng.integers(0, 3)), True, (6, 4, 3))
    Xf, t = random_general_inputs(rng, params)
    m = general_model(params)
    for h in m.hidden_values(stack(Xf, t)):
        assert np.all(h > 0)
    prep = m._encode(Xf, t)
    prep["y"] = torch.tensor(rng.normal(size=len(t)), dtype=torch.float64)
    m.alias_penalty = 1.0
    obj, _, _ = m._objective(m.net_, prep)
    obj.backward()
    for p in m.net_.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert m.counter.hits == 0


@pytest.mark.parametrize("d", [0.3, 0.7])
def test_seasonal_gradient_finite_at_zero_position(d):
    """A clock position exactly 0 with d < 1 (the derivative of u^d is infinite there)."""
    rng = np.random.default_rng(0)
    params = random_seasonal_params(rng, [24.0], [[1], [2]])
    params["d"], params["t0"] = np.array([d]), np.array([0.0])
    m = seasonal_model(params)
    t = np.arange(0.0, 24 * 5)                       # u = 0 at t = 0, 24, 48, ...
    prep = m._prep(t)
    prep["y"] = torch.tensor(rng.normal(size=t.size), dtype=torch.float64)
    m.alias_penalty = 1.0
    obj, _, _ = m._objective(m.net_, prep)
    obj.backward()
    for p in m.net_.parameters():
        assert torch.isfinite(p.grad).all()
