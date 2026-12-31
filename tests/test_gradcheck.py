# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Check B: torch.autograd.gradcheck on the full training objective (with the
differentiated least-squares solve, the exponent ridge and the alias penalty)."""
import numpy as np
import pytest
import torch
from torch import nn
from torch.func import functional_call

from helpers import (general_model, random_general_inputs, random_general_params,
                     random_seasonal_params, seasonal_model)
from twist.hidden import NodeTraining

torch.set_num_threads(1)


class _Objective(nn.Module):
    def __init__(self, model, prep):
        super().__init__()
        self.net = model.net_
        self.model, self.prep = model, prep

    def forward(self):
        return self.model._objective(self.net, self.prep)[0]


def _gradcheck(model, prep):
    wrapper = _Objective(model, prep)
    names = [n for n, p in wrapper.named_parameters()]
    values = [p.detach().clone().requires_grad_(True) for p in wrapper.parameters()]

    def f(*vals):
        return functional_call(wrapper, dict(zip(names, vals)), ())
    assert torch.autograd.gradcheck(f, tuple(values))


@pytest.mark.parametrize("config", [(1, (3,)), (2, (4, 2)), (2, (3, 2, 2))], ids=str)
@pytest.mark.parametrize("draw", range(3))
def test_gradcheck_general(config, draw):
    rng = np.random.default_rng(10 + draw)
    params = random_general_params(rng, *config)
    params["layers"][0]["A"] = np.exp(rng.uniform(0, 2, len(params["layers"][0]["A"])))
    X = random_general_inputs(rng, params, n=30, beyond=False)
    m = general_model(params, lambda_exponent=1e-2, lambda_mu=1e-2,
                      lambda_dev=1e-2, ridge=1e-4)
    prep = m._encode(X)
    prep["y"] = torch.tensor(rng.normal(size=30), dtype=torch.float64)
    _gradcheck(m, prep)


@pytest.mark.parametrize("draw", range(3))
def test_gradcheck_seasonal(draw):
    rng = np.random.default_rng(20 + draw)
    params = random_seasonal_params(rng, [24.0, 168.0], [[1, 0], [2, 0], [0, 1], [1, 1]])
    m = seasonal_model(params, lambda_exponent=1e-2, alias_penalty=1.0, ridge=1e-4)
    t = np.arange(0.0, 400.0, 7.0) + 0.5        # no point exactly at a cycle boundary
    prep = m._prep(t)
    prep["y"] = torch.tensor(rng.normal(size=t.size), dtype=torch.float64)
    _gradcheck(m, prep)


class _NodeObjective(torch.autograd.Function):
    """The objective of one start of the hidden layer of TwistTS, with the slopes of twist/hidden.py."""

    @staticmethod
    def forward(ctx, V, problem):
        ctx.V, ctx.problem = V.detach().numpy(), problem
        return torch.tensor(problem.state(ctx.V)["f"])

    @staticmethod
    def backward(ctx, out):
        return out[:, None, None] * torch.tensor(ctx.problem.gradient(ctx.V)), None


@pytest.mark.parametrize("alpha", [0.3, None])
@pytest.mark.parametrize("activation", ["square", "power", "tan"])
def test_gradcheck_hidden(activation, alpha):
    """All weights and shapes of two starts with two nodes; the ridge is large enough to matter."""
    rng = np.random.default_rng(30)
    t = np.arange(120.0)
    g = 2 * np.pi * np.outer(t, [1 / 12, 2 / 12, 1 / 50]) + rng.uniform(0, 6, 3)
    waves = np.vstack([np.sin(g).T, np.cos(g).T])
    p = NodeTraining(t, rng.normal(size=120), waves, waves, activation, 1e-2, alpha, "theta" if alpha else None)
    V = p.act.start(rng.standard_normal((2, 2, 6)), 0)
    V = p.act.limited(V + 0.1 * rng.standard_normal(V.shape))
    assert torch.autograd.gradcheck(lambda v: _NodeObjective.apply(v, p), torch.tensor(V, requires_grad=True))
