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
                     random_seasonal_params, seasonal_model, stack)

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


@pytest.mark.parametrize("config", [(0, True, (3,)), (1, True, (4, 2)), (2, False, (3, 2, 2))], ids=str)
@pytest.mark.parametrize("draw", range(3))
def test_gradcheck_general(config, draw):
    rng = np.random.default_rng(10 + draw)
    params = random_general_params(rng, *config)
    params["layers"][0]["A"] = np.exp(rng.uniform(0, 2, len(params["layers"][0]["A"])))
    Xf, t = random_general_inputs(rng, params, n=30, beyond=False)
    m = general_model(params, lambda_exponent=1e-2, alias_penalty=1.0, lambda_mu=1e-2,
                      lambda_dev=1e-2, ridge=1e-4)
    prep = m._encode(Xf, t)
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
