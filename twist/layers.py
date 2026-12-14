# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Building blocks: positivity maps, the power-law hidden layer, the least-squares head."""

import math

import torch
from torch import nn

DTYPE = torch.float64


# ---------------------------------------------------------------- positivity maps
class Positivity:
    """A map from a free parameter to a positive value, with its inverse (used at init)."""

    def __init__(self, name, forward, inverse):
        self.name = name
        self.forward = forward
        self.inverse = inverse

    def __call__(self, raw):
        return self.forward(raw)


def _softplus_inverse(v):
    v = torch.as_tensor(v, dtype=DTYPE)
    # log(expm1(v)), stable for large v
    return torch.where(v > 20, v, torch.log(torch.expm1(torch.clamp(v, min=1e-300))))


POSITIVITY = {
    "exp": Positivity("exp", torch.exp, lambda v: torch.log(torch.as_tensor(v, dtype=DTYPE))),
    "softplus": Positivity("softplus", nn.functional.softplus, _softplus_inverse),
}


def get_positivity(p):
    """Accept a name ('exp', 'softplus') or a Positivity object."""
    if isinstance(p, Positivity):
        return p
    try:
        return POSITIVITY[p]
    except KeyError:
        raise ValueError(f"unknown positivity map {p!r}; use one of {list(POSITIVITY)} "
                         "or pass a twist.Positivity") from None


# ---------------------------------------------------------------- floor counter
class FloorCounter:
    """Counts how often the floor under z is hit (z < floor). Should stay at zero."""

    def __init__(self):
        self.hits = 0
        self.evaluations = 0

    def reset(self):
        self.hits = 0
        self.evaluations = 0


def safe_power(z, d, floor, counter=None):
    """z ** d computed as exp(d * log(z)), with a floor under z that is counted when hit."""
    if counter is not None:
        counter.hits += int((z < floor).sum().item())
        counter.evaluations += z.numel()
    return torch.exp(d * torch.log(torch.clamp(z, min=floor)))


# ---------------------------------------------------------------- hidden layer
class PowerLayer(nn.Module):
    """A layer of TWIST hidden units: out_j = (sum_i w_ji x_i) ** d_j + b_j.

    w_ji = positivity(raw_w), d_j = exp(mu + dev_j).
    exponent='individual' -> dev_j free; 'shared' -> dev_j fixed at 0.
    bias='nonneg' -> b >= 0, kept by projection after every optimiser step;
    bias='free'   -> b unconstrained (last hidden layer: a phase offset).
    time_input=True -> the last input is the time index, and unit j sees (t + s_j)
    with its own learnable origin shift s_j = positivity(raw_s) > 0.
    """

    def __init__(self, n_in, n_out, exponent="individual", bias="nonneg",
                 positivity="exp", time_input=False, floor=1e-300, counter=None):
        super().__init__()
        if exponent not in ("individual", "shared"):
            raise ValueError("exponent must be 'individual' or 'shared'")
        if bias not in ("nonneg", "free"):
            raise ValueError("bias must be 'nonneg' or 'free'")
        self.n_in, self.n_out = n_in, n_out
        self.exponent_mode, self.bias_mode = exponent, bias
        self.pos = get_positivity(positivity)
        self.time_input = time_input
        self.floor = floor
        self.counter = counter

        self.raw_w = nn.Parameter(torch.zeros(n_out, n_in, dtype=DTYPE))
        self.mu = nn.Parameter(torch.zeros((), dtype=DTYPE))
        if exponent == "individual":
            self.dev = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))
        else:
            self.register_buffer("dev", torch.zeros(n_out, dtype=DTYPE))
        self.b = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))
        if time_input:
            self.raw_s = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))

    # -- derived quantities
    def weights(self):
        return self.pos(self.raw_w)

    def log_exponents(self):
        return self.mu + self.dev

    def exponents(self):
        return torch.exp(self.log_exponents())

    def shifts(self):
        return self.pos(self.raw_s) if self.time_input else None

    # -- forward
    def linear(self, x, t=None):
        """z = sum_i w_i x_i (with (t + s_j) as the time input if this layer takes time)."""
        w = self.weights()
        if not self.time_input:
            return x @ w.T
        z = x @ w[:, :-1].T if x.shape[1] > 0 else torch.zeros(t.shape[0], self.n_out, dtype=DTYPE)
        return z + w[:, -1] * (t[:, None] + self.shifts())

    def forward(self, x, t=None):
        z = self.linear(x, t)
        return safe_power(z, self.exponents(), self.floor, self.counter) + self.b

    @torch.no_grad()
    def project_(self):
        if self.bias_mode == "nonneg":
            self.b.clamp_(min=0.0)

    def fix_exponents(self, fixed=True):
        self.mu.requires_grad_(not fixed)
        if self.exponent_mode == "individual":
            self.dev.requires_grad_(not fixed)


# ---------------------------------------------------------------- least-squares head
def design(phases):
    """[1, sin(g_1), ..., sin(g_K)]."""
    return torch.cat([torch.ones(phases.shape[0], 1, dtype=DTYPE), torch.sin(phases)], dim=1)


def ridge_head(phases, y, ridge):
    """Solve min_c mean((y - X c)^2) + ridge * sum_{k>=1} c_k^2, differentiably.

    The intercept c_0 is not penalised. Returns (c, fitted values).
    """
    X = design(phases)
    n, p = X.shape
    P = torch.eye(p, dtype=DTYPE)
    P[0, 0] = 0.0
    A = X.T @ X / n + ridge * P
    c = torch.linalg.solve(A, X.T @ y / n)
    return c, X @ c


TWO_PI = 2.0 * math.pi
