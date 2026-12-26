# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Building blocks: positivity maps, the hidden layers, the least-squares head."""

import math

import numpy as np
import torch
from torch import nn

DTYPE = torch.float64
TWO_PI = 2.0 * math.pi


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


# ---------------------------------------------------------------- exponents
class _Exponents(nn.Module):
    """log d_j = mu + dev_j; 'individual' -> dev free, 'shared' -> dev fixed at 0."""

    def _init_exponents(self, n_out, mode):
        if mode not in ("individual", "shared"):
            raise ValueError("exponent mode must be 'individual' or 'shared'")
        self.exponent_mode = mode
        self.mu = nn.Parameter(torch.zeros((), dtype=DTYPE))
        if mode == "individual":
            self.dev = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))
        else:
            self.register_buffer("dev", torch.zeros(n_out, dtype=DTYPE))

    def log_exponents(self):
        return self.mu + self.dev

    def exponents(self):
        return torch.exp(self.log_exponents())

    def exponent_params(self):
        return [self.mu] + ([self.dev] if self.exponent_mode == "individual" else [])

    @torch.no_grad()
    def set_exponents(self, d):
        logd = torch.log(torch.as_tensor(d, dtype=DTYPE))
        if self.exponent_mode == "shared":
            if (logd.max() - logd.min()) > 1e-12:
                raise ValueError("a shared layer needs one exponent for all its units")
            self.mu.copy_(logd[0])
        else:
            self.mu.copy_(logd.mean())
            self.dev.copy_(logd - logd.mean())


class _Offsets(nn.Module):
    """b >= 0 (kept by projection after each optimiser step), or no offset at all."""

    def _init_offsets(self, n_out, bias):
        if bias not in ("nonneg", "none"):
            raise ValueError("bias must be 'nonneg' or 'none'")
        self.bias_mode = bias
        if bias == "nonneg":
            self.b = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))
        else:
            self.register_buffer("b", torch.zeros(n_out, dtype=DTYPE))

    @torch.no_grad()
    def project_(self):
        if self.bias_mode == "nonneg":
            self.b.clamp_(min=0.0)


# ---------------------------------------------------------------- features
def angles(x, lo, hi, eps):
    """Two inputs in (0, 1) per feature, next to each other: theta / pi and (pi - theta) / pi,
    theta the arccosine of the feature scaled by its training minimum and maximum to
    [-(1 - eps), 1 - eps] and clipped there (a constant feature: 0)."""
    s = np.where(hi > lo, (x - lo) / np.where(hi > lo, hi - lo, 1.0), 0.5)
    a = np.arccos(np.clip((1 - eps) * (2 * s - 1), eps - 1, 1 - eps)) / math.pi
    return np.stack([a, 1 - a], 2).reshape(len(x), -1)


# ---------------------------------------------------------------- first hidden layer
class FirstLayer(_Exponents, _Offsets):
    """h_j = A_j * z_j ** d_j + b_j,  z_j = sum_i p_ji x_i,  sum_i p_ji = 1, p > 0.

    Every input x_i lies in (0, 1] on the training data: angles / pi.
    So z_j <= 1 on the training data, A_j is the largest phase the unit reaches there, and
    d_j only bends the curve. p_ji = pos(raw)/sum(pos(raw)) (a softmax with 'exp').
    """

    def __init__(self, n_in, n_out, exponent="individual", bias="nonneg", positivity="exp",
                 floor=1e-300, counter=None):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.pos = get_positivity(positivity)
        self.floor, self.counter = floor, counter
        self.raw_p = nn.Parameter(torch.zeros(n_out, n_in, dtype=DTYPE))
        self.raw_A = nn.Parameter(torch.zeros(n_out, dtype=DTYPE))
        self._init_exponents(n_out, exponent)
        self._init_offsets(n_out, bias)

    def mixing(self):
        q = self.pos(self.raw_p)
        return q / q.sum(1, keepdim=True)

    def amplitudes(self):
        return self.pos(self.raw_A)

    def linear(self, x):
        """z_j = sum_i p_ji x_i, where x holds the angle inputs (already / pi)."""
        return x @ self.mixing().T

    def forward(self, x):
        z = self.linear(x)
        return self.amplitudes() * safe_power(z, self.exponents(), self.floor, self.counter) + self.b


# ---------------------------------------------------------------- later hidden layers
class PowerLayer(_Exponents, _Offsets):
    """h_j = (sum_i w_ji x_i) ** d_j + b_j with w = pos(raw_w) > 0."""

    def __init__(self, n_in, n_out, exponent="shared", bias="nonneg", positivity="exp",
                 floor=1e-300, counter=None):
        super().__init__()
        self.n_in, self.n_out = n_in, n_out
        self.pos = get_positivity(positivity)
        self.floor, self.counter = floor, counter
        self.raw_w = nn.Parameter(torch.zeros(n_out, n_in, dtype=DTYPE))
        self._init_exponents(n_out, exponent)
        self._init_offsets(n_out, bias)

    def weights(self):
        return self.pos(self.raw_w)

    def linear(self, x):
        return x @ self.weights().T

    def forward(self, x):
        return safe_power(self.linear(x), self.exponents(), self.floor, self.counter) + self.b


# ---------------------------------------------------------------- least-squares head
def design(phases, pairs=None, linear=None, cos_means=None):
    """[1, sin(g_1..K), cos(g_1..K)]. cos_means: the means subtracted from the cosines (warp="tan",
    SeasonalNet.cos_means); None: the waves as they are. pairs = (rows, rows before them): the sines and cosines
    of the first less those of the second. linear (smoother="twist"): one more column at the
    end, the time on the trend clock, (t - start) / M."""
    cosines = torch.cos(phases) if cos_means is None else torch.cos(phases) - cos_means
    waves = torch.cat([torch.sin(phases), cosines], dim=1)
    if pairs is not None:
        waves = waves[pairs[0]] - waves[pairs[1]]
    X = torch.cat([torch.ones(len(waves), 1, dtype=DTYPE), waves], dim=1)
    return X if linear is None else torch.cat([X, linear[:, None]], dim=1)


def wave_power(X):
    """Mean of sin^2 + cos^2 for every unit of a design: 1, or less for differences, where it is
    small for slow units. The penalties multiply r_k^2 by it, so they act on what a unit adds
    to the fitted y (or to its changes) and not on how slow the unit is."""
    sines, cosines = (X[:, 1:] ** 2).mean(0).chunk(2)
    return (sines + cosines).clamp(min=1e-24)


def ridge_head(phases, y, ridge, pairs=None, linear=None, cos_means=None):
    """Solve min mean((y - X c)^2) + ridge * sum_k v_k (a_k^2 + e_k^2), differentiably.

    X = [1, sin g, cos g]; c = (c_0, a_1..K, e_1..K); the intercept is not penalised; v_k = 1,
    or wave_power(X) with pairs. With linear (smoother="twist", no pairs): X = [1, sin g, cos g,
    linear] and c ends with its coefficient b, which is not penalised either. cos_means: as in
    design; v_k stays 1, so it moves c_0 only, not the fitted values.
    Returns (c, fitted values).
    """
    X = design(phases, pairs, linear, cos_means)
    n, p = X.shape
    v = torch.ones(p - 1, dtype=DTYPE) if pairs is None else wave_power(X).repeat(2)
    if linear is not None:
        v[-1] = 0.0
    A = X.T @ X / n + ridge * torch.diag(torch.cat([torch.zeros(1, dtype=DTYPE), v]))
    c = torch.linalg.solve(A, X.T @ y / n)
    return c, X @ c
