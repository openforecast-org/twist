# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Seasonal TWIST: warped calendar clocks with whole-number harmonics."""

import math
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .layers import DTYPE, TWO_PI


def _warp(u, d):
    """u ** d for u in [0, 1 + ...), with 0 ** d = 0 exactly (no floor: u = 0 is legitimate)."""
    pos = u > 0
    return torch.where(pos, torch.exp(d * torch.log(torch.where(pos, u, torch.ones_like(u)))),
                       torch.zeros_like(u))


class SeasonalNet(nn.Module):
    """Layer 1: clocks c = u ** d, u = ((t + t0) mod m) / m.
    Layer 2: g_j = 2 pi * sum_c N_jc * clock_c + b_j, N whole numbers (fixed)."""

    def __init__(self, periods, multipliers):
        super().__init__()
        self.register_buffer("m", torch.tensor(periods, dtype=DTYPE))
        self.register_buffer("N", torch.tensor(multipliers, dtype=DTYPE))
        C, J = len(periods), len(multipliers)
        self.t0 = nn.Parameter(torch.zeros(C, dtype=DTYPE))
        self.delta = nn.Parameter(torch.zeros(C, dtype=DTYPE))
        self.b = nn.Parameter(torch.zeros(J, dtype=DTYPE))

    def exponents(self):
        return torch.exp(self.delta)

    def positions(self, t):
        return torch.remainder(t[:, None] + self.t0, self.m) / self.m

    def clocks(self, t):
        return _warp(self.positions(t), self.exponents())

    def hidden_values(self, prep):
        c = self.clocks(prep["t"])
        return [c, TWO_PI * c @ self.N.T + self.b]

    def forward(self, prep):
        return self.hidden_values(prep)[-1]

    def phase_steps(self, prep):
        """Phase advance between consecutive time points, measured inside the current cycle
        (the 2 pi * n jumps at cycle boundaries are not aliasing and are excluded)."""
        t = prep["t"][prep["order"]]
        dt = t[1:] - t[:-1]
        u = self.positions(t[:-1])
        u_next = u + dt[:, None] / self.m
        d = self.exponents()
        return TWO_PI * (_warp(u_next, d) - _warp(u, d)) @ self.N.T

    def project_(self):
        pass

    def fix_exponents(self, fixed=True):
        self.delta.requires_grad_(not fixed)


def build_multipliers(n_clocks, harmonics, cross_terms):
    """Rows of whole-number multipliers, one per term, and readable labels."""
    if isinstance(harmonics, Integral):
        harmonics = [list(range(1, harmonics + 1))] * n_clocks
    harmonics = [list(range(1, h + 1)) if isinstance(h, Integral) else list(h) for h in harmonics]
    if len(harmonics) != n_clocks:
        raise ValueError("harmonics must be an int or have one entry per clock")
    rows, labels = [], []
    for c, hs in enumerate(harmonics):
        for n in hs:
            if not isinstance(n, Integral):
                raise ValueError(f"harmonic multipliers must be whole numbers, got {n!r}")
            row = [0] * n_clocks
            row[c] = int(n)
            rows.append(row)
            labels.append({c: int(n)})
    for term in cross_terms:
        row = [0] * n_clocks
        for c, n in dict(term).items():
            if not isinstance(n, Integral):
                raise ValueError(f"cross-term multipliers must be whole numbers, got {n!r}")
            row[int(c)] = int(n)
        rows.append(row)
        labels.append({int(c): int(n) for c, n in dict(term).items()})
    return rows, labels


class SeasonalTwist(_TwistBase):
    """Seasonal TWIST for regularly sampled series with fixed calendar cycles.

    Parameters
    ----------
    periods : sequence of numbers
        One clock per entry, with that period (in units of the time index). Repeat a
        period to give a cycle more than one clock, e.g. (24, 24, 168).
    harmonics : int, or one int / list of ints per clock
        Whole-number multipliers for each clock alone: 3 means 1, 2, 3.
    cross_terms : list of dicts {clock_index: multiplier}
        Terms combining clocks, e.g. [{0: 1, 1: 1}, {0: 1, 1: -1}].
    pairs : bool
        If True (default) every term gives two components with initial offsets 0 and pi/2
        (a sine and a cosine), so that with d = 1 the span equals harmonic regression for
        any offsets. If False, one component per term with offset init_phase_offset.
    lambda_exponent : float
        Ridge penalty on the log-exponents of the clocks (shrinks d towards 1).
    random_t0 : bool
        Restarts after the first draw initial start shifts t0 uniformly in [0, m).
    Training parameters (ridge, lr, n_steps, clip, n_restarts, seed, alias_penalty,
    fix_exponents) are as for twist.Twist.
    """

    def __init__(self, periods=(24,), harmonics=3, cross_terms=(), pairs=True,
                 init_phase_offset=0.0, lambda_exponent=0.0, random_t0=True, **train_kw):
        super().__init__(**train_kw)
        self.periods = [float(p) for p in periods]
        rows, labels = build_multipliers(len(self.periods), harmonics, cross_terms)
        self.pairs = pairs
        if pairs:
            self.multipliers = [r for r in rows for _ in (0, 1)]
            self.term_labels = [dict(l, kind=k) for l in labels for k in ("sin", "cos")]
            self.init_offsets = np.tile([0.0, math.pi / 2], len(rows))
        else:
            self.multipliers = rows
            self.term_labels = labels
            self.init_offsets = np.broadcast_to(init_phase_offset, (len(rows),)).astype(float)
        self.lambda_exponent = lambda_exponent
        self.random_t0 = random_t0

    def _build(self, rng, prep, restart=0):
        net = SeasonalNet(self.periods, self.multipliers)
        with torch.no_grad():
            net.b.copy_(torch.tensor(self.init_offsets, dtype=DTYPE))
            if restart > 0 and self.random_t0:
                net.t0.copy_(torch.tensor(rng.uniform(0, 1, len(self.periods)) * np.array(self.periods),
                                          dtype=DTYPE))
        return net

    def _penalty(self, net):
        if self.lambda_exponent > 0:
            return self.lambda_exponent * (net.delta ** 2).sum()
        return torch.zeros((), dtype=DTYPE)

    def _restart_summary(self, net):
        return {"exponents": net.exponents().detach().numpy().copy(),
                "t0": net.t0.detach().numpy().copy()}

    def _prep(self, t):
        t = np.asarray(t, dtype=float).ravel()
        return {"t": torch.tensor(t, dtype=DTYPE),
                "order": torch.as_tensor(np.argsort(t, kind="stable"))}

    # ------------------------------------------------------------ public API
    def fit(self, t, y):
        """t : time index (1-D, same units as the periods). y : response."""
        prep = self._prep(t)
        prep["y"] = torch.tensor(np.asarray(y, dtype=float).ravel(), dtype=DTYPE)
        self._prep_train = prep
        return self._fit_prepared(prep)

    def predict(self, t):
        return self._predict_prepared(self._prep(t))

    def hidden_values(self, t=None):
        prep = self._prep_train if t is None else self._prep(t)
        with torch.no_grad():
            return [h.numpy() for h in self.net_.hidden_values(prep)]

    def phases(self, t=None):
        return self.hidden_values(t)[-1]

    def report(self):
        net = self.net_
        return {
            "periods": self.periods,
            "exponents": net.exponents().detach().numpy(),
            "t0": net.t0.detach().numpy(),
            "terms": self.term_labels,
            "offsets": net.b.detach().numpy(),
            "intercept": float(self.coef_[0]),
            "coefficients": self.coef_[1:].numpy(),
            "diagnostics": self.diagnostics_,
        }
