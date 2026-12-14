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
    Layer 2: g_k = 2 pi * sum_c N_kc * clock_c, N whole numbers (fixed), no offset
    (the head's sine-cosine pair absorbs the phase)."""

    def __init__(self, periods, multipliers, shift_units="period"):
        super().__init__()
        if shift_units not in ("period", "time"):
            raise ValueError("shift_units must be 'period' or 'time'")
        self.register_buffer("m", torch.tensor(periods, dtype=DTYPE))
        self.register_buffer("N", torch.tensor(multipliers, dtype=DTYPE))
        C = len(periods)
        # the learned shift: a fraction of the period (t0 = m * phi) or time units (t0 = phi)
        self.register_buffer("shift_scale", self.m.clone() if shift_units == "period"
                             else torch.ones(C, dtype=DTYPE))
        self.phi = nn.Parameter(torch.zeros(C, dtype=DTYPE))
        self.delta = nn.Parameter(torch.zeros(C, dtype=DTYPE))

    def exponents(self):
        return torch.exp(self.delta)

    def t0(self):
        """Start shifts in time units."""
        return self.phi * self.shift_scale

    @torch.no_grad()
    def set_t0(self, t0):
        self.phi.copy_(torch.as_tensor(np.asarray(t0, dtype=float), dtype=DTYPE) / self.shift_scale)

    def positions(self, t):
        return torch.remainder(t[:, None] + self.t0(), self.m) / self.m

    def clocks(self, t):
        return _warp(self.positions(t), self.exponents())

    def hidden_values(self, prep):
        c = self.clocks(prep["t"])
        return [c, TWO_PI * c @ self.N.T]

    def forward(self, prep):
        return self.hidden_values(prep)[-1]

    def phase_steps(self, prep, create_graph=False):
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

    def exponent_params(self):
        return [self.delta]

    def shift_params(self):
        return [self.phi]

    def log_exponents_all(self):
        return self.delta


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
        Every term gives one phase, which enters the head as a sine-cosine pair.
    off_grid : bool
        Restart r of R starts clock c at t0 = m_c * (q_c(r) + 0.5) / R: evenly spread over
        the cycle, in an order q_c shuffled independently per clock (the first clock in
        order), so that several clocks are not moved in lockstep. off_grid=True moves any
        start that puts a sampled time exactly on a cycle boundary by half a sampling step.
    shift_units : 'period' or 'time'
        The learned shift is phi with t0 = m * phi ('period', the default), so that the
        optimiser moves every clock's shift by the same fraction of its cycle; or t0 itself in
        time units ('time'). get_params and set_params use time units either way.
    Training parameters (ridge, lr, n_steps, clip, n_restarts, seed, lambda_exponent,
    alias_penalty, fix_exponents, lbfgs, lbfgs_iter) are as for twist.Twist. There is no
    stage 1 here: the exponents and shifts are the only trained parameters (the head is
    solved), so holding them fixed would leave nothing to train; stage1_fraction is ignored.
    """

    def __init__(self, periods=(24,), harmonics=3, cross_terms=(), off_grid=False,
                 shift_units="period", **train_kw):
        super().__init__(**train_kw)
        self.periods = [float(p) for p in periods]
        self.multipliers, self.term_labels = build_multipliers(len(self.periods), harmonics,
                                                               cross_terms)
        self.off_grid = off_grid
        self.shift_units = shift_units

    def _build(self, rng, prep, restart=0):
        if getattr(self, "_start", None) is not None:
            return self._net_from_params(self._start)
        net = SeasonalNet(self.periods, self.multipliers, self.shift_units)
        net.set_t0(self.start_shifts(prep["t"].numpy())[restart])
        return net

    def start_shifts(self, t):
        """Starting t0 of every restart (R x clocks), evenly spread over each cycle."""
        R, m = self.n_restarts, np.array(self.periods)
        order = np.random.default_rng(self.seed)
        q = np.column_stack([np.arange(R)] + [order.permutation(R) for _ in m[1:]])
        t0 = m * (q + 0.5) / R
        if self.off_grid:
            ts = np.sort(np.asarray(t, dtype=float))
            step = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
            for r in range(R):
                for c in range(len(m)):
                    pos = np.remainder(ts + t0[r, c], m[c])
                    if np.any(np.isclose(pos, 0, atol=1e-9) | np.isclose(pos, m[c], atol=1e-9)):
                        t0[r, c] += 0.5 * step
        return t0

    def _restart_summary(self, net):
        return {"exponents": net.exponents().detach().numpy().copy(),
                "t0": net.t0().detach().numpy().copy()}

    def _prep(self, t):
        t = np.asarray(t, dtype=float).ravel()
        return {"t": torch.tensor(t, dtype=DTYPE),
                "order": torch.as_tensor(np.argsort(t, kind="stable"))}

    # ------------------------------------------------------------ public API
    def fit(self, t, y, start=None):
        """t : time index (1-D, same units as the periods). y : response.
        start : optional natural parameters (layout of get_params) to start every restart from;
        its periods and multipliers must match the model's."""
        if start is not None and (list(map(float, start["m"])) != self.periods
                                  or np.asarray(start["N"]).tolist() != self.multipliers):
            raise ValueError("start must have the model's periods and multipliers")
        self._start = start
        prep = self._prep(t)
        prep["y"] = self._standardise(y)
        self._prep_train = prep
        return self._fit_prepared(prep)

    def predict(self, t):
        return self._predict_prepared(self._prep(t))

    def refit_head(self, t, y):
        """Re-solve c_0, a, e by ridge least squares on (t, y), clocks unchanged."""
        return self._refit_head_prepared(self._prep(t), y)

    def hidden_values(self, t=None):
        prep = self._prep_train if t is None else self._prep(t)
        with torch.no_grad():
            return [h.numpy() for h in self.net_.hidden_values(prep)]

    def phases(self, t=None):
        return self.hidden_values(t)[-1]

    def get_params(self):
        net = self.net_
        out = {"m": net.m.numpy().copy(), "t0": net.t0().detach().numpy().copy(),
               "d": net.exponents().detach().numpy().copy(), "N": net.N.numpy().astype(int)}
        out.update(self._head_dict())
        return out

    def set_params(self, params):
        """Load natural parameter values (the layout of get_params)."""
        N = np.asarray(params["N"])
        self.periods = [float(m) for m in params["m"]]
        self.multipliers = N.astype(int).tolist()
        self.net_ = self._net_from_params(params)
        self._set_head(params)
        return self

    def _net_from_params(self, params):
        N = np.asarray(params["N"])
        if not np.all(N == np.round(N)):
            raise ValueError("multipliers N must be whole numbers")
        if not np.all(np.asarray(params["d"]) > 0) or not np.all(np.asarray(params["m"]) > 0):
            raise ValueError("exponents d and periods m must be positive")
        net = SeasonalNet([float(m) for m in params["m"]], np.asarray(params["N"]).astype(int).tolist(),
                          self.shift_units)
        net.set_t0(params["t0"])
        with torch.no_grad():
            net.delta.copy_(torch.log(torch.as_tensor(np.asarray(params["d"], dtype=float), dtype=DTYPE)))
        return net

    def report(self):
        out = self.get_params()
        out.update({"periods": self.periods, "exponents": out["d"], "terms": self.term_labels,
                    "diagnostics": getattr(self, "diagnostics_", None)})
        return out
