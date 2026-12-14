# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The general TWIST model: features (arccos-encoded) and/or a time index."""

import math

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .layers import DTYPE, PowerLayer, get_positivity


class TwistNet(nn.Module):
    """Stack of PowerLayers. forward(prep) returns the phases g (n x K)."""

    def __init__(self, n_feat_inputs, has_time, hidden, sharing, positivity, floor, counter):
        super().__init__()
        layers = []
        n_in = n_feat_inputs + (1 if has_time else 0)
        for i, width in enumerate(hidden):
            last = i == len(hidden) - 1
            layers.append(PowerLayer(n_in, width, exponent=sharing[i],
                                     bias="free" if last else "nonneg",
                                     positivity=positivity, time_input=(i == 0 and has_time),
                                     floor=floor, counter=counter))
            n_in = width
        self.layers = nn.ModuleList(layers)
        self.has_time = has_time

    def hidden_values(self, prep):
        """All hidden-layer outputs, first to last (the last one is the phases)."""
        h, out = prep["x"], []
        t = prep.get("t")
        for i, layer in enumerate(self.layers):
            h = layer(h, t if i == 0 else None)
            out.append(h)
        return out

    def forward(self, prep):
        return self.hidden_values(prep)[-1]

    def phase_steps(self, prep):
        if not self.has_time:
            return None
        g = self.forward(prep)[prep["order"]]
        return g[1:] - g[:-1]

    def project_(self):
        for layer in self.layers:
            layer.project_()

    def fix_exponents(self, fixed=True):
        for layer in self.layers:
            layer.fix_exponents(fixed)


class Twist(_TwistBase):
    """TWIST: y_hat = c_0 + sum_k c_k sin(g_k(inputs)), with power-law hidden layers.

    Parameters
    ----------
    hidden : sequence of int
        Hidden layer widths; the last one is K, the number of sinusoids.
    sharing : sequence of {'individual', 'shared'} or None
        Exponent mode per layer. Default: individual in layer 1, shared afterwards.
    positivity : 'exp', 'softplus' or a twist.Positivity
        Map for the weights and the origin shifts.
    eps : float
        Features are scaled to [-1 + eps, 1 - eps] before arccos.
    max_cycles : float
        Initial first-layer phases span between 0.5 and max_cycles cycles over the data.
    init_phase_offset : float or array of length K
        Initial offsets b of the last hidden layer.
    init_shift : float
        Initial origin shift (scaled-time units) of the first-layer units.
    lambda_mu, lambda_dev : float
        Ridge penalties on the layer means mu and on the deviations of log-exponents.
    ridge : float
        Ridge weight on the sine coefficients in the least-squares head (intercept free).
    lr, n_steps, clip : Adam learning rate, number of steps, gradient-norm clip.
    n_restarts, seed : random restarts (seed + r for restart r); the best is kept.
    alias_penalty : float
        Weight of mean(relu(|delta g| - pi)^2) over consecutive time steps; 0 = off.
    fix_exponents : bool
        Keep every exponent at its initial value d = 1 (Fourier-type model).
    floor : float
        Floor under z before the log; hits are counted in diagnostics.
    """

    def __init__(self, hidden=(16, 8), sharing=None, positivity="exp", eps=0.01,
                 max_cycles=10.0, init_phase_offset=0.0, init_shift=0.02,
                 lambda_mu=0.0, lambda_dev=0.0, floor=1e-300, **train_kw):
        super().__init__(**train_kw)
        self.hidden = tuple(int(h) for h in hidden)
        if sharing is None:
            sharing = ["individual"] + ["shared"] * (len(self.hidden) - 1)
        if len(sharing) != len(self.hidden):
            raise ValueError("sharing must have one entry per hidden layer")
        self.sharing = list(sharing)
        self.positivity = get_positivity(positivity)
        self.eps = eps
        self.max_cycles = max_cycles
        self.init_phase_offset = init_phase_offset
        self.init_shift = init_shift
        self.lambda_mu = lambda_mu
        self.lambda_dev = lambda_dev
        self.floor = floor

    # ------------------------------------------------------------ inputs
    @staticmethod
    def _columns(X, cols):
        if cols is None:
            return None
        if hasattr(X, "columns"):   # pandas
            return np.asarray(X[cols] if not isinstance(cols, (str, int)) else X[[cols]],
                              dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return X[:, np.atleast_1d(cols)]

    def _split(self, X, features, time):
        if features is None and time is None:
            if hasattr(X, "columns"):
                features = list(X.columns)
            else:
                a = np.asarray(X)
                features = list(range(1 if a.ndim == 1 else a.shape[1]))
        xf = self._columns(X, features)
        t = self._columns(X, time)
        return xf, (None if t is None else t[:, 0])

    def _encode(self, xf, t):
        """Scale features, apply arccos and the mirror; rescale time. Returns a prep dict."""
        prep = {}
        if xf is not None and xf.shape[1] > 0:
            rng = self.x_max_ - self.x_min_
            safe = np.where(rng > 0, rng, 1.0)
            s = (xf - self.x_min_) / safe
            s = np.where(rng > 0, s, 0.5)                  # constant feature -> middle
            s = -1 + self.eps + (2 - 2 * self.eps) * s
            s = np.clip(s, -1 + self.eps, 1 - self.eps)    # clip at prediction time
            theta = np.arccos(s)
            enc = np.empty((xf.shape[0], 2 * xf.shape[1]))
            enc[:, 0::2], enc[:, 1::2] = theta, math.pi - theta
            prep["x"] = torch.tensor(enc, dtype=DTYPE)
        else:
            n = len(t)
            prep["x"] = torch.zeros(n, 0, dtype=DTYPE)
        if t is not None:
            ts = (t - self.t_min_) / self.t_range_
            prep["t"] = torch.tensor(ts, dtype=DTYPE)
            prep["order"] = torch.as_tensor(np.argsort(ts, kind="stable"))
        return prep

    # ------------------------------------------------------------ build
    def _build(self, rng, prep, restart=0):
        n_feat_inputs = prep["x"].shape[1]
        has_time = "t" in prep
        net = TwistNet(n_feat_inputs, has_time, self.hidden, self.sharing,
                       self.positivity, self.floor, self.counter)
        pos = self.positivity
        with torch.no_grad():
            # --- first layer: weights giving phase ranges log-uniform in [0.5, max_cycles] cycles
            first = net.layers[0]
            H = first.n_out
            n_feat = n_feat_inputs // 2
            n_groups = n_feat + (1 if has_time else 0)
            lo, hi = math.log(0.5), math.log(max(self.max_cycles, 0.5 + 1e-9))
            strata = (rng.permutation(H) + rng.uniform(size=H)) / H   # stratified log-uniform
            cycles = np.exp(lo + strata * (hi - lo))
            W = np.zeros((H, first.n_in))
            minor = 0.05   # weight on the non-dominant angle of a feature, relative to dominant
            for j in range(H):
                share = rng.dirichlet(np.ones(n_groups))
                for f in range(n_feat):
                    dom = rng.integers(2)
                    W[j, 2 * f + dom] = share[f]
                    W[j, 2 * f + 1 - dom] = minor * share[f]
                if has_time:
                    W[j, -1] = share[-1]
            if has_time:
                first.raw_s.copy_(pos.inverse(torch.full((H,), self.init_shift, dtype=DTYPE)))
            first.raw_w.copy_(pos.inverse(torch.tensor(W, dtype=DTYPE)))
            z = first.linear(prep["x"], prep.get("t"))
            span = (z.max(0).values - z.min(0).values).numpy()
            scale = np.where(span > 0, 2 * math.pi * cycles / np.where(span > 0, span, 1.0), 1.0)
            first.raw_w.copy_(pos.inverse(torch.tensor(W * scale[:, None], dtype=DTYPE)))
            # --- later layers: random positive weights with mean 1/width
            for layer in net.layers[1:]:
                Wl = rng.lognormal(0.0, 1.0, size=(layer.n_out, layer.n_in))
                Wl /= layer.n_in * math.exp(0.5)
                layer.raw_w.copy_(pos.inverse(torch.tensor(Wl, dtype=DTYPE)))
            # --- offsets: zero, except the configurable last-layer phase offsets
            for layer in net.layers:
                layer.b.zero_()
            net.layers[-1].b.copy_(torch.as_tensor(
                np.broadcast_to(self.init_phase_offset, (net.layers[-1].n_out,)).copy(), dtype=DTYPE))
        return net

    def _penalty(self, net):
        pen = torch.zeros((), dtype=DTYPE)
        if self.lambda_mu > 0:
            pen = pen + self.lambda_mu * sum(l.mu ** 2 for l in net.layers)
        if self.lambda_dev > 0:
            pen = pen + self.lambda_dev * sum((l.dev ** 2).sum() for l in net.layers)
        return pen

    def _restart_summary(self, net):
        out = {"exponents": [l.exponents().detach().numpy().copy() for l in net.layers]}
        if net.has_time:
            out["shifts"] = net.layers[0].shifts().detach().numpy().copy()
        return out

    # ------------------------------------------------------------ public API
    def fit(self, X, y, features=None, time=None):
        """Fit the model.

        X : array (n, p) or DataFrame. features : columns of X used as ordinary features
        (indices or names). time : the column of X holding the time index (index or name).
        If both are None, every column is a feature.
        """
        xf, t = self._split(X, features, time)
        self.features_, self.time_ = features, time
        if xf is not None:
            self.x_min_, self.x_max_ = xf.min(0), xf.max(0)
        if t is not None:
            self.t_min_ = float(t.min())
            self.t_range_ = float(t.max() - t.min()) or 1.0
        if (xf is None or xf.shape[1] == 0) and t is None:
            raise ValueError("no inputs: give features and/or a time column")
        prep = self._encode(xf, t)
        prep["y"] = torch.tensor(np.asarray(y, dtype=float).ravel(), dtype=DTYPE)
        self._prep_train = prep
        return self._fit_prepared(prep)

    def predict(self, X):
        xf, t = self._split(X, self.features_, self.time_)
        return self._predict_prepared(self._encode(xf, t))

    def hidden_values(self, X=None):
        """Hidden-layer outputs (list of arrays) on X, or on the training data."""
        prep = self._prep_train if X is None else self._encode(*self._split(X, self.features_, self.time_))
        with torch.no_grad():
            return [h.numpy() for h in self.net_.hidden_values(prep)]

    def phases(self, X=None):
        return self.hidden_values(X)[-1]

    def report(self):
        """Fitted exponents, shifts, coefficients, weights and diagnostics."""
        net = self.net_
        out = {
            "exponents": [l.exponents().detach().numpy() for l in net.layers],
            "layer_mu": np.array([l.mu.item() for l in net.layers]),
            "deviations": [l.dev.detach().numpy() for l in net.layers],
            "sharing": self.sharing,
            "weights": [l.weights().detach().numpy() for l in net.layers],
            "offsets": [l.b.detach().numpy() for l in net.layers],
            "intercept": float(self.coef_[0]),
            "coefficients": self.coef_[1:].numpy(),
            "diagnostics": self.diagnostics_,
        }
        if net.has_time:
            s = net.layers[0].shifts().detach().numpy()
            out["shifts_scaled"] = s
            out["shifts_original_units"] = s * self.t_range_
        return out
