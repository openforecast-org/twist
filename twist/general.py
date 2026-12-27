# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TWIST for cross-sectional data: features, encoded by their arccosines."""

import math

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .growth import choose_units
from .layers import DTYPE, FirstLayer, PowerLayer, angles, get_positivity



class TwistNet(nn.Module):
    """First layer h = A z^d + b over inputs in (0, 1]; later layers h = (W h)^d + b.
    The last hidden layer has no offset; its outputs are the phases g (n x K)."""

    def __init__(self, n_inputs, hidden, sharing, positivity, floor, counter):
        super().__init__()
        L = len(hidden)
        layers = [FirstLayer(n_inputs, hidden[0], exponent=sharing[0],
                             bias="none" if L == 1 else "nonneg", positivity=positivity,
                             floor=floor, counter=counter)]
        for i in range(1, L):
            layers.append(PowerLayer(hidden[i - 1], hidden[i], exponent=sharing[i],
                                     bias="none" if i == L - 1 else "nonneg",
                                     positivity=positivity, floor=floor, counter=counter))
        self.layers = nn.ModuleList(layers)

    def hidden_values(self, prep):
        """All hidden-layer outputs, first to last (the last one is the phases)."""
        h = self.layers[0](prep["x"])
        out = [h]
        for layer in self.layers[1:]:
            h = layer(h)
            out.append(h)
        return out

    def forward(self, prep):
        return self.hidden_values(prep)[-1]

    def phase_steps(self, prep, create_graph=False):
        return None                    # aliasing is a matter of time

    def project_(self):
        for layer in self.layers:
            layer.project_()

    @torch.no_grad()
    def limit_(self, n):
        """Limits that no sensible fit on n observations needs to cross: exponents in [0.1, 10],
        mixing weights from 1e-9, weights in [1e-9, 1e3] and amplitudes
        in [1e-3, 2 pi n], far above the fastest visible cycle."""
        def bound(raw, pos, low, high):
            raw.copy_(pos.inverse(pos(raw).clamp(low, high)))
        low, high = math.log(0.1), math.log(10.0)
        for layer in self.layers:
            if layer.mu.requires_grad:                 # not held fixed
                layer.mu.clamp_(low, high)
                layer.dev.copy_((layer.mu + layer.dev).clamp(low, high) - layer.mu)
        first = self.layers[0]
        first.raw_p.copy_(first.pos.inverse(first.mixing().clamp(min=1e-9)))
        bound(first.raw_A, first.pos, 1e-3, 2 * math.pi * n)
        for layer in self.layers[1:]:
            bound(layer.raw_w, layer.pos, 1e-9, 1e3)

    def exponent_params(self):
        return [p for layer in self.layers for p in layer.exponent_params()]

    def shift_params(self):
        return []

    def log_exponents_all(self):
        return torch.cat([layer.log_exponents() for layer in self.layers])


class Twist(_TwistBase):
    """TWIST: y_hat = c_0 + sum_k (a_k sin g_k + e_k cos g_k), phases from power-law layers.

    Parameters
    ----------
    hidden : 'auto' or sequence of int
        'auto' (default): one hidden layer, grown unit by unit. A new unit starts as the pattern
        that explains most of the residuals, then all units are trained again by
        Levenberg-Marquardt; their number, up to 30, is the one with the lowest MSE in five-fold
        cross-validation, see twist/growth.py. The trace is in diagnostics_["search"]. There is
        no random start, and only ridge, eps and seed (the folds) apply of the settings below.
        Otherwise the hidden layer widths; the last one is K, the number of phases.
    sharing : sequence of {'individual', 'shared'} or None
        Exponent mode per layer. Default: individual in layer 1, shared afterwards.
    positivity : 'exp', 'softplus' or a twist.Positivity
        Map for amplitudes, mixing weights (normalised) and weights.
    eps : float
        Features are scaled to [-(1 - eps), 1 - eps] before arccos.
    max_cycles : float
        Units start with phase ranges between 0.5 and max_cycles cycles over the data.
    lambda_exponent : float
        Ridge on every unit's log-exponent (default 0; the loss is on standardised y).
    lambda_mu, lambda_dev : float
        Optional ridges on the layer means and on the deviations of log-exponents.
    fix_exponents : bool or list of int
        Hold the exponents at their starting values (1 unless fit(start=...) is used): every
        layer (True), none (False), or the listed hidden layers, e.g. [1].
    ridge : float
        Ridge on the head coefficients (y standardised).
    optimizer : 'adam' or 'rprop'
        Rprop steps by the signs of the gradients, with a step size per parameter, and keeps
        the parameters within wide limits. In tests on time series it overfitted more easily.
    lr : float or None
        Adam's learning rate (default 0.01) or Rprop's first step (default 1e-4).
    n_steps, stage1_fraction, clip, n_restarts, seed,
    lbfgs, lbfgs_iter : training settings, see README.
    """

    def __init__(self, hidden="auto", sharing=None, positivity="exp", eps=0.01,
                 max_cycles=10.0, lambda_mu=0.0, lambda_dev=0.0,
                 floor=1e-300, ridge=1e-4, **train_kw):
        super().__init__(ridge=ridge, **train_kw)
        if self.alias_penalty:
            raise ValueError("alias_penalty is for time series (TwistTS)")
        self.auto = isinstance(hidden, str)
        if self.auto and hidden != "auto":
            raise ValueError("hidden must be 'auto' or the widths of the hidden layers")
        if self.auto and (sharing is not None or self.fix_exponents or lambda_mu or lambda_dev
                          or self.lambda_exponent):
            raise ValueError("hidden='auto' has one exponent per unit, free and without penalties: "
                             "set the widths to use sharing, fix_exponents or lambda_*")
        self.hidden = (0,) if self.auto else tuple(int(h) for h in hidden)
        self.sharing = list(sharing) if sharing is not None else None
        self._check_sharing()
        self.positivity = get_positivity(positivity)
        self.eps = eps
        self.max_cycles = max_cycles
        self.lambda_mu = lambda_mu
        self.lambda_dev = lambda_dev
        self.floor = floor

    def _check_sharing(self):
        if self.sharing is None:
            self.sharing = ["individual"] + ["shared"] * (len(self.hidden) - 1)
        if len(self.sharing) != len(self.hidden):
            raise ValueError("sharing must have one entry per hidden layer")

    # ------------------------------------------------------------ inputs
    @staticmethod
    def _columns(X, cols):
        """The features as an array: every column, or cols (indices or names)."""
        if cols is not None and np.size(cols) == 0:
            raise ValueError("no features")
        if hasattr(X, "columns"):   # pandas
            return np.asarray(X if cols is None else X[list(np.atleast_1d(cols))], dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return X if cols is None else X[:, np.atleast_1d(cols)]

    def _encode(self, x):
        return {"x": torch.tensor(angles(x, self.x_min_, self.x_max_, self.eps), dtype=DTYPE)}

    # ------------------------------------------------------------ build
    def _build(self, rng, prep, restart=0):
        if self._start is not None:
            return self._net_from_params(self._start)
        n_inputs = prep["x"].shape[1]
        net = TwistNet(n_inputs, self.hidden, self.sharing, self.positivity, self.floor, self.counter)
        pos = self.positivity
        with torch.no_grad():
            first = net.layers[0]
            H, n_feat = first.n_out, n_inputs // 2
            # mixing weights: per unit, a random share per feature; within a feature, the
            # dominant angle is chosen at random for each unit
            minor = 0.05
            P = np.zeros((H, n_inputs))
            for j in range(H):
                share = rng.dirichlet(np.ones(n_feat))
                for f in range(n_feat):
                    dom = rng.integers(2)
                    P[j, 2 * f + dom] = share[f]
                    P[j, 2 * f + 1 - dom] = minor * share[f]
            P /= P.sum(1, keepdims=True)
            first.raw_p.copy_(pos.inverse(torch.tensor(P, dtype=DTYPE)))
            # amplitudes: cycles over the training data, stratified log-uniform
            lo, hi = math.log(0.5), math.log(max(self.max_cycles, 0.5 + 1e-9))
            cycles = np.exp(lo + (rng.permutation(H) + rng.uniform(size=H)) / H * (hi - lo))
            z = first.linear(prep["x"])
            span = (z.max(0).values - z.min(0).values).numpy()
            A = np.where(span > 0, 2 * math.pi * cycles / np.where(span > 0, span, 1.0), 1.0)
            first.raw_A.copy_(pos.inverse(torch.tensor(A, dtype=DTYPE)))
            # later layers: random positive weights with mean 1/width
            for layer in net.layers[1:]:
                Wl = rng.lognormal(0.0, 1.0, size=(layer.n_out, layer.n_in))
                layer.raw_w.copy_(pos.inverse(torch.tensor(Wl / (layer.n_in * math.exp(0.5)), dtype=DTYPE)))
        return net

    def _fixed_exponent_params(self, net):
        """fix_exponents: True (every layer), False, or a list of hidden-layer indices."""
        if isinstance(self.fix_exponents, (list, tuple)):
            return [p for i in self.fix_exponents for p in net.layers[i].exponent_params()]
        return super()._fixed_exponent_params(net)

    def _extra_penalty(self, net):
        pen = torch.zeros((), dtype=DTYPE)
        if self.lambda_mu > 0:
            pen = pen + self.lambda_mu * sum(l.mu ** 2 for l in net.layers)
        if self.lambda_dev > 0:
            pen = pen + self.lambda_dev * sum((l.dev ** 2).sum() for l in net.layers)
        return pen

    def _restart_summary(self, net):
        return {"exponents": [l.exponents().detach().numpy().copy() for l in net.layers],
                "amplitudes": net.layers[0].amplitudes().detach().numpy().copy()}

    # ------------------------------------------------------------ public API
    def fit(self, X, y, features=None, start=None):
        """Fit the model.

        X : array (n, p) or DataFrame. features : the columns of X to use (indices or names);
        None (the default) takes them all.
        start : optional natural parameters (layout of get_params) to start every restart
        from instead of the initialisation; their scaling entries are ignored.
        """
        x = self._columns(X, features)
        self._start, self.features_ = start, features
        self.x_min_, self.x_max_ = x.min(0), x.max(0)
        if self.auto and start is None:
            return self._fit_auto(x, np.asarray(y, dtype=float).ravel())
        return self._fit_to(self._encode(x), y)

    def _fit_auto(self, x, y):
        units, mse = choose_units(x, y, self.ridge, self.eps, self.seed)
        w = np.maximum(units.theta[:, :-1], 1e-12)               # the maps need weights > 0
        A, K = w.sum(1), len(w)
        self._start = {"layers": [{"p": w / A[:, None], "A": A, "d": np.exp(units.theta[:, -1]), "b": np.zeros(K)}]}
        kept = self.n_restarts, self.n_steps, self.lbfgs
        try:                          # the units are trained: only the head is left
            self.n_restarts, self.n_steps, self.lbfgs = 1, 0, False
            self._fit_to(self._encode(x), y)
        finally:
            self.n_restarts, self.n_steps, self.lbfgs = kept
        self.diagnostics_["search"] = {"mse": mse}
        return self

    def predict(self, X):
        return self._predict_prepared(self._encode(self._columns(X, self.features_)))

    def refit_head(self, X, y):
        """Re-solve c_0, a, e by ridge least squares on (X, y), hidden parameters unchanged."""
        return self._refit_head_prepared(self._encode(self._columns(X, self.features_)), y)

    def hidden_values(self, X=None):
        """Hidden-layer outputs (list of arrays) on X, or on the training data."""
        prep = self._prep_train if X is None else self._encode(self._columns(X, self.features_))
        with torch.no_grad():
            return [h.numpy() for h in self.net_.hidden_values(prep)]

    def phases(self, X=None):
        return self.hidden_values(X)[-1]

    # ------------------------------------------------------------ natural parameters
    def get_params(self):
        """Natural parameter values as plain arrays (see README for the layout)."""
        first, out_layers = self.net_.layers[0], []
        L0 = {"p": first.mixing(), "A": first.amplitudes(), "d": first.exponents(), "b": first.b}
        out_layers.append({k: v.detach().numpy().copy() for k, v in L0.items()})
        for layer in self.net_.layers[1:]:
            out_layers.append({"w": layer.weights().detach().numpy().copy(),
                               "d": layer.exponents().detach().numpy().copy(),
                               "b": layer.b.detach().numpy().copy()})
        params = {"eps": self.eps,
                  "feat_lo": np.array(self.x_min_, dtype=float),
                  "feat_hi": np.array(self.x_max_, dtype=float),
                  "layers": out_layers}
        params.update(self._head_dict())
        return params

    def set_params(self, params, features=None):
        """Load natural parameter values (the layout of get_params) and build the network."""
        if params.get("t_lo") is not None:
            raise ValueError("these parameters are of a model with a time index, which Twist had "
                             "up to version 0.16.0")
        self.eps = params.get("eps", self.eps)
        self.x_min_ = np.asarray(params["feat_lo"], dtype=float)
        self.x_max_ = np.asarray(params["feat_hi"], dtype=float)
        self.features_, self.auto = features, False
        self.net_ = self._net_from_params(params)
        self._set_head(params)
        return self

    def _net_from_params(self, params):
        L = params["layers"]
        self.hidden = tuple(len(l["d"]) for l in L)
        if len(self.sharing) != len(self.hidden):
            self.sharing = None
            self._check_sharing()
        net = TwistNet(np.shape(L[0]["p"])[1], self.hidden, self.sharing, self.positivity,
                       self.floor, self.counter)
        pos, T = self.positivity, (lambda v: torch.as_tensor(np.asarray(v, dtype=float), dtype=DTYPE))
        for i, lp in enumerate(L):
            for key in ("p", "A", "w", "d"):
                if lp.get(key) is not None and not np.all(np.asarray(lp[key]) > 0):
                    raise ValueError(f"layer {i}: {key} must be positive")
            if i == 0 and not np.allclose(np.sum(lp["p"], 1), 1.0, rtol=0, atol=1e-10):
                raise ValueError("mixing weights p must sum to 1 in every unit")
        with torch.no_grad():
            for i, (layer, lp) in enumerate(zip(net.layers, L)):
                if i == 0:
                    layer.raw_p.copy_(pos.inverse(T(lp["p"])))
                    layer.raw_A.copy_(pos.inverse(T(lp["A"])))
                else:
                    layer.raw_w.copy_(pos.inverse(T(lp["w"])))
                layer.set_exponents(T(lp["d"]))
                b = T(lp.get("b", np.zeros(layer.n_out)))
                if layer.bias_mode == "none":
                    if torch.any(b != 0):
                        raise ValueError("the last hidden layer has no offset: its b must be zero")
                else:
                    if torch.any(b < 0):
                        raise ValueError("offsets of hidden layers before the last must be >= 0")
                    layer.b.copy_(b)
        return net

    def report(self):
        """Fitted natural parameters, head coefficients and diagnostics."""
        out = self.get_params()
        out["exponents"] = [l["d"] for l in out["layers"]]
        out["sharing"] = self.sharing
        out["diagnostics"] = getattr(self, "diagnostics_", None)
        return out
