# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The general TWIST model: features (arccos-encoded) and/or a time index."""

import math

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .layers import DTYPE, FirstLayer, PowerLayer, design, get_positivity, ridge_head, wave_power
from .level import on_grid


OFF = 1e-3         # a unit with a smaller amplitude (in sds of y) is switched off
MINUTE = 1e-7      # a starting share or weight that is zero in effect (the maps need > 0)


class TwistNet(nn.Module):
    """First layer h = A z^d + b over inputs in (0, 1]; later layers h = (W h)^d + b.
    The last hidden layer has no offset; its outputs are the phases g (n x K)."""

    def __init__(self, n_feat_inputs, has_time, hidden, sharing, positivity, floor, counter):
        super().__init__()
        L = len(hidden)
        layers = [FirstLayer(n_feat_inputs + (1 if has_time else 0), hidden[0], exponent=sharing[0],
                             bias="none" if L == 1 else "nonneg", positivity=positivity,
                             time_input=has_time, floor=floor, counter=counter)]
        for i in range(1, L):
            layers.append(PowerLayer(hidden[i - 1], hidden[i], exponent=sharing[i],
                                     bias="none" if i == L - 1 else "nonneg",
                                     positivity=positivity, floor=floor, counter=counter))
        self.layers = nn.ModuleList(layers)
        self.has_time = has_time

    def hidden_values(self, prep):
        """All hidden-layer outputs, first to last (the last one is the phases)."""
        h = self.layers[0](prep["x"], prep.get("t"))
        out = [h]
        for layer in self.layers[1:]:
            h = layer(h)
            out.append(h)
        return out

    def forward(self, prep):
        return self.hidden_values(prep)[-1]

    def phase_steps(self, prep, create_graph=False):
        """|dg/dt| (time alone, features held fixed) times the gap to the next time point."""
        if not self.has_time:
            return None
        with torch.enable_grad():
            t = prep["t"].detach().clone().requires_grad_(True)
            g = self.forward(dict(prep, t=t))
            dg = torch.stack([torch.autograd.grad(g[:, k].sum(), t, create_graph=create_graph,
                                                  retain_graph=True)[0]
                              for k in range(g.shape[1])], 1)
        return dg * prep["dtau"][:, None]

    def project_(self):
        for layer in self.layers:
            layer.project_()

    @torch.no_grad()
    def limit_(self, n):
        """Limits that no sensible fit on n observations needs to cross: exponents in [0.1, 10],
        shifts in [1e-4, 10], mixing weights from 1e-9, weights in [1e-9, 1e3] and amplitudes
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
        if first.time_input:
            bound(first.raw_s, first.pos, 1e-4, 10.0)
        for layer in self.layers[1:]:
            bound(layer.raw_w, layer.pos, 1e-9, 1e3)
        if hasattr(self, "log_gate"):
            self.log_gate.clamp_(math.log(1e-9), math.log(1e3))
            self.log_noise.clamp_(math.log(1e-6), 0.0)

    def exponent_params(self):
        return [p for layer in self.layers for p in layer.exponent_params()]

    def shift_params(self):
        return [p for layer in self.layers for p in layer.shift_params()]

    def log_exponents_all(self):
        return torch.cat([layer.log_exponents() for layer in self.layers])


def periodogram_cycles(y, n_units):
    """Cycles over the sample span of the n_units largest periodogram peaks of y
    (regularly spaced y, in time order). Fewer peaks than units -> shorter array."""
    n = len(y)
    power = np.abs(np.fft.rfft(y - y.mean())) ** 2
    k = np.arange(len(power))
    inner = np.arange(1, len(power))
    left = power[inner] > power[inner - 1]
    right = np.append(power[inner[:-1]] >= power[inner[:-1] + 1], True)
    peaks = inner[left & right]
    peaks = peaks[np.argsort(power[peaks])[::-1]][:n_units]
    return k[peaks] * (n - 1) / n, peaks


def additive_fit(theta, y, order=3, pairs=None):
    """Least-squares fit of y on cos(k pi theta_f), k = 0..order, for every feature f: a rough
    additive effect of the features (theta: their angles over pi, one column per feature).
    With pairs of rows, y are the changes between them, and so are the cosines."""
    Z = np.column_stack([np.cos(k * math.pi * theta) for k in range(1, order + 1)])
    if pairs is not None:
        Z = Z[pairs[0]] - Z[pairs[1]]
    Z = np.column_stack([np.ones(len(y)), Z])
    return Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


class Twist(_TwistBase):
    """TWIST: y_hat = c_0 + sum_k (a_k sin g_k + e_k cos g_k), phases from power-law layers.

    Parameters
    ----------
    hidden : sequence of int
        Hidden layer widths; the last one is K, the number of phases.
    sharing : sequence of {'individual', 'shared'} or None
        Exponent mode per layer. Default: individual in layer 1, shared afterwards.
    positivity : 'exp', 'softplus' or a twist.Positivity
        Map for amplitudes, mixing weights (normalised), weights and origin shifts.
    eps : float
        Features are scaled to [-(1 - eps), 1 - eps] before arccos.
    init : 'auto', 'spread' or 'periodogram'
        Starting amplitudes of the first layer. 'spread': phase ranges stratified log-uniform
        in [0.5, max_cycles] cycles. 'periodogram' (needs a time index): the
        largest periodogram peaks of y, computed on a regular grid (gaps are filled with the
        mean, duplicates averaged). One unit per unit of the narrowest hidden layer starts at
        a peak and is passed through the later layers unmixed. With features, the peaks are
        those of y less a rough additive effect of the features, only half as many units
        start at one, and these see almost only time. The other units start as in 'spread'.
        'auto': periodogram when it applies.
    init_shift : float
        Initial origin shift s_j (scaled-time units).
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
        the parameters within wide limits. It fits more closely, and overfits more easily.
    lr : float or None
        Adam's learning rate (default 0.01) or Rprop's first step (default 1e-4).
    unit_penalty : float
        Penalty on the amplitude of every unit, which switches off the units that are not
        needed (needs optimizer='rprop'). With 1, a unit stays on if its amplitude is above the
        largest one that a periodogram of white noise would show by chance; 0 (default): no
        penalty. Units that the others can replace are then dropped, and the rest refitted
        without the penalty.
    level : None, 'lowess', 'supsmu' or 'diff'
        For y whose level changes over time. A smoother (greybox package): y = level + network,
        fitted by smoothing y, fitting the network to the rest, smoothing y less the network
        and fitting once more; forecasts keep the last level. 'diff': the changes of y between
        observations one time step apart are fitted by the changes of the network; forecasts
        start from the last observation, without a drift.
    span : float or None
        Width of the smoother's window in units of the time index. None: the longest cycle found in y,
        times 1.75 for lowess, which gives less weight to distant points.
    n_steps, stage1_fraction, clip, n_restarts, seed, alias_penalty,
    lbfgs, lbfgs_iter : training settings, see README.
    """

    def __init__(self, hidden=(16, 8), sharing=None, positivity="exp", eps=0.01, init="auto",
                 max_cycles=10.0, init_shift=0.02, lambda_mu=0.0, lambda_dev=0.0,
                 floor=1e-300, ridge=1e-4, unit_penalty=0.0, **train_kw):
        super().__init__(ridge=ridge, **train_kw)
        if unit_penalty < 0:
            raise ValueError("unit_penalty must not be negative")
        if unit_penalty > 0 and self.optimizer != "rprop":
            raise ValueError("unit_penalty needs optimizer='rprop'")
        self.unit_penalty = unit_penalty
        self.hidden = tuple(int(h) for h in hidden)
        self.sharing = list(sharing) if sharing is not None else None
        self._check_sharing()
        self.positivity = get_positivity(positivity)
        if init not in ("auto", "spread", "periodogram"):
            raise ValueError("init must be 'auto', 'spread' or 'periodogram'")
        self.eps = eps
        self.init = init
        self.max_cycles = max_cycles
        self.init_shift = init_shift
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
        if features is None:           # every column except the time index
            if hasattr(X, "columns"):
                features = [c for c in X.columns if c != time]
            else:
                a = np.asarray(X)
                p = 1 if a.ndim == 1 else a.shape[1]
                features = [j for j in range(p) if time is None or j != time % p]
            if not features:
                features = None
        elif not isinstance(features, (str, int)) and len(features) == 0:
            features = None            # features=[]: the time index alone
        xf = self._columns(X, features)
        t = self._columns(X, time)
        return xf, (None if t is None else t[:, 0])

    def _encode(self, xf, t):
        """Features -> theta/pi and (pi - theta)/pi; time -> tau. Returns a prep dict."""
        prep = {}
        if xf is not None and xf.shape[1] > 0:
            rng = self.x_max_ - self.x_min_
            safe = np.where(rng > 0, rng, 1.0)
            s = np.where(rng > 0, (xf - self.x_min_) / safe, 0.5)    # constant feature -> 0
            xs = (1 - self.eps) * (2 * s - 1)
            xs = np.clip(xs, -(1 - self.eps), 1 - self.eps)           # clip at prediction time
            theta = np.arccos(xs)
            enc = np.empty((xf.shape[0], 2 * xf.shape[1]))
            enc[:, 0::2], enc[:, 1::2] = theta / math.pi, (math.pi - theta) / math.pi
            prep["x"] = torch.tensor(enc, dtype=DTYPE)
        else:
            prep["x"] = torch.zeros(len(t), 0, dtype=DTYPE)
        if t is not None:
            tau = (np.asarray(t, dtype=float) - self.t_min_) / self.t_range_
            prep["t"] = torch.tensor(tau, dtype=DTYPE)
            prep["order"] = torch.as_tensor(np.argsort(tau, kind="stable"))
            uniq, idx = np.unique(tau, return_inverse=True)
            gaps = np.diff(uniq)
            if len(gaps) == 0:
                dtau = np.zeros_like(tau)
            else:
                gaps = np.append(gaps, gaps[-1])     # last point: the previous gap
                dtau = gaps[idx]
            prep["dtau"] = torch.tensor(dtau, dtype=DTYPE)
        return prep

    # ------------------------------------------------------------ build
    def _periodogram_applies(self, prep):
        """At least four distinct times, and next to features a unit to spare for a frequency."""
        if "t" not in prep or (prep["x"].shape[1] > 0 and min(self.hidden) < 2):
            return False
        return len(torch.unique(prep["t"])) > 3

    def _n_time_units(self, n_feat):
        """First-layer units that start at a periodogram peak: one per unit of the narrowest
        hidden layer, or half of that next to features."""
        return min(self.hidden) // 2 if n_feat > 0 else min(self.hidden)

    def _build(self, rng, prep, restart=0):
        net = self._new_net(rng, prep, restart)
        if self.unit_penalty > 0:      # a gate per unit and the noise level, see _head_objective
            with torch.no_grad():
                g = net(prep)
                c, fitted = ridge_head(g, prep["y"], self.ridge, prep.get("pairs"))
                noise = torch.sqrt(torch.mean((prep["y"] - fitted) ** 2))
                r = self._unit_amplitudes(c, g, prep)
                net.log_gate = nn.Parameter(torch.log(r.clamp(1e-6, 1e3)))
                net.log_noise = nn.Parameter(torch.log(noise.clamp(1e-6, 1.0)))
        return net

    @staticmethod
    def _unit_amplitudes(c, g, prep):
        """Amplitude of every unit; for differences, that of the changes it makes."""
        a, e = c[1:].chunk(2)
        r = torch.hypot(a, e)
        return r if "pairs" not in prep else r * wave_power(design(g, prep["pairs"])).sqrt()

    def _head_objective(self, g, net, prep):
        """With unit_penalty, the head minimises rmse + lam * sum_k r_k, r_k the amplitude of
        unit k (a square-root group lasso, whose lam does not depend on the noise level; the
        ridge aside). It is written as the minimum over the noise level s and gates w_k of
            (mse + ridge * sum r_k^2) / (2 s) + s / 2 + lam / 2 * sum(r_k^2 / w_k + w_k),
        which is smooth and leaves a ridge problem for the coefficients.
        lam: for white noise with sd s, P(r > 2 s lam) = exp(-n lam^2) at one frequency, so over
        n / 2 of them a noise peak passes with a chance of at most 5%."""
        if self.unit_penalty == 0:
            return super()._head_objective(g, net, prep)
        y = prep["y"]
        n = len(y)
        lam = self._noise_level(n)
        s, w = net.log_noise.exp(), net.log_gate.exp()
        X, root = design(g, prep.get("pairs")), torch.sqrt(w).repeat(2)
        # columns in units of the amplitudes r_k (see _unit_amplitudes)
        scale = 1.0 if "pairs" not in prep else wave_power(X).sqrt().repeat(2)
        X = X[:, 1:] / scale
        mean = X.mean(0)
        Z, yc = (X - mean) * root, y - y.mean()
        u = torch.linalg.solve(Z.T @ Z / n + torch.diag(self.ridge * root ** 2 + s * lam), Z.T @ yc / n)
        c = u * root
        mse = torch.mean((yc - Z @ u) ** 2)
        obj = (mse + self.ridge * (c ** 2).sum()) / (2 * s) + s / 2 + lam / 2 * ((u ** 2).sum() + w.sum())
        return obj, mse, torch.cat([(y.mean() - mean @ c)[None], c / scale])

    def _finish(self, st, prep, polish=True):
        run = super()._finish(st, prep, polish)
        if self.unit_penalty > 0:      # the units that stay on, without the shrinkage
            pairs = prep.get("pairs")
            with torch.no_grad():
                g = run["net"](prep)
                on = self._unit_amplitudes(run["coef_std"], g, prep) > OFF
                on = self._drop_units(g, prep["y"], on, pairs)
                c = self._solve_head(g, prep["y"], on, pairs)
                run["mse_std"] = torch.mean((prep["y"] - design(g, pairs) @ c) ** 2).item()
            run["coef_std"] = c
        return run

    def _noise_level(self, n):
        """lam of the penalty, see _head_objective."""
        return self.unit_penalty * math.sqrt(math.log(n / (2 * 0.05)) / n)

    def _drop_units(self, g, y, on, pairs=None):
        """Switch off units that the others can replace, such as duplicates, which the penalty
        leaves on: one at a time, that whose removal raises the MSE least (the head solved
        again), while this is below 2 lam^2 MSE, what a chance peak of amplitude 2 s lam in
        white noise explains."""
        X = design(g, pairs)
        n, K = len(y), g.shape[1]
        v = torch.ones(K, dtype=DTYPE) if pairs is None else wave_power(X)
        G, b = X.T @ X / n, X.T @ y / n
        A = G + self.ridge * torch.diag(torch.cat([torch.zeros(1, dtype=DTYPE), v, v]))

        def mse(units):
            i = torch.tensor([0] + [1 + k for k in units] + [1 + K + k for k in units])
            c = torch.linalg.solve(A[i][:, i], b[i])
            return (torch.mean(y ** 2) - 2 * b[i] @ c + c @ G[i][:, i] @ c).item()

        units = torch.nonzero(on)[:, 0].tolist()
        now = mse(units)
        limit = 2 * self._noise_level(n) ** 2 * now
        while len(units) > 1:
            after, k = min((mse([j for j in units if j != k]), k) for k in units)
            if after - now > limit:
                break
            units, now = [j for j in units if j != k], after
        on = torch.zeros(K, dtype=torch.bool)
        on[units] = True
        return on

    def _solve_head(self, g, y, on=None, pairs=None):
        """The head for the units that are on; those switched off keep zero coefficients."""
        if on is None:
            if self.unit_penalty == 0:
                return super()._solve_head(g, y)
            a, e = self.coef_[1:].chunk(2)
            on = torch.hypot(a, e) > 0
        c = torch.zeros(1 + 2 * g.shape[1], dtype=DTYPE)
        c[torch.cat([torch.ones(1, dtype=torch.bool), on, on])] = ridge_head(g[:, on], y, self.ridge, pairs)[0]
        return c

    def _new_net(self, rng, prep, restart):
        if getattr(self, "_start", None) is not None:
            self.init_used_ = "start"
            return self._net_from_params(self._start, prep["x"].shape[1] // 2, "t" in prep)
        n_feat_inputs = prep["x"].shape[1]
        has_time = "t" in prep
        net = TwistNet(n_feat_inputs, has_time, self.hidden, self.sharing,
                       self.positivity, self.floor, self.counter)
        pos = self.positivity
        with torch.no_grad():
            first = net.layers[0]
            H = first.n_out
            # mixing weights: per unit, a random share per input group; within a feature,
            # the dominant angle is chosen at random for each unit
            n_feat = n_feat_inputs // 2
            n_groups = n_feat + (1 if has_time else 0)
            minor = 0.05
            P = np.zeros((H, first.n_in))
            for j in range(H):
                share = rng.dirichlet(np.ones(n_groups))
                for f in range(n_feat):
                    dom = rng.integers(2)
                    P[j, 2 * f + dom] = share[f]
                    P[j, 2 * f + 1 - dom] = minor * share[f]
                if has_time:
                    P[j, -1] = share[-1]
            P /= P.sum(1, keepdims=True)
            first.raw_p.copy_(pos.inverse(torch.tensor(P, dtype=DTYPE)))
            if has_time:
                first.raw_s.copy_(pos.inverse(torch.full((H,), self.init_shift, dtype=DTYPE)))
            # target cycles over the training data
            time_units = 0            # units that carry a periodogram frequency
            lo, hi = math.log(0.5), math.log(max(self.max_cycles, 0.5 + 1e-9))
            strata = (rng.permutation(H) + rng.uniform(size=H)) / H   # stratified log-uniform
            cycles = np.exp(lo + strata * (hi - lo))
            use_pg = self.init == "periodogram" or (self.init == "auto" and self._periodogram_applies(prep))
            if use_pg:
                if not self._periodogram_applies(prep):
                    raise ValueError("init='periodogram' needs a time index with at least four distinct "
                                     "times and, with features, two units in every hidden layer")
                y_start, pairs = prep["y"].numpy(), prep.get("pairs")
                if n_feat > 0:        # frequencies of what the features leave unexplained
                    y_start = y_start - additive_fit(prep["x"].numpy()[:, 0::2], y_start, pairs=pairs)
                t_start = prep["t"] if pairs is None else prep["t"][pairs[0]]
                y_grid = on_grid(t_start.numpy(), y_start)
                pg, bins = periodogram_cycles(y_grid, self._n_time_units(n_feat))
                n = len(y_grid)
                if restart > 0:       # jitter by up to half a frequency bin
                    pg = (bins + rng.uniform(-0.5, 0.5, len(bins))) * (n - 1) / n
                cycles[:len(pg)] = pg
                time_units = len(pg)
                if n_feat > 0:        # these units start with (almost) time alone: at many
                    #                   cycles even a small feature share scrambles the phase
                    P[:time_units] = MINUTE
                    P[:time_units, -1] = 1.0
                    P /= P.sum(1, keepdims=True)
                    first.raw_p.copy_(pos.inverse(torch.tensor(P, dtype=DTYPE)))
            self.init_used_ = "periodogram" if use_pg else "spread"
            z = first.linear(prep["x"], prep.get("t"))
            span = (z.max(0).values - z.min(0).values).numpy()
            A = np.where(span > 0, 2 * math.pi * cycles / np.where(span > 0, span, 1.0), 1.0)
            first.raw_A.copy_(pos.inverse(torch.tensor(A, dtype=DTYPE)))
            # later layers: random positive weights with mean 1/width
            for layer in net.layers[1:]:
                Wl = rng.lognormal(0.0, 1.0, size=(layer.n_out, layer.n_in))
                Wl /= layer.n_in * math.exp(0.5)
                if time_units:        # pass each frequency on unmixed: unit i copies unit i
                    if time_units < layer.n_in:    # the other units mix among themselves
                        Wl[:, :time_units] = MINUTE
                    Wl[:time_units] = MINUTE
                    Wl[range(time_units), range(time_units)] = 1.0
                layer.raw_w.copy_(pos.inverse(torch.tensor(Wl, dtype=DTYPE)))
            for layer in net.layers:
                layer.b.zero_()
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
        out = {"exponents": [l.exponents().detach().numpy().copy() for l in net.layers],
               "amplitudes": net.layers[0].amplitudes().detach().numpy().copy()}
        if net.has_time:
            out["shifts"] = net.layers[0].shifts().detach().numpy().copy()
        return out

    # ------------------------------------------------------------ public API
    def fit(self, X, y, features=None, time=None, start=None):
        """Fit the model.

        X : array (n, p) or DataFrame. features : columns of X used as ordinary features
        (indices or names). time : the column of X holding the time index (index or name).
        features=None (the default) takes every column except time; features=[] takes none,
        for a model of the time index alone.
        start : optional natural parameters (layout of get_params) to start every restart
        from instead of the initialisation; their scaling entries are ignored.
        """
        self._start = start
        xf, t = self._split(X, features, time)
        if (xf is None or xf.shape[1] == 0) and t is None:
            raise ValueError("no inputs: give features and/or a time column")
        self.features_, self.time_ = features, time
        self._set_scaling(xf, t)
        return self._fit_with_level(lambda i: self._encode(None if xf is None else xf[i],
                                                           None if t is None else t[i]), t, y)

    def _set_scaling(self, xf, t):
        self.x_min_ = self.x_max_ = None
        if xf is not None and xf.shape[1] > 0:
            self.x_min_, self.x_max_ = xf.min(0), xf.max(0)
        self.t_min_ = self.t_range_ = None
        if t is not None:
            self.t_min_ = float(np.min(t))
            self.t_range_ = float(np.max(t) - np.min(t)) or 1.0

    def predict(self, X):
        xf, t = self._split(X, self.features_, self.time_)
        return self._add_level(t, self._predict_prepared(self._encode(xf, t)))

    def refit_head(self, X, y):
        """Re-solve c_0, a, e by ridge least squares on (X, y), hidden parameters unchanged."""
        xf, t = self._split(X, self.features_, self.time_)
        return self._refit_head_prepared(self._encode(xf, t), self._less_level(t, y))

    def hidden_values(self, X=None):
        """Hidden-layer outputs (list of arrays) on X, or on the training data."""
        prep = self._prep_train if X is None else self._encode(*self._split(X, self.features_, self.time_))
        with torch.no_grad():
            return [h.numpy() for h in self.net_.hidden_values(prep)]

    def phases(self, X=None):
        return self.hidden_values(X)[-1]

    # ------------------------------------------------------------ natural parameters
    def get_params(self):
        """Natural parameter values as plain arrays (see README for the layout)."""
        first, out_layers = self.net_.layers[0], []
        L0 = {"p": first.mixing(), "A": first.amplitudes(), "d": first.exponents(), "b": first.b,
              "s": first.shifts()}
        out_layers.append({k: (None if v is None else v.detach().numpy().copy()) for k, v in L0.items()})
        for layer in self.net_.layers[1:]:
            out_layers.append({"w": layer.weights().detach().numpy().copy(),
                               "d": layer.exponents().detach().numpy().copy(),
                               "b": layer.b.detach().numpy().copy()})
        params = {"eps": self.eps,
                  "feat_lo": None if self.x_min_ is None else np.array(self.x_min_, dtype=float),
                  "feat_hi": None if self.x_max_ is None else np.array(self.x_max_, dtype=float),
                  "t_lo": self.t_min_,
                  "t_hi": None if self.t_min_ is None else self.t_min_ + self.t_range_,
                  "layers": out_layers}
        params.update(self._head_dict())
        params.update(self._level_params())
        return params

    def set_params(self, params, features=None, time=None):
        """Load natural parameter values (the layout of get_params). Builds the network if
        needed. Column specs default to features = 0..F-1 and time = F."""
        F = 0 if params.get("feat_lo") is None else len(params["feat_lo"])
        has_time = params.get("t_lo") is not None
        self.eps = params.get("eps", self.eps)
        if F:
            self.x_min_ = np.asarray(params["feat_lo"], dtype=float)
            self.x_max_ = np.asarray(params["feat_hi"], dtype=float)
        else:
            self.x_min_ = self.x_max_ = None
        if has_time:
            self.t_min_ = float(params["t_lo"])
            self.t_range_ = (float(params["t_hi"]) - self.t_min_) or 1.0   # as in fit
        else:
            self.t_min_ = self.t_range_ = None
        self.features_ = features if features is not None else (list(range(F)) if F else None)
        self.time_ = time if time is not None else (F if has_time else None)
        self.net_ = self._net_from_params(params, F, has_time)
        self._set_head(params)
        self._set_level(params)
        return self

    def _net_from_params(self, params, F, has_time):
        L = params["layers"]
        self.hidden = tuple(len(l["d"]) for l in L)
        if len(self.sharing) != len(self.hidden):
            self.sharing = None
            self._check_sharing()
        net = TwistNet(2 * F, has_time, self.hidden, self.sharing, self.positivity,
                       self.floor, self.counter)
        pos, T = self.positivity, (lambda v: torch.as_tensor(np.asarray(v, dtype=float), dtype=DTYPE))
        for i, lp in enumerate(L):
            for key in ("p", "A", "s", "w", "d"):
                if lp.get(key) is not None and not np.all(np.asarray(lp[key]) > 0):
                    raise ValueError(f"layer {i}: {key} must be positive")
            if i == 0 and not np.allclose(np.sum(lp["p"], 1), 1.0, rtol=0, atol=1e-10):
                raise ValueError("mixing weights p must sum to 1 in every unit")
        with torch.no_grad():
            for i, (layer, lp) in enumerate(zip(net.layers, L)):
                if i == 0:
                    layer.raw_p.copy_(pos.inverse(T(lp["p"])))
                    layer.raw_A.copy_(pos.inverse(T(lp["A"])))
                    if has_time:
                        layer.raw_s.copy_(pos.inverse(T(lp["s"])))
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
        out["units_on"] = np.hypot(out["a"], out["e"]) > 0
        out["init_used"] = getattr(self, "init_used_", None)
        if out["layers"][0]["s"] is not None:
            out["shifts_original_units"] = out["layers"][0]["s"] * self.t_range_
        out["diagnostics"] = getattr(self, "diagnostics_", None)
        return out
