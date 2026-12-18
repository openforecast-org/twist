# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal: one TWIST seasonal model for many series that share the time unit and the
periods. The design is in verification/global_plan.md ("Model" and "Implementation decisions").

For series i with level l_i and scale s_i,

    y_i(t) = l_i(t) + s_i * (c0_i + W_i(t) b_i),      b_i = alpha_i * b + delta_i,

W_i(t) the sines and cosines of the phases at the series' own clocks (shifts t0_i, warps and
multipliers shared). The heads minimise, given the phases,

    sum_i |z_i - c0_i - W_i b_i|^2 + lambda * sum_i |delta_i|^2 + ridge * (N |b|^2 + sum_i n_i alpha_i^2)

with z_i = (y_i - l_i) / s_i, by alternating least squares; the warps and shifts are trained on
the same loss divided by N, the heads solved again at every evaluation (variable projection)."""

import copy
import math
import warnings
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .layers import DTYPE, TWO_PI
from .level import smooth
from .search import choose_terms_pooled
from .ts import TAN_START_K, WARPS, SeasonalNet, build_multipliers, default_span, start_shifts

# the grid of lambda for GCV, even in log(lambda) = logit(w) for the weight w = lambda / (1 + lambda)
# of the penalty in (1 - w) loss + w penalty, with both ends: w = 0 (lambda = 0, a head for
# every series) and w = 1 (lambda = inf, delta = 0: one common head times alpha)
LAMBDAS = np.r_[0.0, 10.0 ** np.linspace(-3, 6, 19), np.inf]
LAMBDA_START = 1.0                            # lambda while the warps and shifts are trained
ALS_TOL, ALS_MOST = 1e-10, 100                # stop: relative drop of the loss, most sweeps


class GlobalSeasonalNet(SeasonalNet):
    """SeasonalNet with shifts t0 of every clock for every series (n_series x clocks); the
    warps and the multipliers are shared. prep["series"] holds the series of every row."""

    def __init__(self, periods, multipliers, n_series, warp="power"):
        super().__init__(periods, multipliers, "period", warp)
        self.phi = nn.Parameter(torch.zeros(n_series, len(periods), dtype=DTYPE))

    def hidden_values(self, prep):
        u = torch.remainder(prep["t"][:, None] + self.t0()[prep["series"]], self.m) / self.m
        c = self._warp(u, self.exponents())
        return [c, TWO_PI * c @ self.N.T]

    def phase_steps(self, prep, create_graph=False):
        return None                    # the rows of different series are not one sequence


def moments(W, z, series, n_series):
    """Per series: G = X'X, h = X'z, z'z and the count, X = [1, W]."""
    X = torch.cat([torch.ones(len(W), 1, dtype=DTYPE), W], dim=1)
    p = X.shape[1]
    G = torch.zeros(n_series, p, p, dtype=DTYPE).index_add_(0, series, X[:, :, None] * X[:, None, :])
    h = torch.zeros(n_series, p, dtype=DTYPE).index_add_(0, series, X * z[:, None])
    zz = torch.zeros(n_series, dtype=DTYPE).index_add_(0, series, z * z)
    return G, h, zz, G[:, 0, 0].clone()


def _penalty(lam, delta):
    return 0.0 if math.isinf(lam) else lam * (delta ** 2).sum()


def solve_heads(G, h, zz, n, lam, ridge, alpha):
    """Heads given the phases by alternating least squares from alpha: (b, c0, delta) given
    alpha (one linear ridge problem, solved through its Schur complement for b), then
    (c0, alpha, delta) per series given b and the scale shared by alpha and b balanced, until the loss drops by less than ALS_TOL of itself."""
    S, p, _ = G.shape
    q, N = p - 1, n.sum()
    eye = torch.eye(q, dtype=DTYPE)
    pooled = math.isinf(lam)            # delta = 0: drop it from both halves of a sweep
    K = 1 if pooled else p              # (c0, delta) or c0 alone
    M = G[:, :K, :K] + torch.diag(torch.cat([torch.zeros(1, dtype=DTYPE),
                                             torch.full((K - 1,), lam, dtype=DTYPE)]))
    pen_b = torch.zeros(S, K + 1, dtype=DTYPE)
    pen_b[:, 1], pen_b[:, 2:] = ridge * n, lam
    before = math.inf
    for sweep in range(1, ALS_MOST + 1):
        C = alpha[:, None, None] * G[:, :K, 1:]                                  # (S, K, q)
        MC = torch.linalg.solve(M, C)
        Mh = torch.linalg.solve(M, h[:, :K, None])[..., 0]
        R = ((alpha ** 2)[:, None, None] * G[:, 1:, 1:] - C.transpose(1, 2) @ MC).sum(0) + ridge * N * eye
        r = (alpha[:, None] * h[:, 1:] - (C.transpose(1, 2) @ Mh[..., None])[..., 0]).sum(0)
        b = torch.linalg.solve(R, r)
        Q = torch.zeros(p, K + 1, dtype=DTYPE)                    # (c0, alpha, delta) -> head
        Q[0, 0], Q[1:, 1] = 1.0, b
        if not pooled:
            Q[1:, 2:] = eye
        v = torch.linalg.solve(Q.T @ G @ Q + torch.diag_embed(pen_b), h @ Q)
        c0, alpha = v[:, 0], v[:, 1]
        delta = torch.zeros(S, q, dtype=DTYPE) if pooled else v[:, 2:]
        # alpha_i b is unchanged by alpha * k, b / k: take the k with the least ridge penalty
        # (otherwise the sweeps creep along this almost flat direction)
        k = ((N * (b @ b)) / (n * alpha ** 2).sum().clamp(min=1e-300)) ** 0.25
        if torch.isfinite(k) and k > 0:
            alpha, b = alpha * k, b / k
        beta = torch.cat([c0[:, None], alpha[:, None] * b + delta], dim=1)
        rss = zz - 2 * (beta * h).sum(1) + (beta[:, None, :] @ G @ beta[..., None])[:, 0, 0]
        loss = rss.sum() + _penalty(lam, delta) + ridge * (N * (b @ b) + (n * alpha ** 2).sum())
        if before - loss <= ALS_TOL * abs(loss):
            break
        before = loss
    return {"c0": c0, "alpha": alpha, "delta": delta, "b": b, "sweeps": sweep,
            "penalty": _penalty(lam, delta) + ridge * (N * (b @ b) + (n * alpha ** 2).sum())}


def head_edf(G, alpha, lam, ridge):
    """Effective degrees of freedom of the linear head given the phases and alpha (the problem
    of (c0_i, delta_i, b) solved in the first half of a sweep): trace of its hat matrix, split
    into the share of every series' rows."""
    G = G.numpy()
    S, p, _ = G.shape
    q, N = p - 1, G[:, 0, 0].sum()
    K = 1 if math.isinf(lam) else p     # (c0, delta) per series, or c0 alone when delta = 0
    D = S * K + q
    A, own = np.zeros((D, D)), []
    for i in range(S):
        Ai = np.zeros((K + q, K + q))
        Ai[:K, :K], Ai[:K, K:] = G[i][:K, :K], alpha[i] * G[i][:K, 1:]
        Ai[K:, :K], Ai[K:, K:] = Ai[:K, K:].T, alpha[i] ** 2 * G[i][1:, 1:]
        idx = np.r_[np.arange(i * K, (i + 1) * K), np.arange(S * K, D)]
        A[np.ix_(idx, idx)] += Ai
        own.append((idx, Ai))
    penalty = np.r_[np.tile(np.r_[0.0, np.full(K - 1, lam)], S), np.full(q, ridge * N)]
    inverse = np.linalg.inv(A + np.diag(penalty))
    return np.array([np.sum(inverse[np.ix_(idx, idx)] * Ai) for idx, Ai in own])


class TwistGlobal(_TwistBase):
    """TWIST for many series at once: the warps, multipliers and a common head shared, the
    level, scale, clock shifts, amplitude and a ridge-penalised head deviation per series.

    Parameters
    ----------
    periods, harmonics, cross_terms, warp : as for TwistTS. harmonics='auto' grows the terms
        as TwistTS does, with the rolling-origin error pooled over the standardised series
        (twist/search.py, choose_terms_pooled); with no series long enough (three of the longest
        cycles before the first origin) one harmonic per clock is used, with a warning.
    level : 'lowess' (the default), 'supsmu' or None
        The level of every series, as in TwistTS (smoothed, fitted, smoothed once more and the
        heads solved again; flat in forecasts).
    span : float or None
        The smoother's window in time units; None: from the longest period and the series' own
        sampling, as in TwistTS.
    transform : None (the default) or 'log'
        'log' fits log y (every observed y must be positive) and forecasts exp of it, without
        a bias correction.
    Training parameters as for TwistTS (n_restarts, n_steps, screen_steps, n_finish, lbfgs,
    ridge, lr, optimizer, seed, ...); alias_penalty is not available.

    After fit: labels_ (the series), scale_, alpha_ (scaled to a mean square of 1), b_ (the
    common head), delta_, c0_, lambda_, level_ (one per series) and diagnostics_, which holds
    the restarts, the GCV curve, the per-series edf of the head and kappa = tr(I_g) / tr(I_i)
    (computed after the fit, not used in it).
    """

    def __init__(self, periods=(24,), harmonics="auto", cross_terms=(), warp="power",
                 level="lowess", span=None, transform=None, screen_steps=200, n_finish=2,
                 **train_kw):
        super().__init__(screen_steps=screen_steps, n_finish=n_finish, **train_kw)
        if self.alias_penalty:
            raise ValueError("alias_penalty is not available in TwistGlobal")
        if level not in (None, "lowess", "supsmu"):
            raise ValueError("level must be None, 'lowess' or 'supsmu'")
        if span is not None and not span > 0:
            raise ValueError("span must be positive")
        if transform not in (None, "log"):
            raise ValueError("transform must be None or 'log'")
        if warp not in WARPS:
            raise ValueError(f"warp must be one of {sorted(WARPS)}")
        self.level, self.span, self.transform, self.warp = level, span, transform, warp
        self.periods = [float(p) for p in periods]
        self.auto = isinstance(harmonics, str)
        if self.auto and harmonics != "auto":
            raise ValueError("harmonics must be whole numbers or 'auto'")
        if not self.auto and isinstance(harmonics, Integral) and harmonics < 1:
            raise ValueError("harmonics must be at least 1")
        self.multipliers, self.term_labels = build_multipliers(
            len(self.periods), 1 if self.auto else harmonics, cross_terms)
        self.fixed_terms = self.multipliers
        self.lambda_ = LAMBDA_START
        self._start_net = None

    # ------------------------------------------------------------ training (for _TwistBase)
    def _build(self, rng, prep, restart=0):
        if self._start_net is not None:
            return copy.deepcopy(self._start_net)
        net = GlobalSeasonalNet(self.periods, self.multipliers, self.n_series_, self.warp)
        net.set_t0(start_shifts(self.periods, self.n_restarts, self.seed, False, prep["t"].numpy())[restart])
        if self.warp == "tan":                 # as in TwistTS._build
            with torch.no_grad():
                net.delta.fill_(math.log(TAN_START_K))
        return net

    def _heads(self, W, prep, lam, alpha=None):
        G, h, zz, n = moments(W, prep["y"], prep["series"], self.n_series_)
        if alpha is None:
            alpha = torch.ones(self.n_series_, dtype=DTYPE)
        return solve_heads(G, h, zz, n, lam, self.ridge, alpha)

    def _objective(self, net, prep):
        """Pooled loss / N with the heads solved for the current phases. The heads are held
        fixed in the gradient: at the minimum over the heads their own gradient is zero."""
        g = net(prep)
        W = torch.cat([torch.sin(g), torch.cos(g)], dim=1)
        with torch.no_grad():
            heads = self._heads(W.detach(), prep, self.lambda_, getattr(net, "alpha_warm", None))
        net.alpha_warm = heads["alpha"]
        self.sweeps_ = max(getattr(self, "sweeps_", 0), heads["sweeps"])
        fitted = self._fitted(W, prep["series"], heads)
        N = len(fitted)
        sse = ((prep["y"] - fitted) ** 2).sum()
        obj = (sse + heads["penalty"]) / N
        if self.lambda_exponent > 0:
            obj = obj + self.lambda_exponent * (net.log_exponents_all() ** 2).sum()
        return obj, sse / N, self._pack(heads)

    @staticmethod
    def _fitted(W, series, heads):
        B = heads["alpha"][:, None] * heads["b"] + heads["delta"]
        return heads["c0"][series] + (W * B[series]).sum(1)

    @staticmethod
    def _pack(heads):
        return torch.cat([heads["c0"], heads["alpha"], heads["delta"].ravel(), heads["b"]])

    def _set_coef_from_std(self, c):
        """The heads, alpha scaled to a mean square of 1 and a positive mean (b the other way)."""
        S = self.n_series_
        c = c.detach().numpy()
        q = (len(c) - 2 * S) // (S + 1)
        c0, alpha, delta, b = c[:S], c[S:2 * S], c[2 * S:2 * S + S * q].reshape(S, q), c[2 * S + S * q:]
        k = math.sqrt(np.mean(alpha ** 2)) or 1.0
        k = -k if alpha.mean() < 0 else k
        self.c0_, self.alpha_, self.delta_, self.b_ = c0.copy(), alpha / k, delta.copy(), b * k
        self.coef_ = torch.as_tensor(c)

    def _restart_summary(self, net):
        return {"exponents": net.exponents().detach().numpy().copy(),
                "t0": net.t0().detach().numpy().copy()}

    def _set_terms(self, multipliers):
        self.multipliers = multipliers
        self.term_labels = [{c: n for c, n in enumerate(row) if n} for row in multipliers]

    # ------------------------------------------------------------ public API
    def fit(self, t, y, series):
        """Long form: t (time, the units of the periods), y and series (a label per row).
        Rows with missing y (NaN) are dropped; series may differ in length, start and gaps."""
        t, y = (np.asarray(v, dtype=float).ravel() for v in (t, y))
        series = np.asarray(series).ravel()
        if not len(t) == len(y) == len(series):
            raise ValueError("t, y and series must have the same length")
        seen = np.isfinite(y)
        t, y, series = t[seen], y[seen], series[seen]
        if not np.all(np.isfinite(t)):
            raise ValueError("t must be finite")
        if self.transform == "log":
            if np.any(y <= 0):
                raise ValueError("transform='log' needs positive y")
            y = np.log(y)
        if len(y) == 0:
            raise ValueError("no observed values")
        self.labels_, s = np.unique(series, return_inverse=True)
        s = s.ravel()
        self.n_series_ = S = len(self.labels_)
        if np.bincount(s, minlength=S).min() < 3:
            raise ValueError("every series needs at least three observed values")
        rows = [np.flatnonzero(s == i) for i in range(S)]

        level = np.zeros(len(y))
        for r in rows:
            level[r] = self._smooth(t[r], y[r])[2]
        self.scale_ = np.array([np.std(y[r] - level[r]) or 1.0 for r in rows])
        record = None
        if self.auto:
            terms, record = choose_terms_pooled(
                self, [(t[r], y[r], sd) for r, sd in zip(rows, self.scale_)],
                lambda tt, zz: self._smooth(tt, zz)[2])
            if record["mse"] is None:
                warnings.warn("harmonics='auto' needs a series with more than three of the longest "
                              "cycles: one harmonic per cycle is used", stacklevel=2)
            self._set_terms(terms)

        prep = {"t": torch.tensor(t, dtype=DTYPE), "series": torch.as_tensor(s),
                "y": torch.tensor((y - level) / self.scale_[s], dtype=DTYPE)}
        self.y_mean_, self.y_sd_, self._prep_train = 0.0, 1.0, prep
        self.lambda_, self._start_net, self.sweeps_ = LAMBDA_START, None, 0
        self._fit_prepared(prep)
        diag = self.diagnostics_

        gcv, gcv_edf = self._gcv(prep)                  # lambda given the trained phases
        self.lambda_ = float(LAMBDAS[int(np.argmin(gcv))])
        if self.lambda_ != LAMBDA_START:                # polish the phases at this lambda
            kept = self.n_restarts, self.n_steps, self.runs_, self.best_restart_
            self._start_net = self.net_
            try:
                self.n_restarts, self.n_steps = 1, 0
                self._fit_prepared(prep)
            finally:
                self.n_restarts, self.n_steps = kept[:2]
                self._start_net = None
            diag["lbfgs_gain_after_lambda"] = self.diagnostics_["lbfgs_gain"]
            diag["objective_standardised"] = self.diagnostics_["objective_standardised"]
            self.runs_, self.best_restart_ = kept[2:]

        # the level once more, from y less the fit, and the heads solved again
        W = self._waves(prep)
        z_fit = (self._fitted(W, prep["series"], self._heads(W, prep, self.lambda_, self._alpha())).numpy())
        self.level_ = [] if self.level is not None else None
        for i, r in enumerate(rows):
            if self.level is not None:
                times, values, level[r] = self._smooth(t[r], y[r] - self.scale_[i] * z_fit[r])
                self.level_.append({"method": self.level, "t": times, "values": values})
        prep["y"] = torch.tensor((y - level) / self.scale_[s], dtype=DTYPE)
        heads = self._heads(W, prep, self.lambda_, self._alpha())
        self._set_coef_from_std(self._pack(heads))
        rest = prep["y"] - self._fitted(W, prep["series"], heads)

        G = moments(W, prep["y"], prep["series"], S)[0]
        info = np.array([float(torch.trace(G[i, 1:, 1:])) for i in range(S)])
        edf = head_edf(G, heads["alpha"].numpy(), self.lambda_, self.ridge)
        weight = 1.0 if math.isinf(self.lambda_) else self.lambda_ / (1 + self.lambda_)
        diag.update({"mse": float(torch.mean(rest ** 2)), "lambda": self.lambda_, "weight": weight,
                     "lambdas": LAMBDAS.copy(), "gcv": gcv, "edf_gcv": gcv_edf,
                     "edf": edf, "kappa": np.sum(self.alpha_ ** 2 * info) / info,
                     "als_sweeps_most": self.sweeps_, "search": record})
        self.diagnostics_ = diag
        return self

    def _alpha(self):
        return torch.as_tensor(self.coef_[self.n_series_:2 * self.n_series_].clone())

    def _waves(self, prep):
        with torch.no_grad():
            g = self.net_(prep)
            return torch.cat([torch.sin(g), torch.cos(g)], dim=1)

    def _smooth(self, t, z):
        """(times, level at the times, level at t) of one series; zeros without a level."""
        if self.level is None:
            return None, None, np.zeros(len(z))
        span = default_span(self.level, self.periods, t) if self.span is None else self.span
        times, values = smooth(self.level, t, z, span)
        return times, values, np.interp(t, times, values)

    def _gcv(self, prep):
        """GCV(lambda) = N RSS / (N - edf)^2 over LAMBDAS, the heads solved given the phases;
        edf of the head (head_edf) plus one per alpha less one (alpha and b share a scale).
        Returns (GCV values, edf values)."""
        W = self._waves(prep)
        G, h, zz, n = moments(W, prep["y"], prep["series"], self.n_series_)
        N, values, edfs = len(W), [], []
        for lam in LAMBDAS:
            heads = solve_heads(G, h, zz, n, float(lam), self.ridge, self._alpha())
            rss = float(((prep["y"] - self._fitted(W, prep["series"], heads)) ** 2).sum())
            edf = head_edf(G, heads["alpha"].numpy(), float(lam), self.ridge).sum() + self.n_series_ - 1
            values.append(N * rss / (N - edf) ** 2 if N > edf else math.inf)
            edfs.append(edf)
        return np.array(values), np.array(edfs)

    def _index(self, series):
        where = {label: i for i, label in enumerate(self.labels_.tolist())}
        unknown = [v for v in set(series.tolist()) if v not in where]
        if unknown:
            raise ValueError(f"series not seen in fit: {sorted(map(str, unknown))[:5]}")
        return np.array([where[v] for v in series.tolist()], dtype=int)

    def predict(self, t, series):
        """Forecasts (or fitted values) at the times t of the given series."""
        if not hasattr(self, "net_"):
            raise ValueError("fit the model first")
        t = np.asarray(t, dtype=float).ravel()
        series = np.asarray(series).ravel()
        if len(t) != len(series):
            raise ValueError("t and series must have the same length")
        s = self._index(series)
        prep = {"t": torch.tensor(t, dtype=DTYPE), "series": torch.as_tensor(s)}
        W = self._waves(prep).numpy()
        z = self.c0_[s] + np.sum(W * (self.alpha_[:, None] * self.b_ + self.delta_)[s], axis=1)
        out = self.scale_[s] * z
        if self.level_ is not None:
            for i in np.unique(s):
                at = s == i
                out[at] += np.interp(t[at], self.level_[i]["t"], self.level_[i]["values"])
        return np.exp(out) if self.transform == "log" else out

    def get_params(self):
        """Natural parameters: shared (warp, m, N, d or k, b, lambda) and per series, in the
        order of labels_ (t0, c0, alpha, delta, scale, level)."""
        net = self.net_
        return {"warp": net.warp, "m": net.m.numpy().copy(), "N": net.N.numpy().astype(int),
                ("k" if net.warp == "tan" else "d"): net.exponents().detach().numpy().copy(),
                "b": self.b_.copy(), "lambda": self.lambda_, "labels": self.labels_.copy(),
                "t0": net.t0().detach().numpy().copy(), "c0": self.c0_.copy(),
                "alpha": self.alpha_.copy(), "delta": self.delta_.copy(),
                "scale": self.scale_.copy(), "level": self.level_, "transform": self.transform}
