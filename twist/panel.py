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
the same loss divided by N, the heads solved again at every evaluation (variable projection),
from starts and a grid of the shifts per series (TwistGlobal._starts, _grid_shifts)."""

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
from .search import STARTS, choose_terms_pooled
from .ts import TAN_START_K, WARPS, SeasonalNet, build_multipliers, default_span, start_shifts

# the grid of lambda for GCV, even in log(lambda) = logit(w) for the weight w = lambda / (1 + lambda)
# of the penalty in (1 - w) loss + w penalty, with both ends: w = 0 (lambda = 0, a head for
# every series) and w = 1 (lambda = inf, delta = 0: one common head times alpha)
LAMBDAS = np.r_[0.0, 10.0 ** np.linspace(-3, 6, 19), np.inf]
LAMBDA_START = 1.0                            # lambda while the warps and shifts are trained
ALS_TOL, ALS_MOST = 1e-10, 100                # stop: relative drop of the loss, most sweeps
SHIFT_GRID, SHIFT_ROUNDS = 48, 3              # grid of the shifts per period, most rounds
SCREEN_ITER = 20                              # L-BFGS iterations of every start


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


def _finite(value):
    return value if np.isfinite(value) else math.inf


def _penalty(lam, delta):
    return 0.0 if math.isinf(lam) else lam * (delta ** 2).sum()


def solve_heads(G, h, zz, n, lam, ridge, alpha):
    """Heads given the phases by alternating least squares from alpha: (b, c0, delta) given
    alpha (one linear ridge problem, solved through its Schur complement for b), then
    (c0, alpha, delta) per series given b and the scale shared by alpha and b balanced, until
    the loss drops by less than ALS_TOL of itself."""
    S, p, _ = G.shape
    q, N = p - 1, n.sum()
    eye = torch.eye(q, dtype=DTYPE)
    pooled = math.isinf(lam)            # delta = 0: drop it from both halves of a sweep
    K = 1 if pooled else p              # (c0, delta) or c0 alone
    M = G[:, :K, :K] + torch.diag(torch.cat([torch.zeros(1, dtype=DTYPE),
                                             torch.full((K - 1,), lam, dtype=DTYPE)]))
    before = math.inf
    for sweep in range(1, ALS_MOST + 1):
        C = alpha[:, None, None] * G[:, :K, 1:]                                  # (S, K, q)
        MC = torch.linalg.solve(M, C)
        Mh = torch.linalg.solve(M, h[:, :K, None])[..., 0]
        R = ((alpha ** 2)[:, None, None] * G[:, 1:, 1:] - C.transpose(1, 2) @ MC).sum(0) + ridge * N * eye
        r = (alpha[:, None] * h[:, 1:] - (C.transpose(1, 2) @ Mh[..., None])[..., 0]).sum(0)
        b = torch.linalg.solve(R, r)
        c0, alpha, delta = heads_given_b(G, h, n, lam, ridge, b)
        # alpha_i b is unchanged by alpha * k, b / k: take the k with the least ridge penalty
        # (otherwise the sweeps creep along this almost flat direction)
        k = ((N * (b @ b)) / (n * alpha ** 2).sum().clamp(min=1e-300)) ** 0.25
        if torch.isfinite(k) and k > 0:
            alpha, b = alpha * k, b / k
        loss = (series_rss(G, h, zz, c0, alpha, delta, b).sum() + _penalty(lam, delta)
                + ridge * (N * (b @ b) + (n * alpha ** 2).sum()))
        if before - loss <= ALS_TOL * abs(loss):
            break
        before = loss
    return {"c0": c0, "alpha": alpha, "delta": delta, "b": b, "sweeps": sweep,
            "penalty": _penalty(lam, delta) + ridge * (N * (b @ b) + (n * alpha ** 2).sum())}


def heads_given_b(G, h, n, lam, ridge, b):
    """(c0, alpha, delta) of every series given the common head b (the second half of a sweep
    of solve_heads): per series a ridge problem in (c0, alpha, delta), delta dropped when lambda
    is infinite."""
    S, p, _ = G.shape
    q = p - 1
    pooled = math.isinf(lam)
    K = 1 if pooled else p
    pen = torch.zeros(S, K + 1, dtype=DTYPE)
    pen[:, 1], pen[:, 2:] = ridge * n, lam
    Q = torch.zeros(p, K + 1, dtype=DTYPE)                        # (c0, alpha, delta) -> head
    Q[0, 0], Q[1:, 1] = 1.0, b
    if not pooled:
        Q[1:, 2:] = torch.eye(q, dtype=DTYPE)
    v = torch.linalg.solve(Q.T @ G @ Q + torch.diag_embed(pen), h @ Q)
    delta = torch.zeros(S, q, dtype=DTYPE) if pooled else v[:, 2:]
    return v[:, 0], v[:, 1], delta


def series_rss(G, h, zz, c0, alpha, delta, b):
    """Residual sum of squares of every series from its moments."""
    beta = torch.cat([c0[:, None], alpha[:, None] * b + delta], dim=1)
    return zz - 2 * (beta * h).sum(1) + (beta[:, None, :] @ G @ beta[..., None])[:, 0, 0]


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
    Training parameters: ridge, lbfgs, lbfgs_iter, n_finish, fix_exponents, lambda_exponent,
    seed. There are no restarts of Adam: the series are aligned by their first harmonics, STARTS
    common shifts are tried (the shifts of every series set by a grid over the period against
    the common head, then SCREEN_ITER iterations of L-BFGS), and the best n_finish are trained
    by L-BFGS and the grid of the shifts in turn until the grid moves no series (at most
    SHIFT_ROUNDS trainings); docs/details.md, "Global model". n_restarts, n_steps, screen_steps,
    lr and optimizer are not used (n_steps Adam steps replace L-BFGS when lbfgs=False).
    alias_penalty is not available.

    After fit: labels_ (the series), scale_, alpha_ (scaled to a mean square of 1), b_ (the
    common head), delta_, c0_, lambda_, level_ (one per series) and diagnostics_, which holds
    the training run, the series moved by each grid ("shift_moves"), the GCV curve, the
    per-series edf of the head and kappa = tr(I_g) / tr(I_i) (computed after the fit, not used
    in it).
    """

    def __init__(self, periods=(24,), harmonics="auto", cross_terms=(), warp="power",
                 level="lowess", span=None, transform=None, **train_kw):
        super().__init__(**train_kw)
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
        return copy.deepcopy(self._start_net)          # every training run starts from _start

    def _starts(self, t, z, rows):
        """The networks to train from (verification/global_plan.md, "Changes after results"):
        every series aligned by the phase of its own first harmonic of each clock (least
        squares on [1, sin, cos]), which puts the first harmonics of all series in phase with a
        positive amplitude; then one network for each of STARTS common shifts spread over the
        cycles (as the starts of TwistTS), the warps at d = 1 (k = 1/2 for "tan")."""
        m, C = np.array(self.periods), len(self.periods)
        rel = np.zeros((self.n_series_, C))
        for i, r in enumerate(rows):
            g = TWO_PI * t[r, None] / m
            X = np.column_stack([np.ones(len(r)), np.sin(g), np.cos(g)])
            coef = np.linalg.lstsq(X, z[r], rcond=None)[0]
            rel[i] = np.arctan2(coef[1 + C:], coef[1:1 + C]) * m / TWO_PI
        nets = []
        for c in start_shifts(self.periods, STARTS, self.seed, False, t):
            net = GlobalSeasonalNet(self.periods, self.multipliers, self.n_series_, self.warp)
            net.set_t0(rel + c)
            if self.warp == "tan":             # as TwistTS._build
                with torch.no_grad():
                    net.delta.fill_(math.log(TAN_START_K))
            nets.append(net)
        return nets

    def _grid_shifts(self, net, prep, common=False):
        """Every series' shift of each clock (one clock at a time) on SHIFT_GRID points evenly
        over the period, the shared shape (warps, multipliers, common head b) held and the
        series' own head (c0, alpha, delta) solved at each point; common=True: (c0, alpha) only,
        delta = 0, so that the series is placed against the common head alone (the start, before
        any training). A series moves to the best point only if it lowers its penalised loss and
        lies more than one grid step from where it is (nearer, the training refines it anyway).
        Returns the number of moves."""
        S, lam = self.n_series_, self.lambda_
        moved, lam_grid = 0, math.inf if common else lam
        with torch.no_grad():
            g = net(prep)
            W = torch.cat([torch.sin(g), torch.cos(g)], dim=1)
            b = self._heads(W, prep, lam, getattr(net, "alpha_warm", None))["b"]
            grid = torch.arange(SHIFT_GRID, dtype=DTYPE) / SHIFT_GRID
            for c in range(len(self.periods)):
                now = net.phi[:, c].clone()
                loss = torch.empty(S, SHIFT_GRID + 1, dtype=DTYPE)
                for k, v in enumerate([now] + [v.expand(S) for v in grid]):
                    net.phi[:, c] = v
                    g = net(prep)
                    G, h, zz, n = moments(torch.cat([torch.sin(g), torch.cos(g)], dim=1),
                                          prep["y"], prep["series"], S)
                    c0, alpha, delta = heads_given_b(G, h, n, lam_grid, self.ridge, b)
                    pen = 0.0 if math.isinf(lam_grid) else lam_grid * (delta ** 2).sum(1)
                    loss[:, k] = (series_rss(G, h, zz, c0, alpha, delta, b) + pen
                                  + self.ridge * n * alpha ** 2)
                best = torch.argmin(loss[:, 1:], dim=1)
                far = torch.remainder(grid[best] - now + 0.5, 1.0) - 0.5
                move = (loss[torch.arange(S), best + 1] < loss[:, 0]) & (far.abs() > 1.0 / SHIFT_GRID)
                net.phi[:, c] = torch.where(move, grid[best], now)
                moved += int(move.sum())
        return moved

    def _rounds(self, prep):
        """The shifts by grid and training in turn, until the grid moves no series (the first
        training always runs; at most SHIFT_ROUNDS). Returns the moves of every grid."""
        moves = []
        for k in range(SHIFT_ROUNDS):
            moves.append(self._grid_shifts(self._start_net, prep))
            if k and not moves[-1]:
                break
            self._train(prep)
        return moves

    def _train(self, prep, iterations=None):
        """L-BFGS (as TwistTS after its search) from _start_net, lbfgs_iter iterations unless
        given; n_steps Adam steps instead without L-BFGS."""
        kept = self.n_restarts, self.n_steps, self.lbfgs_iter
        try:
            self.n_restarts, self.n_steps = 1, 0 if self.lbfgs else self.n_steps
            self.lbfgs_iter = iterations or self.lbfgs_iter
            self._fit_prepared(prep)
        finally:
            self.n_restarts, self.n_steps, self.lbfgs_iter = kept
        self._start_net = self.net_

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
        self.lambda_, self.sweeps_ = LAMBDA_START, 0
        # every start: the grid of the shifts and SCREEN_ITER iterations of L-BFGS; the best
        # n_finish: the rounds of grid and training; the best of them is trained once more
        # (it is at its optimum: only for the bookkeeping of _fit_prepared)
        screened = []
        for net in self._starts(t, prep["y"].numpy(), rows):
            self._grid_shifts(net, prep, common=True)
            self._start_net = net
            self._train(prep, SCREEN_ITER)
            screened.append((_finite(self.diagnostics_["objective_standardised"]), self.net_))
        screened.sort(key=lambda v: v[0])
        finished = []
        for _, net in screened[:max(1, self.n_finish)]:
            self._start_net = net
            moves = self._rounds(prep)
            finished.append((_finite(self.diagnostics_["objective_standardised"]), self.net_, moves))
        best = min(finished, key=lambda v: v[0])
        _, self._start_net, moves = best
        moves = {"lambda_start": moves}
        if best is not finished[-1]:
            self._train(prep)
        diag = self.diagnostics_
        diag["starts"] = {"screened": [v[0] for v in screened], "finished": [v[0] for v in finished]}

        gcv, gcv_edf = self._gcv(prep)                  # lambda given the trained phases
        self.lambda_ = float(LAMBDAS[int(np.argmin(gcv))])
        if self.lambda_ != LAMBDA_START:                # the rounds again at this lambda
            moves["lambda"] = self._rounds(prep)
            diag["lbfgs_gain_after_lambda"] = self.diagnostics_["lbfgs_gain"]
            diag["objective_standardised"] = self.diagnostics_["objective_standardised"]
        self._start_net = None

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
                     "als_sweeps_most": self.sweeps_, "search": record, "shift_moves": moves})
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
