# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal: one TWIST seasonal model for many series that share the time unit and the
periods. The design is in verification/global_plan.md ("Model" and "Implementation decisions").

For series i with level l_i and scale s_i,

    y_i(t) = l_i(t) + s_i * (c0_i + W_i(t) (b + delta_i)),

W_i(t) the sines and cosines of the phases at the series' own clocks (shifts t0_i, warps and
multipliers shared). The heads minimise, given the phases,

    sum_i |z_i - c0_i - W_i (b + delta_i)|^2 + lambda * sum_i |delta_i|^2 + ridge * N |b|^2

with z_i = (y_i - l_i) / s_i, one linear ridge problem solved in closed form; the warps and shifts are trained on
the same loss divided by N, the heads solved again at every evaluation (variable projection),
from starts and a grid of the shifts per series (TwistGlobal._starts, _grid_shifts).

With smoother='rw' (random walk) the same problem is solved on the changes of every series
between its observations one time step apart (never across series), as in TwistTS:
z_i are the changes of y_i over s_i, W_i(t) - W_i(t-1) take the place of W_i(t), c0_i is the
drift, and the ridge on b weighs every unit by its mean power in the changes
(twist.layers.wave_power). The forecasts start from the series' last observation and carry no
drift."""

import copy
import math
import warnings
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .layers import DTYPE, TWO_PI, wave_power
from .level import extend, fit_level, last_before, neighbours, resolve_level, smooth
from .search import STARTS, choose_terms_pooled
from .ts import TAN_START_K, WARPS, SeasonalNet, build_multipliers, default_span, start_shifts

# the grid of lambda for GCV, even in log(lambda) = logit(w) for the weight w = lambda / (1 + lambda)
# of the penalty in (1 - w) loss + w penalty, with both ends: w = 0 (lambda = 0, a head for
# every series) and w = 1 (lambda = inf, delta = 0: one common head b)
LAMBDAS = np.r_[0.0, 10.0 ** np.linspace(-3, 6, 19), np.inf]
LAMBDA_START = 1.0                            # lambda while the warps and shifts are trained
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


MOMENT_ROWS = 4096                            # rows per block of the products in moments


def moments(W, z, series, n_series):
    """Per series: G = X'X, h = X'z, z'z and the count, X = [1, W]."""
    X = torch.cat([torch.ones(len(W), 1, dtype=DTYPE), W], dim=1)
    p = X.shape[1]
    G = torch.zeros(n_series, p, p, dtype=DTYPE)
    for a in range(0, len(X), MOMENT_ROWS):        # by blocks of rows, added in the same order
        x = X[a:a + MOMENT_ROWS]
        G.index_add_(0, series[a:a + MOMENT_ROWS], x[:, :, None] * x[:, None, :])
    h = torch.zeros(n_series, p, dtype=DTYPE).index_add_(0, series, X * z[:, None])
    zz = torch.zeros(n_series, dtype=DTYPE).index_add_(0, series, z * z)
    return G, h, zz, G[:, 0, 0].clone()


def _finite(value):
    return value if np.isfinite(value) else math.inf


def _penalty(lam, delta):
    return 0.0 if math.isinf(lam) else lam * (delta ** 2).sum()


def solve_heads(G, h, zz, n, lam, ridge, power=None):
    """Heads given the phases: (b, c0_i, delta_i) of one linear ridge problem, solved in closed
    form through the Schur complement of the per-series blocks (c0_i, delta_i) for b; delta = 0
    and the blocks c0_i alone when lambda is infinite. power: weights of the ridge on the
    units of b (wave_power, with differences); None: 1."""
    S, p, _ = G.shape
    q, N = p - 1, n.sum()
    M = _blocks(G, lam)
    K = M.shape[1]                      # (c0, delta) per series, or c0 alone
    C = G[:, :K, 1:]                                                          # (S, K, q)
    MC = torch.linalg.solve(M, C)
    Mh = torch.linalg.solve(M, h[:, :K, None])[..., 0]
    eye = torch.eye(q, dtype=DTYPE) if power is None else torch.diag(power)
    R = (G[:, 1:, 1:] - C.transpose(1, 2) @ MC).sum(0) + ridge * N * eye
    r = (h[:, 1:] - (C.transpose(1, 2) @ Mh[..., None])[..., 0]).sum(0)
    b = torch.linalg.solve(R, r)
    c0, delta = heads_given_b(G, h, lam, b)
    return {"c0": c0, "delta": delta, "b": b,
            "penalty": _penalty(lam, delta) + ridge * N * (b @ b if power is None else power @ b ** 2)}


def _blocks(G, lam):
    """The per-series blocks of the normal equations in (c0_i, delta_i), or c0_i alone when
    lambda is infinite (delta = 0)."""
    K = 1 if math.isinf(lam) else G.shape[1]
    return G[:, :K, :K] + torch.diag(torch.cat([torch.zeros(1, dtype=DTYPE),
                                                torch.full((K - 1,), lam, dtype=DTYPE)]))


def heads_given_b(G, h, lam, b):
    """(c0, delta) of every series given the common head b: per series a ridge problem in
    (c0, delta) on z less W b, delta = 0 when lambda is infinite."""
    S, p, _ = G.shape
    M = _blocks(G, lam)
    K = M.shape[1]
    v = torch.linalg.solve(M, (h[:, :K] - G[:, :K, 1:] @ b)[..., None])[..., 0]
    delta = v[:, 1:] if K > 1 else torch.zeros(S, p - 1, dtype=DTYPE)
    return v[:, 0], delta


def series_rss(G, h, zz, c0, delta, b):
    """Residual sum of squares of every series from its moments."""
    beta = torch.cat([c0[:, None], b + delta], dim=1)
    return zz - 2 * (beta * h).sum(1) + (beta[:, None, :] @ G @ beta[..., None])[:, 0, 0]


def head_edf(G, lam, ridge, power=None):
    """Effective degrees of freedom of the head given the phases (the linear problem in
    (c0_i, delta_i, b)): trace of its hat matrix, split into the share of every series' rows.
    power: as in solve_heads."""
    G = G.numpy()
    S, p, _ = G.shape
    q, N = p - 1, G[:, 0, 0].sum()
    K = 1 if math.isinf(lam) else p     # (c0, delta) per series, or c0 alone when delta = 0
    D = S * K + q
    A, own = np.zeros((D, D)), []
    for i in range(S):
        Ai = np.zeros((K + q, K + q))
        Ai[:K, :K], Ai[:K, K:] = G[i][:K, :K], G[i][:K, 1:]
        Ai[K:, :K], Ai[K:, K:] = Ai[:K, K:].T, G[i][1:, 1:]
        idx = np.r_[np.arange(i * K, (i + 1) * K), np.arange(S * K, D)]
        A[np.ix_(idx, idx)] += Ai
        own.append((idx, Ai))
    penalty = np.r_[np.tile(np.r_[0.0, np.full(K - 1, lam)], S),
                    np.full(q, ridge * N) if power is None else ridge * N * power.numpy()]
    inverse = np.linalg.inv(A + np.diag(penalty))
    return np.array([np.sum(inverse[np.ix_(idx, idx)] * Ai) for idx, Ai in own])


class TwistGlobal(_TwistBase):
    """TWIST for many series at once: the warps, multipliers and a common head shared, the
    level, scale, clock shifts and a ridge-penalised head deviation per series.

    Parameters
    ----------
    periods, harmonics, cross_terms, warp : as for TwistTS. harmonics='auto' grows the terms
        as TwistTS does, with the rolling-origin error pooled over the standardised series
        (twist/search.py, choose_terms_pooled); with no series long enough (three of the longest
        cycles before the first origin) one harmonic per clock is used, with a warning.
    smoother : 'theta' (the default), 'drift', 'local', 'whittaker', 'lowess', 'supsmu', 'ma', 'rw' or None
        How the non-seasonal component (the level or trend, as in STL) is estimated and
        extrapolated: y = level + network. y is smoothed, the network is fitted to the rest, y
        less the network is smoothed, and the head is solved once more (no training), for every
        series on its own. Values:

        * 'theta' (default): Whittaker level; forecasts with half the GLS drift (Hyndman &
          Billah 2003).
        * 'drift': the same level; forecasts with the full GLS drift.
        * 'local': Harvey's local linear trend; forecasts with the smoothed last slope.
        * 'whittaker': flat; the smoother of the local level model, lambda by REML.
        * 'lowess': the lowess of the greybox package.
        * 'supsmu': the super smoother of the greybox package.
        * 'ma': centred moving average of one period (2 x m for even m).
        * 'rw': random walk, the level is the last observation: the changes of every series
          (between its own observations one time step apart) are fitted by the changes of the
          network plus a drift, as in TwistTS; the forecasts carry no drift.
        * None: no level.

        level_[i]["lambda"] is the last lambda of the Whittaker smoothers, level_[i]["slope"] the
        slope (per unit of t) of the forecasts; the internal (method, trend) pair is
        twist.level.SMOOTHERS. See docs/details.md.
    span : float or None
        The smoother's window in time units; None: from the longest period and the series' own
        sampling, as in TwistTS. Not used by whittaker.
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

    After fit: labels_ (the series), scale_, b_ (the common head), delta_, c0_, lambda_, level_ (one per series) and diagnostics_, which holds
    the training run, the series moved by each grid ("shift_moves"), the GCV curve, the
    per-series edf of the head and kappa = tr(I_g) / tr(I_i) (computed after the fit, not used
    in it).
    """

    def __init__(self, periods=(24,), harmonics="auto", cross_terms=(), warp="power",
                 smoother="theta", span=None, transform=None, **train_kw):
        super().__init__(**train_kw)
        if self.alias_penalty:
            raise ValueError("alias_penalty is not available in TwistGlobal")
        self._method, self.trend = resolve_level(smoother)
        if span is not None and not span > 0:
            raise ValueError("span must be positive")
        if transform not in (None, "log"):
            raise ValueError("transform must be None or 'log'")
        if warp not in WARPS:
            raise ValueError(f"warp must be one of {sorted(WARPS)}")
        self.smoother, self.span, self.transform, self.warp = smoother, span, transform, warp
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

    def _starts(self, t, z, rows, pairs=None):
        """The networks to train from (verification/global_plan.md, "Changes after results"):
        every series aligned by the phase of its own first harmonic of each clock (least
        squares on [1, sin, cos]), which puts the first harmonics of all series in phase with a
        positive amplitude; then one network for each of STARTS common shifts spread over the
        cycles (as the starts of TwistTS), the warps at d = 1 (k = 1/2 for "tan").
        With pairs (smoother='rw'), z and rows are those of the changes, and so are the sines and
        cosines."""
        m, C = np.array(self.periods), len(self.periods)
        rel = np.zeros((self.n_series_, C))
        for i, r in enumerate(rows):
            if pairs is None:
                g = TWO_PI * t[r, None] / m
                X = np.column_stack([np.ones(len(r)), np.sin(g), np.cos(g)])
            else:
                g, before = (TWO_PI * t[p[r], None] / m for p in pairs)
                X = np.column_stack([np.ones(len(r)), np.sin(g) - np.sin(before), np.cos(g) - np.cos(before)])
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
        series' own head (c0, delta) solved at each point; common=True: c0 only, delta = 0, so that the series is placed against the common head alone (the start, before
        any training). A series moves to the best point only if it lowers its penalised loss and
        lies more than one grid step from where it is (nearer, the training refines it anyway).
        Returns the number of moves."""
        S, lam = self.n_series_, self.lambda_
        moved, lam_grid = 0, math.inf if common else lam
        with torch.no_grad():
            g = net(prep)
            W = torch.cat([torch.sin(g), torch.cos(g)], dim=1)
            b = self._heads(W, prep, lam)["b"]
            grid = torch.arange(SHIFT_GRID, dtype=DTYPE) / SHIFT_GRID
            for c in range(len(self.periods)):
                now = net.phi[:, c].clone()
                loss = torch.empty(S, SHIFT_GRID + 1, dtype=DTYPE)
                for k, v in enumerate([now] + [v.expand(S) for v in grid]):
                    net.phi[:, c] = v
                    g = net(prep)
                    D, rows, _ = self._changes(torch.cat([torch.sin(g), torch.cos(g)], dim=1), prep)
                    G, h, zz, n = moments(D, prep["y"], rows, S)
                    c0, delta = heads_given_b(G, h, lam_grid, b)
                    pen = 0.0 if math.isinf(lam_grid) else lam_grid * (delta ** 2).sum(1)
                    loss[:, k] = series_rss(G, h, zz, c0, delta, b) + pen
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

    @staticmethod
    def _changes(W, prep):
        """(design, series of its rows, ridge weights of the units): W, prep["series"] and None;
        with smoother='rw' the changes of W over prep["pairs"], the series of their rows and
        wave_power of the changes."""
        if "pairs" not in prep:
            return W, prep["series"], None
        now, before = prep["pairs"]
        D = W[now] - W[before]
        power = wave_power(torch.cat([torch.ones(len(D), 1, dtype=DTYPE), D], 1)).repeat(2)
        return D, prep["series"][now], power

    def _heads(self, W, prep, lam):
        D, rows, power = self._changes(W, prep)
        G, h, zz, n = moments(D, prep["y"], rows, self.n_series_)
        return solve_heads(G, h, zz, n, lam, self.ridge, power)

    def _objective(self, net, prep):
        """Pooled loss / N with the heads solved for the current phases. The heads are held
        fixed in the gradient: at the minimum over the heads their own gradient is zero."""
        g = net(prep)
        W = torch.cat([torch.sin(g), torch.cos(g)], dim=1)
        with torch.no_grad():
            heads = self._heads(W.detach(), prep, self.lambda_)
        D, rows, power = self._changes(W, prep)
        fitted = self._fitted(D, rows, heads)
        N = len(fitted)
        sse = ((prep["y"] - fitted) ** 2).sum()
        penalty = heads["penalty"]
        if power is not None:          # the ridge weights depend on the phases (as in ridge_head)
            penalty = _penalty(self.lambda_, heads["delta"]) + self.ridge * N * (power @ heads["b"] ** 2)
        obj = (sse + penalty) / N
        if self.lambda_exponent > 0:
            obj = obj + self.lambda_exponent * (net.log_exponents_all() ** 2).sum()
        return obj, sse / N, self._pack(heads)

    @staticmethod
    def _fitted(W, series, heads):
        B = heads["b"] + heads["delta"]
        return heads["c0"][series] + (W * B[series]).sum(1)

    @staticmethod
    def _pack(heads):
        return torch.cat([heads["c0"], heads["delta"].ravel(), heads["b"]])

    def _set_coef_from_std(self, c):
        """The heads (c0, delta, b) from their packed vector."""
        S = self.n_series_
        c = c.detach().numpy()
        q = (len(c) - S) // (S + 1)
        self.c0_, self.delta_ = c[:S].copy(), c[S:S + S * q].reshape(S, q).copy()
        self.b_ = c[S + S * q:].copy()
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
        Rows with missing y (NaN) are dropped; series may differ in length, start and gaps.
        With smoother='rw' every series needs three changes between observations one time step
        apart (its own median step)."""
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
        spread = self.scale_ = np.array([np.std(y[r] - level[r]) or 1.0 for r in rows])
        rw = self._method == "diff"
        if rw:          # the changes within every series: y(t) - y(t-1) = drift + g(t) - g(t-1)
            pairs = [[r[k] for k in neighbours(t[r])] for r in rows]
            now, before = (np.concatenate(v) for v in zip(*pairs))
            change, by = y[now] - y[before], s[now]
            if np.bincount(by, minlength=S).min() < 3:
                raise ValueError("smoother='rw' needs three changes between observations one time step "
                                 "apart in every series")
            self.scale_ = np.array([np.std(change[by == i]) or 1.0 for i in range(S)])
        record = None
        if self.auto:   # with 'rw' the search fits y without a level, as in TwistTS
            terms, record = choose_terms_pooled(
                self, [(t[r], y[r], sd) for r, sd in zip(rows, spread)],
                lambda tt, zz: self._smooth(tt, zz)[2:])
            if record["mse"] is None:
                warnings.warn("harmonics='auto' needs a series with more than three of the longest "
                              "cycles: one harmonic per cycle is used", stacklevel=2)
            self._set_terms(terms)

        prep = {"t": torch.tensor(t, dtype=DTYPE), "series": torch.as_tensor(s),
                "y": torch.tensor((y - level) / self.scale_[s], dtype=DTYPE)}
        if rw:
            prep["y"] = torch.tensor(change / self.scale_[by], dtype=DTYPE)
            prep["pairs"] = torch.as_tensor(now), torch.as_tensor(before)
        self.y_mean_, self.y_sd_, self._prep_train = 0.0, 1.0, prep
        self.lambda_ = LAMBDA_START
        # every start: the grid of the shifts and SCREEN_ITER iterations of L-BFGS; the best
        # n_finish: the rounds of grid and training; the best of them is trained once more
        # (it is at its optimum: only for the bookkeeping of _fit_prepared)
        screened = []
        if rw:
            starts = self._starts(t, prep["y"].numpy(), [np.flatnonzero(by == i) for i in range(S)], (now, before))
        else:
            starts = self._starts(t, prep["y"].numpy(), rows)
        for net in starts:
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

        W = self._waves(prep)
        if rw:          # the level: y less the network, the last observation in the forecasts
            heads = self._heads(W, prep, self.lambda_)
            g = np.sum(W.numpy() * (heads["b"] + heads["delta"]).numpy()[s], axis=1) * self.scale_[s]
            self.level_ = []
            for r in rows:
                order = r[np.argsort(t[r], kind="stable")]
                self.level_.append({"method": "diff", "t": t[order], "values": y[order] - g[order]})
        else:           # the level once more, from y less the fit, and the heads solved again
            z_fit = (self._fitted(W, prep["series"], self._heads(W, prep, self.lambda_)).numpy())
            self.level_ = [] if self._method is not None else None
            for i, r in enumerate(rows):
                if self._method is not None:
                    times, values, level[r], slope = self._smooth(t[r], y[r] - self.scale_[i] * z_fit[r])
                    self.level_.append({"method": self._method, "t": times, "values": values})
                    if self.trend is not None:
                        self.level_[-1].update(trend=self.trend, slope=slope)
            prep["y"] = torch.tensor((y - level) / self.scale_[s], dtype=DTYPE)
            heads = self._heads(W, prep, self.lambda_)
        D, by, power = self._changes(W, prep)
        rest = prep["y"] - self._fitted(D, by, heads)
        if rw:
            heads["c0"] = torch.zeros(S, dtype=DTYPE)                    # no drift: a flat level
        self._set_coef_from_std(self._pack(heads))

        G = moments(D, prep["y"], by, S)[0]
        info = np.array([float(torch.trace(G[i, 1:, 1:])) for i in range(S)])
        edf = head_edf(G, self.lambda_, self.ridge, power)
        weight = 1.0 if math.isinf(self.lambda_) else self.lambda_ / (1 + self.lambda_)
        diag.update({"mse": float(torch.mean(rest ** 2)), "lambda": self.lambda_, "weight": weight,
                     "lambdas": LAMBDAS.copy(), "gcv": gcv, "edf_gcv": gcv_edf,
                     "edf": edf, "kappa": info.sum() / info, "search": record, "shift_moves": moves})
        self.diagnostics_ = diag
        return self

    def _waves(self, prep):
        with torch.no_grad():
            g = self.net_(prep)
            return torch.cat([torch.sin(g), torch.cos(g)], dim=1)

    def _smooth(self, t, z):
        """(times, level at the times, level at t, slope of its forecasts) of one series; zeros
        without a level."""
        if self._method in (None, "diff"):
            return None, None, np.zeros(len(z)), 0.0
        if self.trend is not None:
            times, values, record = fit_level(t, z, self.trend, periods=self.periods)
            return times, values, np.interp(t, times, values), record["slope"]
        span = default_span(self._method, self.periods, t) if self.span is None else self.span
        times, values = smooth(self._method, t, z, span, periods=self.periods)
        return times, values, np.interp(t, times, values), 0.0

    def _gcv(self, prep):
        """GCV(lambda) = N RSS / (N - edf)^2 over LAMBDAS, the heads solved given the phases;
        edf of the head (head_edf).
        Returns (GCV values, edf values)."""
        W, rows, power = self._changes(self._waves(prep), prep)
        G, h, zz, n = moments(W, prep["y"], rows, self.n_series_)
        N, values, edfs = len(W), [], []
        for lam in LAMBDAS:
            heads = solve_heads(G, h, zz, n, float(lam), self.ridge, power)
            rss = float(((prep["y"] - self._fitted(W, rows, heads)) ** 2).sum())
            edf = head_edf(G, float(lam), self.ridge, power).sum()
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
        z = self.c0_[s] + np.sum(W * (self.b_ + self.delta_)[s], axis=1)
        out = self.scale_[s] * z
        if self.level_ is not None:
            for i in np.unique(s):
                at = s == i
                lv = self.level_[i]
                if lv["method"] == "diff":      # y less the network at the observation before t
                    out[at] += last_before(t[at], lv["t"], lv["values"])
                else:
                    out[at] += extend(t[at], lv["t"], lv["values"], lv.get("slope", 0.0))
        return np.exp(out) if self.transform == "log" else out

    def get_params(self):
        """Natural parameters: shared (warp, m, N, d or k, b, lambda) and per series, in the
        order of labels_ (t0, c0, delta, scale, level)."""
        net = self.net_
        return {"warp": net.warp, "m": net.m.numpy().copy(), "N": net.N.numpy().astype(int),
                ("k" if net.warp == "tan" else "d"): net.exponents().detach().numpy().copy(),
                "b": self.b_.copy(), "lambda": self.lambda_, "labels": self.labels_.copy(),
                "t0": net.t0().detach().numpy().copy(), "c0": self.c0_.copy(),
                "delta": self.delta_.copy(),
                "scale": self.scale_.copy(), "level": self.level_, "transform": self.transform}
