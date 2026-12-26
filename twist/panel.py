# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistGlobal: one TWIST seasonal model for many series that share the time unit and the
periods. The design is in verification/global_plan.md ("Model" and "Implementation decisions").

For series i with level l_i and scale s_i,

    y_i(t) = l_i(t) + s_i * (c0_i + W_i(t) (b + delta_i)),

W_i(t) the sines and cosines of the phases at the series' own clocks (shifts t0_i, warps and
multipliers shared), with warp="tan" less their means over whole cycles (SeasonalNet.cos_means). The heads minimise, given the phases,

    sum_i |z_i - c0_i - W_i (b + delta_i)|^2 + lambda * sum_i |delta_i|^2 + ridge * N |b|^2

with z_i = (y_i - l_i) / s_i, one linear ridge problem solved in closed form; the warps and shifts are trained on
the same loss divided by N, the heads solved again at every evaluation (variable projection),
from starts and a grid of the shifts per series (TwistGlobal._starts, _grid_shifts).

With smoother='rw' (random walk) the same problem is solved on the changes of every series
between its observations one time step apart (never across series), as in TwistTS:
z_i are the changes of y_i over s_i, W_i(t) - W_i(t-1) take the place of W_i(t), c0_i is the
drift, and the ridge on b weighs every unit by its mean power in the changes
(twist.layers.wave_power). The forecasts start from the series' last observation and carry no
drift.

With smoother='twist' there is no level (l_i = 0): every series has its own a_i + b_i t
(unpenalised, the per-series block of the head) and the trend clock is on the panel's calendar
(start at the panel's first time, M = 2 x its span, not warped), frozen for every series at
that series' own last observed time; the series may end at different times. With trend_pooling (default) the trend waves are shared columns as the
seasonal ones: coefficients beta + delta_i, delta_i under a lambda of its own (lambda_trend_,
GCV), and only within the band of frequencies of the series' own span; without it every series
has trend coefficients of its own (ridge * n_i, the same band). docs/details.md, "Global model"."""

import copy
import math
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .layers import DTYPE, TWO_PI, wave_power
from .level import extend, fit_level, last_before, neighbours, resolve_level, ses_fit, smooth
from .search import STARTS, choose_terms_pooled, linear_time, slope_factor, trend_clock
from .ts import TAN_START_K, WARPS, SeasonalNet, build_multipliers, default_span, parse_clocks, start_shifts

# the grid of lambda for GCV, even in log(lambda) = logit(w) for the weight w = lambda / (1 + lambda)
# of the penalty in (1 - w) loss + w penalty, with both ends: w = 0 (lambda = 0, a head for
# every series) and w = 1 (lambda = inf, delta = 0: one common head b)
LAMBDAS = np.r_[0.0, 10.0 ** np.linspace(-3, 6, 19), np.inf]
LAMBDA_START = 1.0                            # lambda while the warps and shifts are trained
SHIFT_GRID, SHIFT_ROUNDS = 48, 3              # grid of the shifts per period, most rounds
SCREEN_ITER = 20                              # L-BFGS iterations of every start


class GlobalSeasonalNet(SeasonalNet):
    """SeasonalNet with shifts t0 of every clock for every series (n_series x clocks); the
    warps and the multipliers are shared. prep["series"] holds the series of every row.

    trend = (M, start, ends) (smoother='twist'): the trend clock on the panel's calendar, last,
    at (min(t, ends[i]) - start) / M for series i, not warped (d = 1) and frozen at the series'
    own last observed time ends[i]."""

    def __init__(self, periods, multipliers, n_series, warp="power", trend=None):
        super().__init__(periods, multipliers, "period", warp)
        self.phi = nn.Parameter(torch.zeros(n_series, len(periods), dtype=DTYPE))
        self.series_trend = trend is not None
        if self.series_trend:
            M, start, ends = trend
            self.register_buffer("calendar", torch.tensor([M, start], dtype=DTYPE))
            self.register_buffer("ends", torch.tensor(ends, dtype=DTYPE))

    def hidden_values(self, prep):
        u = torch.remainder(prep["t"][:, None] + self.t0()[prep["series"]], self.m) / self.m
        c = self._warp(u, self.exponents())
        if self.series_trend:
            M, start = self.calendar
            v = torch.clamp((torch.minimum(prep["t"], self.ends[prep["series"]]) - start) / M, min=0.0)
            c = torch.cat([c, v[:, None]], dim=1)
        return [c, TWO_PI * c @ self.N.T]

    def exponent_params(self):
        return [self.delta]

    def log_exponents_all(self):
        return self.delta

    def phase_steps(self, prep, create_graph=False):
        return None                    # the rows of different series are not one sequence


MOMENT_ROWS = 4096                            # rows per block of the products in moments


def moments(W, z, series, n_series, count=None):
    """Per series: G = X'X, h = X'z, z'z and the count, X = [1, W]. count: how many observations
    every row stands for, z their mean (_merge_rows); then G, h and the count are those of the
    observations, and z'z is theirs less the sum of squares within the rows. None: one each."""
    X = torch.cat([torch.ones(len(W), 1, dtype=DTYPE), W], dim=1)
    p = X.shape[1]
    V, v = (X, z) if count is None else (X * count[:, None], z * count)
    G = torch.zeros(n_series, p, p, dtype=DTYPE)
    for a in range(0, len(X), MOMENT_ROWS):        # by blocks of rows, added in the same order
        x = X[a:a + MOMENT_ROWS]
        G.index_add_(0, series[a:a + MOMENT_ROWS], V[a:a + MOMENT_ROWS][:, :, None] * x[:, None, :])
    h = torch.zeros(n_series, p, dtype=DTYPE).index_add_(0, series, V * z[:, None])
    zz = torch.zeros(n_series, dtype=DTYPE).index_add_(0, series, v * z)
    return G, h, zz, G[:, 0, 0].clone()


def _merge_rows(t, s, prep, periods):
    """prep with the rows of a series that sit at the same position of every cycle (equal t mod m
    for every period m) merged into one: 175,200 rows of ten hourly series become 1,680 with
    periods (24, 168). Such rows have the same design whatever the shifts and warps, so for any
    fitted values f

        sum (z - f)^2 = sum over positions of count (mean(z) - f)^2 + within,

    within = sum (z - mean(z))^2, which no parameter changes: the objective, its gradient and the
    heads are those of all rows, up to rounding. The result holds t, series and y = mean(z) of
    the merged rows, their "count", "within" and "n", the number of observations.
    Positions are compared exactly, without a tolerance. The periods must be whole numbers;
    otherwise, or if no two rows share a position, prep itself is returned."""
    if not all(float(m).is_integer() for m in periods):
        return prep
    position = np.remainder(t[:, None], np.array(periods))
    _, first, row, count = np.unique(np.column_stack([s, position]), axis=0, return_index=True,
                                     return_inverse=True, return_counts=True)
    if len(first) == len(t):
        return prep
    row, z = row.ravel(), prep["y"].numpy()
    mean = np.bincount(row, weights=z) / count
    return {"t": prep["t"][first], "series": prep["series"][first], "y": torch.tensor(mean, dtype=DTYPE),
            "count": torch.tensor(count, dtype=DTYPE), "within": float(np.sum((z - mean[row]) ** 2)), "n": len(z)}


def _sse(prep, fitted):
    """(sum of squared errors, number of observations), of merged rows as of all of them."""
    if "count" not in prep:
        return ((prep["y"] - fitted) ** 2).sum(), len(fitted)
    return (prep["count"] * (prep["y"] - fitted) ** 2).sum() + prep["within"], prep["n"]


def _finite(value):
    return value if np.isfinite(value) else math.inf


def _penalty(lam, delta):
    return 0.0 if math.isinf(lam) else lam * (delta ** 2).sum()


def head_spec(lam, free, own):
    """smoother='twist': the penalties and fixed zeros of the per-series blocks, passed as lam
    to the head solvers. lam: lambda of every shared column (inf: its deviation is 0); free
    (S x (r + q), bool): the coefficients of every series' block (its r own columns, then its
    deviations) that are estimated, the others are 0 (the per-series cap of the trend
    harmonics); own (r,): 1 for the own columns under the ridge ridge * n_i (the trend waves
    without pooling), 0 for those unpenalised."""
    return {"lam": lam, "free": free, "own": own}


def _spec_blocks(G, spec, ridge):
    """(blocks, mask) of the per-series normal equations for a head_spec: the blocks in (own
    columns, deviations), the own columns alone when every lambda is infinite, with the
    coefficients that are not free fixed at 0 (their rows and columns replaced by those of
    the identity, with a zero right-hand side); mask: 1 for the free ones."""
    lam = spec["lam"]
    S, p, _ = G.shape
    r = p - len(lam)
    finite = torch.isfinite(lam)
    K = p if bool(finite.any()) else r
    d = torch.cat([spec["own"][None, :] * ridge * G[:, 0, 0, None],
                   torch.where(finite, lam, torch.zeros_like(lam)).expand(S, -1)], dim=1)[:, :K]
    F = (spec["free"] & torch.cat([torch.ones(r, dtype=torch.bool), finite]))[:, :K].to(DTYPE)
    M = (G[:, :K, :K] + torch.diag_embed(d)) * (F[:, :, None] * F[:, None, :]) + torch.diag_embed(1 - F)
    return M, F


def _spec_penalty(G, c0, delta, spec, ridge):
    """The penalty of every series for a head_spec (own columns under the ridge, deviations
    under their lambda)."""
    lam = spec["lam"]
    own = ridge * G[:, 0, 0] * ((spec["own"] * c0 ** 2).sum(1))
    return own + (torch.where(torch.isfinite(lam), lam, torch.zeros_like(lam)) * delta ** 2).sum(1)


def solve_heads(G, h, zz, n, lam, ridge, power=None, r=1):
    """Heads given the phases: (b, c0_i, delta_i) of one linear ridge problem, solved in closed
    form through the Schur complement of the per-series blocks (c0_i, delta_i) for b; delta = 0
    and the blocks c0_i alone when lambda is infinite. power: weights of the ridge on the
    units of b (wave_power, with differences); None: 1. r: the first r columns of the design
    are the series' own (1 alone; with smoother='twist' also the time, and without pooling the
    trend waves; c0_i is then the row of their r coefficients), and lam a head_spec."""
    S, p, _ = G.shape
    q, N = p - r, n.sum()
    spec = isinstance(lam, dict)
    M, F = _spec_blocks(G, lam, ridge) if spec else (_blocks(G, lam), None)
    K = M.shape[1]                      # (c0, delta) per series, or c0 alone
    C = G[:, :K, r:]                                                          # (S, K, q)
    hK = h[:, :K]
    if spec:
        C, hK = C * F[:, :, None], hK * F
    MC = torch.linalg.solve(M, C)
    Mh = torch.linalg.solve(M, hK[..., None])[..., 0]
    eye = torch.eye(q, dtype=DTYPE) if power is None else torch.diag(power)
    R = (G[:, r:, r:] - C.transpose(1, 2) @ MC).sum(0) + ridge * N * eye
    rhs = (h[:, r:] - (C.transpose(1, 2) @ Mh[..., None])[..., 0]).sum(0)
    b = torch.linalg.solve(R, rhs)
    c0, delta = heads_given_b(G, h, lam, b, r, ridge)
    own = _spec_penalty(G, c0, delta, lam, ridge).sum() if spec else _penalty(lam, delta)
    return {"c0": c0, "delta": delta, "b": b,
            "penalty": own + ridge * N * (b @ b if power is None else power @ b ** 2)}


def _blocks(G, lam):
    """The per-series blocks of the normal equations in (c0_i, delta_i), or c0_i alone when
    lambda is infinite (delta = 0)."""
    K = 1 if math.isinf(lam) else G.shape[1]
    return G[:, :K, :K] + torch.diag(torch.cat([torch.zeros(1, dtype=DTYPE),
                                                torch.full((K - 1,), lam, dtype=DTYPE)]))


def heads_given_b(G, h, lam, b, r=1, ridge=0.0):
    """(c0, delta) of every series given the common head b: per series a ridge problem in
    (c0, delta) on z less W b, delta = 0 when lambda is infinite. r, ridge: as solve_heads."""
    S, p, _ = G.shape
    spec = isinstance(lam, dict)
    M, F = _spec_blocks(G, lam, ridge) if spec else (_blocks(G, lam), None)
    K = M.shape[1]
    rhs = h[:, :K] - G[:, :K, r:] @ b
    v = torch.linalg.solve(M, (rhs * F if spec else rhs)[..., None])[..., 0]
    delta = v[:, r:] if K > r else torch.zeros(S, p - r, dtype=DTYPE)
    return (v[:, 0] if r == 1 else v[:, :r]), delta


def series_rss(G, h, zz, c0, delta, b):
    """Residual sum of squares of every series from its moments."""
    beta = torch.cat([c0[:, None] if c0.dim() == 1 else c0, b + delta], dim=1)
    return zz - 2 * (beta * h).sum(1) + (beta[:, None, :] @ G @ beta[..., None])[:, 0, 0]


def head_edf(G, lam, ridge, power=None, r=1):
    """Effective degrees of freedom of the head given the phases (the linear problem in
    (c0_i, delta_i, b)): trace of its hat matrix, split into the share of every series' rows.
    power, r: as in solve_heads (lam a head_spec with r > 1); coefficients fixed at 0 by the
    spec are left out."""
    spec = lam if isinstance(lam, dict) else None
    G = G.numpy()
    S, p, _ = G.shape
    q, N = p - r, G[:, 0, 0].sum()
    if spec is None:
        K = r if math.isinf(lam) else p     # (c0, delta) per series, or c0 alone when delta = 0
        blocks = np.tile(np.r_[0.0, np.full(K - 1, lam)], S)
        free = np.ones((S, K), dtype=bool)
    else:
        M, F = _spec_blocks(torch.as_tensor(G), spec, ridge)
        K = M.shape[1]
        free = F.numpy() > 0
        finite = np.isfinite(spec["lam"].numpy())
        lam_q = np.where(finite, spec["lam"].numpy(), 0.0)
        blocks = np.concatenate([np.r_[spec["own"].numpy() * ridge * G[i, 0, 0], lam_q][:K] * free[i]
                                 for i in range(S)])
    D = S * K + q
    A, own = np.zeros((D, D)), []
    for i in range(S):
        Ai = np.zeros((K + q, K + q))
        Ai[:K, :K], Ai[:K, K:] = G[i][:K, :K], G[i][:K, r:]
        Ai[K:, :K], Ai[K:, K:] = Ai[:K, K:].T, G[i][r:, r:]
        if spec is not None:            # the coefficients fixed at 0 are left out
            keep = np.r_[free[i], np.ones(q, dtype=bool)].astype(float)
            Ai = Ai * np.outer(keep, keep)
        idx = np.r_[np.arange(i * K, (i + 1) * K), np.arange(S * K, D)]
        A[np.ix_(idx, idx)] += Ai
        own.append((idx, Ai))
    if spec is not None:
        A += np.diag(np.r_[(~free).ravel().astype(float), np.zeros(q)])
    penalty = np.r_[blocks, np.full(q, ridge * N) if power is None else ridge * N * power.numpy()]
    inverse = np.linalg.inv(A + np.diag(penalty))
    return np.array([np.sum(inverse[np.ix_(idx, idx)] * Ai) for idx, Ai in own])


class TwistGlobal(_TwistBase):
    """TWIST for many series at once: the warps, multipliers and a common head shared, the
    level, scale, clock shifts and a ridge-penalised head deviation per series.

    Parameters
    ----------
    periods, harmonics, cross_terms, warp : as for TwistTS. harmonics='auto' grows the terms
        as TwistTS does, with the rolling-origin error pooled over the standardised series
        (twist/search.py, choose_terms_pooled); a list such as ['auto', 'auto', 3] searches only
        the clocks marked 'auto'. Series with too few cycles of a searched period take no part in
        the search; if no series has more than three, ValueError (give those harmonics).
    smoother : 'theta' (the default), 'ses', 'theta_msoe', 'drift', 'local', 'whittaker', 'lowess', 'supsmu', 'ma', 'rw', 'twist' or None
        How the non-seasonal component (the level or trend, as in STL) is estimated and
        extrapolated: y = level + network. y is smoothed, the network is fitted to the rest, y
        less the network is smoothed, and the head is solved once more (no training), for every
        series on its own. Values:

        * 'theta' (default, 0.31.0): theta in single-source-of-error form (Hyndman & Billah
          2003), for every series: SES with drift, ETS(A,N,N) with the drift column and the
          harmonic columns as regressors (before training the REML-type set with at most m_1 / 2
          harmonics, m_1 the shortest period, then the model's own waves); forecasts with half the GLS drift. Gaps:
          no update at a missing time. level_[i]["alpha"].
        * 'ses': the same without the drift: flat forecasts from the last SES level.
        * 'theta_msoe': the 'theta' of 0.30.x and before: Whittaker level (local level model
          with drift, lambda by REML); forecasts with half the GLS drift.
        * 'drift': the Whittaker level of 'theta_msoe'; forecasts with the full GLS drift.
        * 'local': Harvey's local linear trend; forecasts with the smoothed last slope.
        * 'whittaker': flat; the smoother of the local level model, lambda by REML.
        * 'lowess': the lowess of the greybox package.
        * 'supsmu': the super smoother of the greybox package.
        * 'ma': centred moving average of one period (2 x m for even m).
        * 'rw': random walk, the level is the last observation: the changes of every series
          (between its own observations one time step apart) are fitted by the changes of the
          network plus a drift, as in TwistTS; the forecasts carry no drift.
        * 'twist': no level; every series has its own a_i + b_i t (own_, slope_) and the trend
          clock on the panel's calendar (M = 2 x the panel's span, d = 1), frozen for every
          series at its own last observed time (level_[i]["end"]; the series may end at
          different times), K trend harmonics at most the panel's K_max. Trend coefficients beta_ + trend_delta_ (trend_coef_) with
          pooling. The scale is the sd of y less its least-squares line. See TwistTS and
          docs/details.md, "Global model".
        * None: no level.

        level_[i]["lambda"] is the last lambda of the Whittaker smoothers, level_[i]["slope"] the
        slope (per unit of t) of the forecasts; the internal (method, trend) pair is
        twist.level.SMOOTHERS. See docs/details.md.
    span : float or None
        The smoother's window in time units; None: from the longest period and the series' own
        sampling, as in TwistTS. Not used by whittaker and ses.
    transform : None (the default) or 'log'
        'log' fits log y (every observed y must be positive) and forecasts exp of it, without
        a bias correction.
    trend_slope : 'full' (default) or 'half'
        smoother='twist': the factor (1 or 1/2) of every b_i in the forecasts, as in TwistTS.
    trend_pooling : bool
        smoother='twist': True (default), trend coefficients beta + delta_i with delta_i shrunk
        by lambda_trend_ (GCV; partial pooling, Gelman & Hill 2007, ch. 12); False, every series'
        trend coefficients its own (no beta).
    Training parameters: ridge, lbfgs, lbfgs_iter, n_finish, fix_exponents, lambda_exponent,
    seed. There are no restarts of Adam: the series are aligned by their first harmonics, STARTS
    common shifts are tried (the shifts of every series set by a grid over the period against
    the common head, then SCREEN_ITER iterations of L-BFGS), and the best n_finish are trained
    by L-BFGS and the grid of the shifts in turn until the grid moves no series (at most
    SHIFT_ROUNDS trainings); docs/details.md, "Global model". n_restarts, n_steps, screen_steps,
    lr and optimizer are not used (n_steps Adam steps replace L-BFGS when lbfgs=False).
    alias_penalty is not available.

    With periods that are whole numbers and any smoother but 'rw' and 'twist', the shifts, warps
    and lambda are fitted to one row per series and position of the cycles, with its mean and
    count (_merge_rows): the same problem up to rounding, much faster for long series. With other
    periods, with 'rw' (the rows are changes) and with 'twist' (the rows at one position differ
    in the trend columns), or if no position repeats, all rows are used.

    After fit: labels_ (the series), scale_, b_ (the common head), delta_, c0_, lambda_, level_ (one per series) and diagnostics_, which holds
    the training run, the series moved by each grid ("shift_moves"), the GCV curve, the
    per-series edf of the head and kappa = tr(I_g) / tr(I_i) (computed after the fit, not used
    in it).
    """

    _merge = True                      # False: never merge rows (for the tests)

    def __init__(self, periods=(24,), harmonics="auto", cross_terms=(), warp="tan",
                 smoother="theta", span=None, transform=None, trend_slope="full", trend_pooling=True,
                 **train_kw):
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
        slope_factor(trend_slope)
        if trend_pooling not in (True, False):
            raise ValueError("trend_pooling must be True or False")
        self.trend_slope, self.trend_pooling = trend_slope, trend_pooling
        self.periods = [float(p) for p in periods]
        self.harmonics = harmonics
        if isinstance(harmonics, Integral) and harmonics < 1:
            raise ValueError("harmonics must be at least 1")
        self.searched, given = parse_clocks(len(self.periods), harmonics, cross_terms, self._method == "twist")
        self.auto = any(self.searched)
        self.multipliers, self.term_labels = build_multipliers(len(self.searched), given, cross_terms)
        self.fixed_terms = self.multipliers
        self._trend, self.r_ = None, 1          # smoother='twist': trend clocks, columns of c0_i
        self.lambda_ = self.lambda_trend_ = LAMBDA_START
        self._start_net = None

    def _lam(self, seasonal=None, trend=None):
        """What the head solvers take as lambda: lambda_ (or seasonal); with smoother='twist' a
        head_spec with lambda_ on the seasonal deviations and lambda_trend_ (or trend) on the
        trend deviations (with pooling). A series' own trend coefficients (deviations, or its
        trend waves without pooling) are estimated only for the calendar harmonics k inside the
        band of its own trend clock (M_i = 2 n_i): 1 <= k M_i / M <= K_max_i, the frequencies
        from half a cycle over its span to its Rayleigh limit; the others are fixed at 0 (the
        series follows beta there)."""
        seasonal = self.lambda_ if seasonal is None else seasonal
        if self._trend is None:
            return seasonal
        trend = self.lambda_trend_ if trend is None else trend
        k, S = self._trend_k, self.n_series_         # the multiplier of every trend term
        own = np.tile(k, 2)[None, :] * self._trend["M_i"][:, None] / self._trend["M"]   # (S, 2 K_T)
        capped = (own >= 1 - 1e-9) & (own <= self._trend["K_max_i"][:, None] + 1e-9)
        q = len(self.multipliers) * 2 - (0 if self.trend_pooling else 2 * len(k))
        if self.trend_pooling:          # own: a_i, b_i; shared: the trend waves, then the cycles
            lam = np.r_[np.full(2 * len(k), trend), np.full(q - 2 * len(k), seasonal)]
            free = np.hstack([np.ones((S, 2), dtype=bool), capped, np.ones((S, q - 2 * len(k)), dtype=bool)])
            own = np.zeros(2)
        else:                           # own: a_i, b_i and the trend waves; shared: the cycles
            lam = np.full(q, seasonal)
            free = np.hstack([np.ones((S, 2), dtype=bool), capped, np.ones((S, q), dtype=bool)])
            own = np.r_[0.0, 0.0, np.ones(2 * len(k))]
        return head_spec(torch.as_tensor(lam, dtype=DTYPE), torch.as_tensor(free),
                         torch.as_tensor(own, dtype=DTYPE))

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
        k = 1 if self._trend is None else 2      # smoother='twist': [1, t, sin, cos]
        for i, r in enumerate(rows):
            if pairs is None:
                g = TWO_PI * t[r, None] / m
                X = np.column_stack([np.ones(len(r))] + ([t[r]] if k == 2 else []) + [np.sin(g), np.cos(g)])
            else:
                g, before = (TWO_PI * t[p[r], None] / m for p in pairs)
                X = np.column_stack([np.ones(len(r)), np.sin(g) - np.sin(before), np.cos(g) - np.cos(before)])
            coef = np.linalg.lstsq(X, z[r], rcond=None)[0]
            rel[i] = np.arctan2(coef[k + C:], coef[k:k + C]) * m / TWO_PI
        nets = []
        trend = None if self._trend is None else (self._trend["M"], self._trend["start"], self._trend["ends"])
        for c in start_shifts(self.periods, STARTS, self.seed, False, t):
            net = GlobalSeasonalNet(self.periods, self.multipliers, self.n_series_, self.warp, trend)
            net.set_t0(rel + c)
            if self.warp == "tan" and self.fix_exponents is not True:      # as TwistTS._build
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
        S, lam = self.n_series_, self._lam()
        moved, lam_grid = 0, self._lam(math.inf, math.inf) if common else lam
        with torch.no_grad():
            W = self._design(net, prep)
            b = self._heads(W, prep, lam)["b"]
            grid = torch.arange(SHIFT_GRID, dtype=DTYPE) / SHIFT_GRID
            for c in range(len(self.periods)):
                now = net.phi[:, c].clone()
                loss = torch.empty(S, SHIFT_GRID + 1, dtype=DTYPE)
                for k, v in enumerate([now] + [v.expand(S) for v in grid]):
                    net.phi[:, c] = v
                    D, rows, _ = self._changes(self._design(net, prep), prep)
                    G, h, zz, n = moments(D, prep["y"], rows, S, prep.get("count"))
                    c0, delta = heads_given_b(G, h, lam_grid, b, self.r_, self.ridge)
                    if isinstance(lam_grid, dict):       # smoother='twist'
                        pen = _spec_penalty(G, c0, delta, lam_grid, self.ridge)
                    else:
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
        G, h, zz, n = moments(D, prep["y"], rows, self.n_series_, prep.get("count"))
        return solve_heads(G, h, zz, n, lam, self.ridge, power, self.r_)

    def _linear(self, t, s, factor=1.0):
        """smoother='twist': the column of b_i at the times t of the series s (linear_time, every
        row with the end of its own series)."""
        return linear_time(t, {**self._trend, "end": self._trend["ends"][s]}, factor)

    def _design(self, net, prep):
        """The design without its column of ones: the sines and cosines of the phases of net, the
        waves of the cycles centred with warp="tan" (SeasonalNet.cos_means); with
        smoother='twist' first the time on the calendar clock (the column of b_i), the waves of
        the trend terms, then those of the seasonal terms."""
        g, means = net(prep), net.cos_means()
        if self._trend is None:
            return torch.cat([torch.sin(g), torch.cos(g) if means is None else torch.cos(g) - means], dim=1)
        T = self._trend_terms                    # the trend waves are not centred
        cosines = torch.cos(g[:, ~T])
        return torch.cat([prep["linear"][:, None], torch.sin(g[:, T]), torch.cos(g[:, T]),
                          torch.sin(g[:, ~T]), cosines if means is None else cosines - means[~T]], dim=1)

    def _objective(self, net, prep):
        """Pooled loss / N with the heads solved for the current phases. The heads are held
        fixed in the gradient: at the minimum over the heads their own gradient is zero."""
        W = self._design(net, prep)
        with torch.no_grad():
            heads = self._heads(W.detach(), prep, self._lam())
        D, rows, power = self._changes(W, prep)
        sse, N = _sse(prep, self._fitted(D, rows, heads))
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
        c0 = heads["c0"]
        if c0.dim() == 1:
            return c0[series] + (W * B[series]).sum(1)
        r = c0.shape[1]                  # smoother='twist': the series' own r - 1 columns first
        return c0[series, 0] + (W[:, :r - 1] * c0[series, 1:]).sum(1) + (W[:, r - 1:] * B[series]).sum(1)

    @staticmethod
    def _pack(heads):
        return torch.cat([heads["c0"].reshape(-1), heads["delta"].ravel(), heads["b"]])

    def _set_coef_from_std(self, c):
        """The heads (c0, delta, b) from their packed vector; with smoother='twist' also own_,
        the r coefficients of every series' own columns (c0_ is their first, a_i), slope_ (b_i
        per unit of t) and trend_coef_, the coefficients of every series' trend waves: with
        pooling beta_ + trend_delta_ (the first 2 K_T shared columns, split off b_ and delta_),
        without it the own columns after the first two."""
        S, r = self.n_series_, self.r_
        c = c.detach().numpy()
        q = (len(c) - S * r) // (S + 1)
        if r > 1:
            self.own_ = c[:S * r].reshape(S, r).copy()
            self.slope_ = self.own_[:, 1] / self._trend["M"]
        self.c0_, self.delta_ = c[:S * r:r].copy(), c[S * r:S * r + S * q].reshape(S, q).copy()
        self.b_ = c[S * r + S * q:].copy()
        if r > 1:
            T = 2 * len(self._trend_k)
            if self.trend_pooling:
                self.beta_, self.b_ = self.b_[:T], self.b_[T:]
                self.trend_delta_, self.delta_ = self.delta_[:, :T], self.delta_[:, T:]
                self.trend_coef_ = self.beta_ + self.trend_delta_
            else:
                self.trend_coef_ = self.own_[:, 2:].copy()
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
        twist, self._trend, self.r_ = self._method == "twist", None, 1
        if twist:       # no level: the scale from y less its least-squares line
            spread = self.scale_ = np.array([np.std(y[r] - np.polyval(np.polyfit(t[r], y[r], 1), t[r])) or 1.0
                                             for r in rows])
            ends = np.array([t[r].max() for r in rows])            # where every series' clock is frozen
            start, M, kmax = trend_clock(t, self.periods)          # the panel's calendar
            own_clock = np.array([trend_clock(t[r], self.periods) for r in rows])
            own_kmax = own_clock[:, 2].astype(int)
            given = max((row[-1] for row in self.fixed_terms), default=0)
            if given > kmax:
                raise ValueError(f"{given} harmonics of the trend clock are above its limit K_max = {kmax} of the "
                                 "panel (2 n / max(periods) - 2, n the span of the panel; Rayleigh resolution, see "
                                 "twist.search.trend_clock): give at most K_max, or 'auto'")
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
            if twist:   # trend harmonics that the panel's span cannot resolve
                terms = [row for row in terms if row[-1] <= kmax]
            self._set_terms(terms)
        if twist:
            self._trend = {"start": start, "M": M, "K_max": kmax, "ends": ends, "K_max_i": own_kmax,
                           "M_i": own_clock[:, 1]}
            last = np.array(self.multipliers)[:, -1]
            self._trend_terms = torch.as_tensor(last != 0)
            self._trend_k = last[last != 0]
            self.r_ = 2 if self.trend_pooling else 2 + 2 * len(self._trend_k)

        prep = {"t": torch.tensor(t, dtype=DTYPE), "series": torch.as_tensor(s),
                "y": torch.tensor((y - level) / self.scale_[s], dtype=DTYPE)}
        if twist:
            prep["linear"] = torch.tensor(self._linear(t, s), dtype=DTYPE)
        if rw:
            prep["y"] = torch.tensor(change / self.scale_[by], dtype=DTYPE)
            prep["pairs"] = torch.as_tensor(now), torch.as_tensor(before)
        self.y_mean_, self.y_sd_, self._prep_train = 0.0, 1.0, prep
        self.lambda_ = self.lambda_trend_ = LAMBDA_START
        # every start: the grid of the shifts and SCREEN_ITER iterations of L-BFGS; the best
        # n_finish: the rounds of grid and training; the best of them is trained once more
        # (it is at its optimum: only for the bookkeeping of _fit_prepared)
        screened = []
        if rw:
            starts = self._starts(t, prep["y"].numpy(), [np.flatnonzero(by == i) for i in range(S)], (now, before))
        else:
            starts = self._starts(t, prep["y"].numpy(), rows)
        every_row = prep               # the training and GCV on merged rows, the rest on all
        if self._merge and not twist and not rw:
            prep = _merge_rows(t, s, prep, self.periods)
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
        self.lambda_ = self.lambda_trend_ = float(LAMBDAS[int(np.argmin(gcv))])
        if twist and self.trend_pooling and self._trend_k.size:
            self._gcv_pair(prep, diag)
        if (self.lambda_, self.lambda_trend_) != (LAMBDA_START, LAMBDA_START):   # the rounds again
            moves["lambda"] = self._rounds(prep)
            diag["lbfgs_gain_after_lambda"] = self.diagnostics_["lbfgs_gain"]
            diag["objective_standardised"] = self.diagnostics_["objective_standardised"]
        self._start_net = None
        prep = every_row

        W = self._waves(prep)
        if rw:          # the level: y less the network, the last observation in the forecasts
            heads = self._heads(W, prep, self._lam())
            g = np.sum(W.numpy() * (heads["b"] + heads["delta"]).numpy()[s], axis=1) * self.scale_[s]
            self.level_ = []
            for r in rows:
                order = r[np.argsort(t[r], kind="stable")]
                self.level_.append({"method": "diff", "t": t[order], "values": y[order] - g[order]})
        else:           # the level once more, from y less the fit, and the heads solved again
            z_fit = (self._fitted(W, prep["series"], self._heads(W, prep, self._lam())).numpy())
            self.level_ = [] if self._method is not None else None
            for i, r in enumerate(rows):
                if twist:       # no level (zero); the calendar trend clock, the series' own K_max_i
                    self.level_.append({"method": "twist", "start": start, "M": M, "end": float(ends[i]),
                                        "K_max": int(own_kmax[i]), "K_max_panel": kmax, "d": 1.0})
                elif self._method is not None:
                    times, values, level[r], slope, extra = self._smooth(
                        t[r], y[r] - self.scale_[i] * z_fit[r], W.numpy()[r] if self._method == "ses" else None, True)
                    self.level_.append({"method": self._method, "t": times, "values": values, **extra})
                    if self.trend is not None:
                        self.level_[-1].update(trend=self.trend, slope=slope)
            prep["y"] = torch.tensor((y - level) / self.scale_[s], dtype=DTYPE)
            heads = self._heads(W, prep, self._lam())
        D, by, power = self._changes(W, prep)
        rest = prep["y"] - self._fitted(D, by, heads)
        if rw:
            heads["c0"] = torch.zeros(S, dtype=DTYPE)                    # no drift: a flat level
        self._set_coef_from_std(self._pack(heads))

        G = moments(D, prep["y"], by, S)[0]
        info = np.array([float(torch.trace(G[i, self.r_:, self.r_:])) for i in range(S)])
        edf = head_edf(G, self._lam(), self.ridge, power, self.r_)
        weight = 1.0 if math.isinf(self.lambda_) else self.lambda_ / (1 + self.lambda_)
        diag.update({"mse": float(torch.mean(rest ** 2)), "lambda": self.lambda_, "weight": weight,
                     "lambdas": LAMBDAS.copy(), "gcv": gcv, "edf_gcv": gcv_edf,
                     "edf": edf, "kappa": info.sum() / info, "search": record, "shift_moves": moves})
        if twist:
            diag["lambda_trend"] = self.lambda_trend_
        self.diagnostics_ = diag
        return self

    def _waves(self, prep):
        with torch.no_grad():
            return self._design(self.net_, prep)

    def _smooth(self, t, z, H=None, extra=False):
        """(times, level at the times, level at t, slope of its forecasts) of one series; zeros
        without a level. With 'ses' the columns H are regressors: the model's own waves after
        training, None before (twist.level.first_pass_columns).
        extra: also what to record (alpha of 'ses')."""
        out = self._smooth_series(t, z, H)
        return out if extra else out[:4]

    def _smooth_series(self, t, z, H):
        if self._method in (None, "diff", "twist"):
            return None, None, np.zeros(len(z)), 0.0, {}
        if self._method == "ses":
            times, values, record = ses_fit(t, z, self.trend, H, periods=self.periods if H is None else None)
            return times, values, np.interp(t, times, values), record.get("slope", 0.0), {"alpha": record["alpha"]}
        if self.trend is not None:
            times, values, record = fit_level(t, z, self.trend, periods=self.periods)
            return times, values, np.interp(t, times, values), record["slope"], {}
        span = default_span(self._method, self.periods, t) if self.span is None else self.span
        times, values = smooth(self._method, t, z, span, periods=self.periods)
        return times, values, np.interp(t, times, values), 0.0, {}

    def _gcv(self, prep, which=None):
        """GCV(lambda) = N RSS / (N - edf)^2 over LAMBDAS, the heads solved given the phases;
        edf of the head (head_edf). With smoother='twist' lambda is that of the seasonal and the
        trend deviations alike; which='seasonal' or 'trend': only that one varies, the other at
        its current value (_gcv_pair).
        Returns (GCV values, edf values)."""
        W, rows, power = self._changes(self._waves(prep), prep)
        G, h, zz, n = moments(W, prep["y"], rows, self.n_series_, prep.get("count"))
        values, edfs = [], []
        for lam in LAMBDAS:
            lam = float(lam)
            if self._trend is not None:
                lam = self._lam(*{None: (lam, lam), "seasonal": (lam, None), "trend": (None, lam)}[which])
            heads = solve_heads(G, h, zz, n, lam, self.ridge, power, self.r_)
            rss, N = _sse(prep, self._fitted(W, rows, heads))
            rss = float(rss)
            edf = head_edf(G, lam, self.ridge, power, self.r_).sum()
            values.append(N * rss / (N - edf) ** 2 if N > edf else math.inf)
            edfs.append(edf)
        return np.array(values), np.array(edfs)

    def _gcv_pair(self, prep, diag):
        """smoother='twist' with pooling: a lambda of its own for the trend deviations (a batch of
        coefficients with its own variance, Gelman & Hill 2007, ch. 12): from the common lambda
        chosen by _gcv, lambda_trend_ by GCV given lambda_, then lambda_ given lambda_trend_
        (one round of coordinate search on LAMBDAS)."""
        out = {}
        for which in ("trend", "seasonal"):
            gcv, edf = self._gcv(prep, which)
            value = float(LAMBDAS[int(np.argmin(gcv))])
            if which == "trend":
                self.lambda_trend_ = value
            else:
                self.lambda_ = value
            out[which] = gcv
        diag["gcv_trend"], diag["gcv_seasonal"] = out["trend"], out["seasonal"]
        return out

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
        if self._trend is not None:
            prep["linear"] = torch.tensor(self._linear(t, s, slope_factor(self.trend_slope)), dtype=DTYPE)
        W = self._waves(prep).numpy()
        if self._trend is None:
            z = self.c0_[s] + np.sum(W * (self.b_ + self.delta_)[s], axis=1)
        else:           # a_i + b_i t continued (times the slope factor), the frozen trend waves, the cycles
            T = 2 * len(self._trend_k)
            z = (self.own_[s, 0] + W[:, 0] * self.own_[s, 1] + np.sum(W[:, 1:T + 1] * self.trend_coef_[s], axis=1)
                 + np.sum(W[:, T + 1:] * (self.b_ + self.delta_)[s], axis=1))
        out = self.scale_[s] * z
        if self.level_ is not None:
            for i in np.unique(s):
                at = s == i
                lv = self.level_[i]
                if lv["method"] == "twist":
                    continue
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
                "scale": self.scale_.copy(), "level": self.level_, "transform": self.transform,
                **({} if self._trend is None else
                   {"own": self.own_.copy(), "slope": self.slope_.copy(), "trend_coef": self.trend_coef_.copy(),
                    "lambda_trend": self.lambda_trend_ if self.trend_pooling else None,
                    **({"beta": self.beta_.copy(), "trend_delta": self.trend_delta_.copy()}
                       if self.trend_pooling else {})})}
