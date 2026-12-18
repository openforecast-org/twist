# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TWIST for time series: warped calendar clocks with whole-number harmonics."""

import math
import warnings
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .features import EPS, RIDGE, Joint, choose_number
from .growth import Units
from .layers import DTYPE, TWO_PI, angles, design
from .level import LEVELS, TRENDS, extend, fit_level, last_before, neighbours, smooth, stl_window
from .search import choose_terms


def _warp(u, d):
    """u ** d for u in [0, 1 + ...), with 0 ** d = 0 exactly (no floor: u = 0 is legitimate)."""
    pos = u > 0
    return torch.where(pos, torch.exp(d * torch.log(torch.where(pos, u, torch.ones_like(u)))),
                       torch.zeros_like(u))


def _warp_tan(u, k):
    """w(u) = 1/2 + atan(k tan(pi (u - 1/2))) / pi on [0, 1), continued as floor(u) + w(u mod 1).

    Computed as 1/2 + atan2(-k cos(pi r), sin(pi r)) / pi with r = u mod 1, which is the same
    function without evaluating tan at its pole: at r = 0 it is atan2(-k, 0) = -pi/2, so w = 0
    exactly, and its derivatives there are finite (slope 1/k at both ends, k in the middle)."""
    whole = torch.floor(u)
    r = u - whole
    return whole + 0.5 + torch.atan2(-k * torch.cos(math.pi * r), torch.sin(math.pi * r)) / math.pi


WARPS = {"power": _warp, "tan": _warp_tan}
TAN_START_K = 0.5          # starting shape of the tan warp in every restart (see _build)


class SeasonalNet(nn.Module):
    """Layer 1: clocks c = w(u), u = ((t + t0) mod m) / m, with w(u) = u ** d (warp "power") or
    1/2 + atan(k tan(pi (u - 1/2))) / pi (warp "tan"); the shape (d or k) is exp(delta).
    Layer 2: g_k = 2 pi * sum_c N_kc * clock_c, N whole numbers (fixed), no offset
    (the head's sine-cosine pair absorbs the phase)."""

    def __init__(self, periods, multipliers, shift_units="period", warp="power"):
        super().__init__()
        if shift_units not in ("period", "time"):
            raise ValueError("shift_units must be 'period' or 'time'")
        if warp not in WARPS:
            raise ValueError(f"warp must be one of {sorted(WARPS)}")
        self.warp = warp
        self._warp = WARPS[warp]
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
        return self._warp(self.positions(t), self.exponents())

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
        return TWO_PI * (self._warp(u_next, d) - self._warp(u, d)) @ self.N.T

    def project_(self):
        pass

    def limit_(self, n):
        pass                           # u^d <= 1 whatever d is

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


def start_shifts(periods, n_restarts, seed, off_grid, t):
    """Starting t0 of every restart (R x clocks), evenly spread over each cycle (see TwistTS)."""
    R, m = n_restarts, np.array(periods)
    order = np.random.default_rng(seed)
    q = np.column_stack([np.arange(R)] + [order.permutation(R) for _ in m[1:]])
    t0 = m * (q + 0.5) / R
    if off_grid:
        ts = np.sort(np.asarray(t, dtype=float))
        step = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
        for r in range(R):
            for c in range(len(m)):
                pos = np.remainder(ts + t0[r, c], m[c])
                if np.any(np.isclose(pos, 0, atol=1e-9) | np.isclose(pos, m[c], atol=1e-9)):
                    t0[r, c] += 0.5 * step
    return t0


def default_span(level, periods, t):
    """The smoother's window from the longest period: one period for supsmu and the moving
    average, the trend window of R's stl(s.window="periodic") for lowess. whittaker does not
    use it (its lambda is estimated)."""
    longest = max(periods)
    if level in ("supsmu", "ma", "whittaker"):
        return longest
    step = float(np.median(np.diff(np.unique(t))))
    return stl_window(longest / step, len(t)) * step


class TwistTS(_TwistBase):
    """TWIST for regularly sampled series with fixed calendar cycles.

    Parameters
    ----------
    periods : sequence of numbers
        One clock per entry, with that period (in units of the time index). Repeat a
        period to give a cycle more than one clock, e.g. (24, 24, 168).
    harmonics : 'auto', int, or one int / list of ints per clock
        Whole-number multipliers for each clock alone: 3 means 1, 2, 3. 'auto' (default): fit chooses the
        harmonics and cross terms (next to those in cross_terms) by their forecasts of the next
        longest cycle from four rolling origins, see twist/search.py. It needs more than three of
        the longest cycles, or one harmonic per clock is used, with a warning. The trace is in
        diagnostics_["search"]. fit(start=...) takes the structure of start instead.
    cross_terms : list of dicts {clock_index: multiplier}
        Terms combining clocks, e.g. [{0: 1, 1: 1}, {0: 1, 1: -1}].
        Every term gives one phase, which enters the head as a sine-cosine pair.
    off_grid : bool
        Restart r of R starts clock c at t0 = m_c * (q_c(r) + 0.5) / R: evenly spread over
        the cycle, in an order q_c shuffled independently per clock (the first clock in
        order), so that several clocks are not moved in lockstep. off_grid=True moves any
        start that puts a sampled time exactly on a cycle boundary by half a sampling step.
    warp : 'power' or 'tan'
        The clock warp. 'power' (the default): w = u ** d, which has slope 0 or infinity at the
        start of a cycle and d at its end, so the fit has a kink at every cycle boundary for
        d != 1. 'tan': w = 1/2 + atan(k tan(pi (u - 1/2))) / pi, which is smooth across the
        boundary (slope 1/k at both ends, k in the middle); k < 1 stretches the middle of the
        cycle, k > 1 its ends. The warp with k and shift t0 fits exactly as the warp with 1/k
        and shift t0 + m/2, so k and t0 are identified only up to that swap. Restarts of the
        tan warp start at k = 1/2 (at k = 1 they would all start at the same function); those
        of the power warp at d = 1. get_params gives the shape as "d" or "k" accordingly.
    shift_units : 'period' or 'time'
        The learned shift is phi with t0 = m * phi ('period', the default), so that the
        optimiser moves every clock's shift by the same fraction of its cycle; or t0 itself in
        time units ('time'). get_params and set_params use time units either way.
    screen_steps, n_finish : int
        Run every restart for screen_steps Adam steps, then finish only the n_finish restarts
        with the lowest objective so far (all n_steps and the L-BFGS polish). Restarts fail by
        ending in a wrong basin, and that already shows in the objective after 200 steps
        (verification/screening.py). It can miss the best fit when several basins fit almost
        equally well; screen_steps=None finishes every restart. The unfinished
        restarts appear in diagnostics_["restarts"] with finished=False.
    level : 'lowess' (the default), 'supsmu', 'whittaker', 'ma', 'diff' or None
        For y whose level changes over time. A smoother: y = level + network.
        y is smoothed, the network is fitted to the rest, y less the network is smoothed, and
        the head is solved once more (no training); forecasts keep the last level. 'lowess' and
        'supsmu' are those of the greybox package; 'whittaker' is the Kalman smoother of the
        local level model (random walk plus noise), lambda = var(noise) / var(level step) by
        REML at every smoothing (level_["lambda"] the last); 'ma' is the centred moving average
        of one period (2 x m for even m), the mean of the first or last period at the ends. 'diff': the
        changes of y between observations one time step apart are fitted by the changes of the
        network; forecasts start from the last observation, without a drift. None: no level.
    span : float or None
        Width of the smoother's window in units of the time index. None: from the longest
        period, as the trend window of R's stl(s.window="periodic") for lowess (the next odd
        number of observations from 1.5 periods), and one period for supsmu and ma. Not used
        by whittaker.
    trend : None (the default), 'drift', 'theta' or 'local'
        Only with level='whittaker': None is the local level model, flat in forecasts.
        'drift': the local level model with drift (the time a fixed effect, its GLS coefficient
        the drift), forecasts the last level plus the drift times the time ahead; 'theta': the
        same level, forecasts with half the drift; 'local': the local linear trend model
        (lambda and lambda2 by REML over two dimensions), forecasts the last level plus the
        smoothed slope at the last time. level_["slope"]: the slope (per unit of t) of the
        forecasts. See docs/details.md.
    Training parameters (ridge, lr, n_steps, clip, n_restarts, seed, lambda_exponent,
    alias_penalty, fix_exponents, lbfgs, lbfgs_iter) are as for twist.Twist. There is no
    stage 1 here: the exponents and shifts are the only trained parameters (the head is
    solved), so holding them fixed would leave nothing to train; stage1_fraction is ignored.
    """

    def __init__(self, periods=(24,), harmonics="auto", cross_terms=(), off_grid=False,
                 shift_units="period", warp="power", screen_steps=200, n_finish=2,
                 level="lowess", span=None, trend=None, **train_kw):
        super().__init__(screen_steps=screen_steps, n_finish=n_finish, **train_kw)
        if level not in LEVELS:
            raise ValueError("level must be None, 'lowess', 'supsmu', 'whittaker', 'ma' or 'diff'")
        if span is not None and not span > 0:
            raise ValueError("span must be positive")
        if span is not None and level == "whittaker":
            raise ValueError("span is not used with level='whittaker': its lambda is estimated")
        if trend not in TRENDS:
            raise ValueError("trend must be None, 'drift', 'theta' or 'local'")
        if trend is not None and level != "whittaker":
            raise ValueError("trend is only available with level='whittaker'")
        self.level, self.span, self.trend = level, span, trend
        self.periods = [float(p) for p in periods]
        self.auto = isinstance(harmonics, str)
        if self.auto and harmonics != "auto":
            raise ValueError("harmonics must be whole numbers or 'auto'")
        self.multipliers, self.term_labels = build_multipliers(
            len(self.periods), 1 if self.auto else harmonics, cross_terms)
        self.fixed_terms = self.multipliers         # where the search of 'auto' starts
        self.off_grid = off_grid
        self.shift_units = shift_units
        if warp not in WARPS:
            raise ValueError(f"warp must be one of {sorted(WARPS)}")
        self.warp = warp

    def _build(self, rng, prep, restart=0):
        if getattr(self, "_start", None) is not None:
            return self._net_from_params(self._start)
        net = SeasonalNet(self.periods, self.multipliers, self.shift_units, self.warp)
        net.set_t0(self.start_shifts(prep["t"].numpy())[restart])
        if self.warp == "tan":
            # At k = 1 the tan warp is the identity and the head absorbs any shift, so every
            # restart would start at the same function and, to first order, follow the same
            # path (log k and the shift act as polar coordinates of one first harmonic).
            # Starting at k = 1/2 makes the spread shifts give different starts; since
            # (k, t0) fits as (1/k, t0 + m/2), this covers k > 1 as well.
            with torch.no_grad():
                net.delta.fill_(math.log(TAN_START_K))
        return net

    def start_shifts(self, t):
        """Starting t0 of every restart (R x clocks), evenly spread over each cycle."""
        return start_shifts(self.periods, self.n_restarts, self.seed, self.off_grid, t)

    def _restart_summary(self, net):
        return {"exponents": net.exponents().detach().numpy().copy(),
                "t0": net.t0().detach().numpy().copy()}

    def _prep(self, t):
        t = np.asarray(t, dtype=float).ravel()
        return {"t": torch.tensor(t, dtype=DTYPE),
                "order": torch.as_tensor(np.argsort(t, kind="stable"))}

    # ------------------------------------------------------------ public API
    def fit(self, t, y, X=None, start=None):
        """t : time index (1-D, same units as the periods). y : response.
        X : optional features, array (n, p) or DataFrame of numbers, one row per time. Their
        effect is added to the cycles and the level: units grown as in Twist(hidden="auto"), with
        their number (possibly none) chosen by forecasts from four rolling origins, see
        twist/features.py. Forecasts then need the features at the new times.
        start : optional natural parameters (layout of get_params) to start every restart from;
        its periods and multipliers must match the model's. The features do not use it."""
        if start is not None and self.auto:
            self._set_terms(np.asarray(start["N"]).astype(int).tolist())
        if start is not None and (list(map(float, start["m"])) != self.periods
                                  or np.asarray(start["N"]).tolist() != self.multipliers):
            raise ValueError("start must have the model's periods and multipliers")
        t, y = (np.asarray(v, dtype=float).ravel() for v in (t, y))
        X = None if X is None else self._columns(X, t)
        seen = np.isfinite(y)          # missing values are dropped: a gap in the times
        t, y, X = t[seen], y[seen], None if X is None else X[seen]
        self.features_ = None
        self._fit_cycles(t, y, start)
        return self if X is None else self._fit_features(t, y, X, start)

    def _fit_cycles(self, t, y, start):
        if self.auto and start is None:
            return self._fit_auto(t, y)
        self._start = start
        return self._fit_with_level(t, y)

    # ------------------------------------------------------------ features
    @staticmethod
    def _columns(X, t):
        X = np.asarray(X, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        if len(X) != np.size(t) or X.shape[1] == 0:
            raise ValueError("X needs one row for every time and at least one column")
        return X

    def _waves(self, t):
        """Sines and cosines of the terms, the columns of the head."""
        with torch.no_grad():
            return design(self.net_(self._prep(t))).numpy()[:, 1:]

    def _span_of(self, t, y):
        return None if self.level in (None, "diff") else self._default_span(t, y) if self.span is None else self.span

    def _lambda(self):
        """lambda of the Whittaker level in the features: that of the fit of the cycles, held
        fixed (the estimator of Robinson and Speckman needs one linear smoother); (lambda,
        lambda2) with trend='local'."""
        if self.level != "whittaker":
            return None
        if self.trend == "local":
            return self.level_["lambda"], self.level_["lambda2"]
        return self.level_["lambda"]

    def _fit_features(self, t, y, X, start):
        def joint(number=0, theta=None):
            j = Joint(t, y, X, self._waves(t), self.ridge, self.level, self._span_of(t, y), self._lambda(),
                      self.trend)
            if theta is not None:
                j.units.theta = theta
                j.units.train()
            for _ in range(number):
                j.units.grow()
            return j
        mse = choose_number(t, y, X, self._waves(t), self.ridge, self.level, self._span_of, max(self.periods),
                            self._lambda(), self.trend)
        number = int(np.argmin(mse))
        j = joint(number)
        if number:          # the cycles without the features could imitate them: once more without them
            c = j.units.coefficients()[1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)                # given the first time
                self._fit_cycles(t, y - Units.waves(Units.phases(j.units.theta, j.units.x)) @ c, start)
            j = joint(theta=j.units.theta)
        c0, c, extra = j.units.coefficients()
        theta = j.units.theta
        self.features_ = {"eps": EPS, "feat_lo": j.lo, "feat_hi": j.hi, "w": theta[:, :-1], "d": np.exp(theta[:, -1]),
                          "a": c[:number], "e": c[number:]}
        self.coef_ = torch.tensor(np.r_[c0 if self.level is None else 0.0, extra], dtype=DTYPE)
        rest = y - j.effects()
        if self.level is None:
            self.level_ = None
        elif self.level == "diff":
            order = np.argsort(t, kind="stable")
            self.level_ = {"method": "diff", "t": t[order], "values": rest[order]}
        else:
            self.level_ = {"method": self.level, "span": float(j.span), "t": j.times, "values": j.smooth(rest)}
            if j.lam is not None:
                self.level_["lambda"] = float(j.lam[0] if self.trend == "local" else j.lam)
            if self.trend is not None:
                self.level_.update(trend=self.trend, slope=float(j.slope(rest)))
                if self.trend == "local":
                    self.level_["lambda2"] = float(j.lam[1])
        rest = j.units.change(rest)                             # for differences without the drift
        self.diagnostics_["mse"] = float(np.mean((rest - (0.0 if j.span else c0)) ** 2))
        self.diagnostics_.setdefault("search", {})["features"] = mse
        return self

    def _feature_waves(self, t, X):
        """None for a model without features."""
        F = self.features_
        if F is None:
            if X is not None:
                raise ValueError("the model was fitted without features")
            return None
        if X is None:
            raise ValueError("the model was fitted with features: give X at these times")
        X = self._columns(X, t)
        if X.shape[1] != len(F["feat_lo"]):
            raise ValueError(f"X needs {len(F['feat_lo'])} columns")
        theta = np.column_stack([F["w"], np.log(F["d"])])
        return Units.waves(Units.phases(theta, angles(X, F["feat_lo"], F["feat_hi"], F["eps"])))

    def feature_effect(self, X):
        """What the features add to the forecasts, up to a constant."""
        X = np.asarray(X, dtype=float)
        return self._feature_waves(np.zeros(len(X)), X) @ np.r_[self.features_["a"], self.features_["e"]]

    def _set_terms(self, multipliers):
        self.multipliers = multipliers
        self.term_labels = [{c: n for c, n in enumerate(row) if n} for row in multipliers]

    def _fit_auto(self, t, y):
        def level_of(t, z):
            if self.level in (None, "diff"):
                return np.zeros(len(z)), 0.0
            span = self._default_span(t, z) if self.span is None else self.span
            times, values, record = self._smooth(t, z, span)
            return np.interp(t, times, values), record.get("slope", 0.0)
        path, record = choose_terms(self, t, y, level_of)
        if record["mse"] is None:
            warnings.warn("harmonics='auto' needs more than three of the longest cycles: one harmonic "
                          "per cycle is used", stacklevel=3)
        self._set_terms(path.terms)
        C, K, kept = len(self.periods), len(path.terms), (self.n_restarts, self.n_steps)
        self._start = {"warp": self.warp, "m": self.periods, "N": path.terms,
                       "t0": path.theta[:C] * np.array(self.periods),
                       self._shape_key(self.warp): np.exp(path.theta[C:]),
                       "c0": 0.0, "a": np.zeros(K), "e": np.zeros(K)}
        try:                          # the search has trained the warps: only the polish is left
            self.n_restarts, self.n_steps = 1, 0
            self._fit_with_level(t, y)
        finally:
            self.n_restarts, self.n_steps = kept
        self.diagnostics_["search"] = record
        return self

    # ------------------------------------------------------------ level
    def _default_span(self, t, y):
        return default_span(self.level, self.periods, t)

    def _fit_with_level(self, t, y):
        """Fit the network to y less its level. With a smoother: smooth y, fit, smooth y less the
        network and solve the head again. The first level still contains a part of the cycles,
        above all at the end of the sample. Training again was no better
        (verification/seasonal_level.py)."""
        y = np.asarray(y, dtype=float).ravel()
        self.level_ = None
        prep = self._prep(t)
        if self.level is None:
            return self._fit_to(prep, y)
        if self.level == "diff":
            # y(t) - y(t-1) = drift + g(t) - g(t-1), g the network
            now, before = neighbours(t)
            prep["pairs"] = torch.as_tensor(now), torch.as_tensor(before)
            self._fit_to(prep, y[now] - y[before])
            self.coef_[0] = 0.0                                        # no drift: a flat level
            order = np.argsort(t, kind="stable")
            self.level_ = {"method": "diff", "t": t[order],
                           "values": (y - self._predict_prepared(prep))[order]}
            return self
        span = self._default_span(t, y) if self.span is None else self.span
        times, values, _ = self._smooth(t, y, span)
        self._fit_to(prep, y - np.interp(t, times, values))
        times, values, record = self._smooth(t, y - self._predict_prepared(prep), span)
        rest = y - np.interp(t, times, values)
        self._refit_head_prepared(prep, rest)
        self.diagnostics_["mse"] = float(np.mean((rest - self._predict_prepared(prep)) ** 2))
        self.level_ = {"method": self.level, "span": float(span), "t": times, "values": values, **record}
        return self

    def _smooth(self, t, z, span):
        """(times, level at the times, what to record): lambda by REML with 'whittaker', the
        harmonics of the periods as fixed effects; with a trend also its slope."""
        if self.level == "whittaker":
            return fit_level(t, z, self.trend, periods=self.periods)
        return (*smooth(self.level, t, z, span), {})

    def _add_level(self, t, fitted):
        """The level at t plus the network. The level is flat outside the sample (after it, it
        follows level_["slope"] with a trend); with differences it is y less the network at the
        observation before t."""
        level = self.level_
        if level is None:
            return fitted
        t = np.asarray(t, dtype=float).ravel()
        if level["method"] == "diff":
            return last_before(t, level["t"], level["values"]) + fitted
        return extend(t, level["t"], level["values"], level.get("slope", 0.0)) + fitted

    def _less_level(self, t, y):
        level = self.level_
        if level is None:
            return y
        if level["method"] == "diff":
            raise ValueError("refit_head is not available with level='diff'")
        return np.asarray(y, dtype=float).ravel() - extend(np.asarray(t, dtype=float).ravel(),
                                                           level["t"], level["values"], level.get("slope", 0.0))

    def _level_params(self):
        return {} if self.level_ is None else {"level": dict(self.level_)}

    def _set_level(self, params):
        self.level_ = params.get("level")
        self.level = None if self.level_ is None else self.level_["method"]
        self.trend = None if self.level_ is None else self.level_.get("trend")

    def predict(self, t, X=None):
        """X : the features at the times t, if the model was fitted with features."""
        t = np.asarray(t, dtype=float).ravel()
        fitted, W = self._predict_prepared(self._prep(t)), self._feature_waves(t, X)
        if W is not None:
            fitted = fitted + W @ np.r_[self.features_["a"], self.features_["e"]]
        return self._add_level(t, fitted)

    def refit_head(self, t, y, X=None):
        """Re-solve c_0, a, e (and those of the features) by ridge least squares on (t, y, X),
        clocks and feature units unchanged."""
        t, y = (np.asarray(v, dtype=float).ravel() for v in (t, y))
        seen = np.isfinite(y)
        X = None if X is None else self._columns(X, t)[seen]
        t, rest = t[seen], self._less_level(t[seen], y[seen])
        if self._feature_waves(t, X) is None:
            return self._refit_head_prepared(self._prep(t), rest)
        F = self.features_
        u = Units(angles(self._columns(X, t), F["feat_lo"], F["feat_hi"], F["eps"]), rest, RIDGE, self._waves(t), self.ridge)
        u.theta = np.column_stack([F["w"], np.log(F["d"])])
        u.solve()
        c0, c, extra = u.coefficients()
        self.features_ = dict(F, a=c[:len(c) // 2], e=c[len(c) // 2:])
        self.coef_ = torch.tensor(np.r_[c0, extra], dtype=DTYPE)
        return self

    def hidden_values(self, t=None):
        prep = self._prep_train if t is None else self._prep(t)
        with torch.no_grad():
            return [h.numpy() for h in self.net_.hidden_values(prep)]

    def phases(self, t=None):
        return self.hidden_values(t)[-1]

    def get_params(self):
        net = self.net_
        out = {"warp": net.warp, "m": net.m.numpy().copy(), "t0": net.t0().detach().numpy().copy(),
               self._shape_key(net.warp): net.exponents().detach().numpy().copy(),
               "N": net.N.numpy().astype(int)}
        out.update(self._head_dict())
        out.update(self._level_params())
        if self.features_ is not None:
            out["features"] = dict(self.features_)
        return out

    def set_params(self, params):
        """Load natural parameter values (the layout of get_params)."""
        N = np.asarray(params["N"])
        self.periods = [float(m) for m in params["m"]]
        self._set_terms(N.astype(int).tolist())
        self.auto = False
        self.warp = params.get("warp", "power")
        self.net_ = self._net_from_params(params)
        self._set_head(params)
        self._set_level(params)
        self.features_ = params.get("features")
        return self

    @staticmethod
    def _shape_key(warp):
        return "k" if warp == "tan" else "d"

    def _net_from_params(self, params):
        N = np.asarray(params["N"])
        warp = params.get("warp", "power")
        if warp != self.warp:
            raise ValueError(f"params are for warp {warp!r}, the model has warp {self.warp!r}")
        key = self._shape_key(warp)
        if not np.all(N == np.round(N)):
            raise ValueError("multipliers N must be whole numbers")
        if not np.all(np.asarray(params[key]) > 0) or not np.all(np.asarray(params["m"]) > 0):
            raise ValueError(f"shape parameters {key} and periods m must be positive")
        net = SeasonalNet([float(m) for m in params["m"]], np.asarray(params["N"]).astype(int).tolist(),
                          self.shift_units, warp)
        net.set_t0(params["t0"])
        with torch.no_grad():
            net.delta.copy_(torch.log(torch.as_tensor(np.asarray(params[key], dtype=float), dtype=DTYPE)))
        return net

    def report(self):
        out = self.get_params()
        out.update({"periods": self.periods, "exponents": out[self._shape_key(self.warp)], "terms": self.term_labels,
                    "diagnostics": getattr(self, "diagnostics_", None)})
        return out
