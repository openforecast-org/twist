# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TWIST for time series: warped calendar clocks with whole-number harmonics."""

import copy
import math
import warnings
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .base import _TwistBase
from .features import EPS, RIDGE, Joint, choose_number
from .growth import Units
from .hidden import HiddenLayer, NodeTraining, default_harmonics, parse_hidden, signal_rows
from .layers import DTYPE, TWO_PI, angles, design
from .level import (extend, fit_level, last_before, neighbours, public_level, resolve_level, ses_fit,
                    smooth, stl_window)
from .search import choose_terms, linear_time, parse_harmonics, slope_factor, trend_clock


def _warp(u, d):
    """u ** d for u in [0, 1 + ...), with 0 ** d = 0 exactly (no floor: u = 0 is legitimate)."""
    pos = u > 0
    return torch.where(pos, torch.exp(d * torch.log(torch.where(pos, u, torch.ones_like(u)))),
                       torch.zeros_like(u))


def _warp_tan(psi, k):
    """psi' = atan(k tan(psi)), from -pi/2 to pi/2 over one cycle (psi from -pi/2 to pi/2), and
    continued beyond it: psi + pi gives psi' + pi. The slope is k at psi = 0 and 1/k at +-pi/2.

    Computed as atan2(k sin(r), cos(r)) with r = psi less the nearest whole number of cycles
    (each is pi), which is the same function without evaluating tan at its pole."""
    whole = math.pi * torch.round(psi / math.pi)
    r = psi - whole
    return whole + torch.atan2(k * torch.sin(r), torch.cos(r))


def _clock_tan(v, k):
    """The tan warp of a clock counted in cycles, v = psi / pi: psi' / pi."""
    return _warp_tan(math.pi * v, k) / math.pi


WARPS = {"power": _warp, "tan": _clock_tan}
TAN_START_K = 0.5          # starting shape of the tan warp in every restart (see _build)


class SeasonalNet(nn.Module):
    """Layer 1: the warped clocks; the shape (k or d) is exp(delta).
    warp "tan": psi = pi (t + t0) / m and psi' = atan(k tan(psi)), one cycle being pi;
    warp "power": u ** d with u = ((t + t0) mod m) / m.
    Layer 2: g_k = sum_c N_kc * 2 psi'_c ("tan") or 2 pi * sum_c N_kc * u_c ** d_c ("power"),
    N whole numbers (fixed), no offset (the head's sine-cosine pair absorbs the phase).
    The code holds every clock in cycles, psi' / pi for "tan", so that g = 2 pi N clocks for both.

    trend = (M, start, end) (smoother="twist"): one more clock, the last, at
    u = (min(t, end) - start) / M, neither shifted nor wrapped and not warped (d = 1 whatever
    warp is), frozen at end (the last training time); N has a column for it, delta does not."""

    def __init__(self, periods, multipliers, shift_units="period", warp="power", trend=None):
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
        self.has_trend = trend is not None
        if self.has_trend:
            self.register_buffer("trend", torch.tensor([float(v) for v in trend], dtype=DTYPE))
        self.delta = nn.Parameter(torch.zeros(C, dtype=DTYPE))

    def exponents(self):
        return torch.exp(self.delta)

    def t0(self):
        """Start shifts in time units."""
        return self.phi * self.shift_scale

    @torch.no_grad()
    def set_t0(self, t0):
        self.phi.copy_(torch.as_tensor(np.asarray(t0, dtype=float), dtype=DTYPE) / self.shift_scale)

    def _in_cycle(self, shifted):
        """Position in the cycle of the shifted times t + t0, in cycles: from 0 to 1 for "power",
        from -1/2 to 1/2 for "tan" (psi / pi less whole cycles, which change no phase)."""
        u = torch.remainder(shifted, self.m) / self.m
        return u - torch.round(u) if self.warp == "tan" else u

    def positions(self, t):
        u = self._in_cycle(t[:, None] + self.t0())
        if self.has_trend:
            u = torch.cat([u, ((torch.clamp(t, max=self.trend[2]) - self.trend[1]) / self.trend[0])[:, None]], dim=1)
        return u

    def _warped(self, u, d):
        if not self.has_trend:
            return self._warp(u, d)
        return torch.cat([self._warp(u[:, :-1], d), torch.clamp(u[:, -1:], min=0.0)], dim=1)

    def clocks(self, t):
        return self._warped(self.positions(t), self.exponents())

    def hidden_values(self, prep):
        c = self.clocks(prep["t"])
        return [c, TWO_PI * c @ self.N.T]

    def forward(self, prep):
        return self.hidden_values(prep)[-1]

    def cos_means(self):
        """Mean of the cosine of every term over whole cycles, which the design subtracts with warp
        "tan"; None with "power" (not centred). exp(2 i psi') is a Moebius map of exp(2 i psi)
        and analytic inside the unit circle, so its n-th power has the mean rho^|n|,
        rho = (1 - k) / (1 + k), whatever the shift: the cosine has this mean, the sine 0. A cross
        term has the product of the means of its clocks, its mean over independent phases. The
        terms of the trend clock are not centred (0)."""
        if self.warp != "tan":
            return None
        N = self.N[:, :len(self.m)]
        rho = -torch.tanh(self.delta / 2)                      # (1 - k) / (1 + k), k = exp(delta)
        return torch.where((N != 0).any(dim=1), torch.prod(rho ** N.abs(), dim=1), torch.zeros((), dtype=DTYPE))

    def phase_steps(self, prep, create_graph=False):
        """Phase advance between consecutive time points, measured inside the current cycle
        (the 2 pi * n jumps at cycle boundaries are not aliasing and are excluded)."""
        t = prep["t"][prep["order"]]
        dt = t[1:] - t[:-1]
        u = self.positions(t[:-1])
        m = torch.cat([self.m, self.trend[:1]]) if self.has_trend else self.m
        u_next = u + dt[:, None] / m
        d = self.exponents()
        return TWO_PI * (self._warped(u_next, d) - self._warped(u, d)) @ self.N.T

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


def parse_clocks(n_periods, harmonics, cross_terms, twist):
    """(searched, harmonics for build_multipliers) as parse_harmonics; with twist
    (smoother='twist') one more clock, the trend clock, last: its entry of the list, 'auto' when
    the list has one entry per period or harmonics is an int; as 'auto' it starts without
    harmonics. Cross terms with the trend clock are not available."""
    if not twist:
        return parse_harmonics(n_periods, harmonics)
    if any(int(c) == n_periods for term in cross_terms for c in dict(term)):
        raise ValueError("cross terms with the trend clock are not available")
    if isinstance(harmonics, Integral):
        harmonics = [harmonics] * n_periods + ["auto"]
    elif not isinstance(harmonics, str):
        harmonics = list(harmonics) + (["auto"] if len(harmonics) == n_periods else [])
    searched, given = parse_harmonics(n_periods + 1, harmonics)
    given = list(given) if isinstance(given, (list, tuple)) else [given] * (n_periods + 1)
    if searched[n_periods]:
        given[n_periods] = 0
    return searched, given


def start_shifts(periods, n_restarts, seed, off_grid, t, warp):
    """Starting t0 of every restart (R x clocks), evenly spread over each cycle (see TwistTS):
    between 0 and m for "power", between -m/2 and m/2 for "tan"."""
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
    return t0 - m / 2 if warp == "tan" else t0        # "tan": the cycle is centred on psi = 0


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
    harmonics : 'auto', int, or one entry per clock: an int, a list of ints or 'auto'
        Whole-number multipliers for each clock alone: 3 means 1, 2, 3. 'auto' (default): fit chooses the
        harmonics and cross terms (next to those in cross_terms) by their forecasts of the next
        longest cycle from four rolling origins, see twist/search.py. A list such as
        ['auto', 'auto', 3] searches the clocks marked 'auto' and keeps the others as given, in
        every fit of the search; cross terms are searched among the searched clocks only, and the
        origins use the longest searched cycle. Every searched period needs more than three cycles
        in the sample (ValueError otherwise: give its harmonics). The trace is in
        diagnostics_["search"]. fit(start=...) takes the structure of start instead.
        With smoother='twist' the trend clock is one more clock, the last: a list may have one
        more entry for it (a number K, 0 for none, a list of harmonics, or 'auto'); without that
        entry (an int, or one entry per period) its harmonics are 'auto'. See smoother.
    cross_terms : list of dicts {clock_index: multiplier}
        Terms combining clocks, e.g. [{0: 1, 1: 1}, {0: 1, 1: -1}].
        Every term gives one phase, which enters the head as a sine-cosine pair.
    off_grid : bool
        Restart r of R starts clock c at t0 = m_c * (q_c(r) + 0.5) / R: evenly spread over
        the cycle, in an order q_c shuffled independently per clock (the first clock in
        order), so that several clocks are not moved in lockstep; with warp='tan' less m_c / 2, so
        that the starts lie between -m_c / 2 and m_c / 2. off_grid=True moves any start that puts a
        sampled time exactly on a cycle boundary by half a sampling step.
    warp : 'tan' (the default since 0.36.0) or 'power'
        The clock warp. 'tan': psi' = atan(k tan(psi)) with psi = pi (t + t0) / m, one cycle being
        pi; harmonic n is the sine and cosine of 2 n psi'. It is smooth everywhere. At t = -t0 (and
        every m later) psi' moves k times as fast as psi, half a period away 1/k times: k < 1
        stretches the cycle most at t = -t0, k > 1 half a period away. 'power': w = u ** d with
        u = ((t + t0) mod m) / m, which has slope 0 or infinity at the start of a cycle and d at
        its end, so the fit has a kink at every cycle boundary for d != 1. The tan warp with k and
        shift t0 fits exactly as the warp with 1/k and shift t0 + m/2, so k and t0 are identified
        only up to that swap. Restarts of the tan warp start at k = 1/2 (at k = 1 they would all
        start at the same function; with fix_exponents=True the warp is held at k = 1); those of
        the power warp at d = 1. get_params gives the shape as "d" or "k" accordingly.
        With 'tan' the waves of the cycles are centred (0.37.0): their mean over whole cycles,
        rho ** n with rho = (1 - k) / (1 + k) for the cosine of harmonic n and 0 for the sine, is
        subtracted, so c0 is the mean level and the cycles average to zero. With 'power' they are
        not centred, and c0 also carries minus the mean of the cycles.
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
    smoother : 'theta' (the default), 'ses', 'theta_msoe', 'drift', 'local', 'whittaker', 'lowess', 'supsmu', 'ma', 'rw', 'twist' or None
        How the non-seasonal component (the level or trend, as in STL) is estimated and
        extrapolated: y = level + network. y is smoothed, the network is fitted to the rest, y
        less the network is smoothed, and the head is solved once more (no training). Values:

        * 'theta' (default, 0.31.0): theta in single-source-of-error form (Hyndman & Billah
          2003): SES with drift, ETS(A,N,N) with the drift column and harmonic columns (before
          training the REML-type set with at most m_1 / 2 harmonics, m_1 the shortest period,
          then the model's own waves) as regressors,
          alpha by the one-step MSE; forecasts with half the GLS drift. Gaps: no update at a
          missing time. level_["alpha"].
        * 'ses': the same without the drift: flat forecasts from the last SES level.
        * 'theta_msoe': the 'theta' of 0.30.x and before: Whittaker level (local level model
          with drift, lambda by REML); forecasts with half the GLS drift.
        * 'drift': the Whittaker level of 'theta_msoe'; forecasts with the full GLS drift.
        * 'local': Harvey's local linear trend; forecasts with the smoothed last slope.
        * 'whittaker': flat; the smoother of the local level model, lambda by REML.
        * 'lowess': the lowess of the greybox package.
        * 'supsmu': the super smoother of the greybox package.
        * 'ma': centred moving average of one period (2 x m for even m).
        * 'rw': random walk, the level is the last observation: the changes of y are fitted by
          the changes of the network (TwistTS only).
        * 'twist': no smoother: y = a + b t + trend clock + cycles. a and b are unpenalised
          columns of the head; the trend clock has period M = 2 n (n the length of the sample
          in time units, of each training sample in the search), starts at the first time
          (not trained), is not warped (d = 1, whatever warp is) and enters the head with
          harmonics 1..K, K at most K_max = 2 n / max(periods) - 2 (Rayleigh,
          twist.search.trend_clock). The clock is frozen at the last training time: forecasts
          hold the trend waves at their last value and continue a + b t, with the slope times
          the factor of trend_slope. Not with features X. level_ holds start, M, K_max, end and
          d (1); get_params()["b"] the slope per unit of t, "c0" the value of a + b t at start.
        * None: no level.

        level_["lambda"] is the last lambda of the Whittaker smoothers, level_["slope"] the slope
        (per unit of t) of the forecasts; the internal (method, trend) pair is
        twist.level.SMOOTHERS. See docs/details.md.
    trend_slope : 'full' (default) or 'half'
        smoother='twist' only: the forecasts continue the line with b or b / 2 (theta-style,
        Hyndman & Billah 2003, IJF 19(2)) past the last training time; the fit is the same.
    span : float or None
        Width of the smoother's window in units of the time index. None: from the longest
        period, as the trend window of R's stl(s.window="periodic") for lowess (the next odd
        number of observations from 1.5 periods), and one period for supsmu and ma. Not used
        by whittaker and ses.
    hidden : None (default), 'clocks', int or a tuple of one int
        A hidden layer above layer 1: so many nodes g(w'x), x the sines and cosines of
        harmonics of every cycle, next to the waves in the head. It lets the shape of one cycle follow
        another, for example the daily profile through the year. 'clocks': as many nodes as periods.
        Layer 1 is fitted first, as with hidden=None, and then held; so is the alpha of its level. A
        cycle that layer 1 has no harmonics of (0 in harmonics, for a year seen fewer than four times) is
        left out of that fit and enters the hidden layer with its clock not warped. Needs two
        periods or more and smoother 'theta', 'ses' or None; not with features X. See
        twist/hidden.py.
    activation : 'square' (default), 'power' or 'tan'
        g of the nodes. 'square': s ** 2, w of length 1. 'power': (1 + s) ** d. 'tan':
        (2 / pi) atan(k tan(pi s / 2) + c). With the last two sum |w_i| is below 1, and d, or k
        and c, are learned. Only 'square' has been evaluated on forecasts.
    hidden_harmonics : None (default), int or one int per period
        The harmonics 1, 2, ... of every cycle in x; they enter the head too. None: up to 4 per cycle,
        2 for the longest, fewer for a cycle close to the next shorter one (twist.hidden.default_harmonics).
    hidden_starts : int
        The nodes are trained from so many starts, together, and the forecasts are averaged over them.
    Training parameters (ridge, lr, n_steps, clip, n_restarts, seed, lambda_exponent,
    alias_penalty, fix_exponents, lbfgs, lbfgs_iter) are as for twist.Twist. There is no
    stage 1 here: the exponents and shifts are the only trained parameters (the head is
    solved), so holding them fixed would leave nothing to train; stage1_fraction is ignored.
    """

    def __init__(self, periods=(24,), harmonics="auto", cross_terms=(), off_grid=False,
                 shift_units="period", warp="tan", screen_steps=200, n_finish=2,
                 smoother="theta", span=None, trend_slope="full", hidden=None, activation="square",
                 hidden_harmonics=None, hidden_starts=4, **train_kw):
        super().__init__(screen_steps=screen_steps, n_finish=n_finish, **train_kw)
        self._method, self.trend = resolve_level(smoother)
        self.trend_slope = trend_slope
        slope_factor(trend_slope)
        if span is not None and not span > 0:
            raise ValueError("span must be positive")
        if span is not None and self._method in ("whittaker", "ses"):
            raise ValueError(f"span is not used with smoother={smoother!r}: its lambda or alpha is estimated")
        self.smoother, self.span = smoother, span
        self.periods = [float(p) for p in periods]
        self.harmonics = harmonics
        self.searched, given = parse_clocks(len(self.periods), harmonics, cross_terms, self._method == "twist")
        self.auto = any(self.searched)
        self.multipliers, self.term_labels = build_multipliers(len(self.searched), given, cross_terms)
        self.fixed_terms = self.multipliers         # where the search of 'auto' starts
        self._trend = None                          # smoother='twist': start, M, K_max at fit
        self.off_grid = off_grid
        self.shift_units = shift_units
        if warp not in WARPS:
            raise ValueError(f"warp must be one of {sorted(WARPS)}")
        self.warp = warp
        self.hidden = parse_hidden(hidden, len(self.periods), activation, hidden_harmonics, hidden_starts)
        if self.hidden is not None and self._method not in ("ses", None):
            raise ValueError(f"a hidden layer needs smoother 'theta', 'ses' or None, not {smoother!r}")
        self.activation, self.hidden_harmonics, self.hidden_starts = activation, hidden_harmonics, hidden_starts
        self.hidden_ = None                         # the fitted HiddenLayer

    def _trend_tuple(self):
        trend = getattr(self, "_trend", None)
        return None if trend is None else (trend["M"], trend["start"], trend["end"])

    def _build(self, rng, prep, restart=0):
        if getattr(self, "_start", None) is not None:
            return self._net_from_params(self._start, self._trend_tuple())
        net = SeasonalNet(self.periods, self.multipliers, self.shift_units, self.warp, self._trend_tuple())
        net.set_t0(self.start_shifts(prep["t"].numpy())[restart])
        if self.warp == "tan" and self.fix_exponents is not True:       # held: at the identity, k = 1
            # At k = 1 the tan warp is the identity and the head absorbs any shift, so every
            # restart would start at the same function and, to first order, follow the same
            # path (log k and the shift act as polar coordinates of one first harmonic).
            # Starting at k = 1/2 makes the spread shifts give different starts; since
            # (k, t0) fits as (1/k, t0 + m/2), this covers k > 1 as well.
            with torch.no_grad():
                net.delta[:len(self.periods)].fill_(math.log(TAN_START_K))   # not the trend clock
        return net

    def start_shifts(self, t):
        """Starting t0 of every restart (R x clocks), evenly spread over each cycle."""
        return start_shifts(self.periods, self.n_restarts, self.seed, self.off_grid, t, self.warp)

    def _restart_summary(self, net):
        return {"exponents": net.exponents().detach().numpy().copy(),
                "t0": net.t0().detach().numpy().copy()}

    def _prep(self, t):
        t = np.asarray(t, dtype=float).ravel()
        prep = {"t": torch.tensor(t, dtype=DTYPE), "order": torch.as_tensor(np.argsort(t, kind="stable"))}
        trend = getattr(self, "_trend", None)
        if trend is not None:          # the column of b: time on the trend clock (slope factor after the end)
            prep["linear"] = torch.tensor(linear_time(t, trend, slope_factor(self.trend_slope)), dtype=DTYPE)
        return prep

    # ------------------------------------------------------------ public API
    def fit(self, t, y, X=None, start=None):
        """t : time index (1-D, same units as the periods). y : response.
        X : optional features, array (n, p) or DataFrame of numbers, one row per time. Their
        effect is added to the cycles and the level: units grown as in Twist(hidden="auto"), with
        their number (possibly none) chosen by forecasts from four rolling origins, see
        twist/features.py. Forecasts then need the features at the new times.
        start : optional natural parameters (layout of get_params) to start every restart from;
        its periods and multipliers must match the model's. The features do not use it.
        With smoother='twist': no X (ValueError); the trend clock is set from t.
        With a hidden layer: no X (ValueError); start is for layer 1."""
        if self.hidden is not None:
            if X is not None:
                raise ValueError("a hidden layer does not go with features X: fit without X, or with hidden=None")
            return self._fit_hidden(t, y, start)
        if self._method == "twist" and X is not None:
            raise ValueError("smoother='twist' does not take features X: fit without X, or use another smoother")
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
        if self._method == "twist":
            self._set_trend(t)
        self._fit_cycles(t, y, start)
        return self if X is None else self._fit_features(t, y, X, start)

    def _set_trend(self, t):
        """The trend clock of smoother='twist' for the times t; ValueError when a given number of
        trend harmonics is above K_max."""
        start, M, kmax = trend_clock(t, self.periods)
        given = max((row[-1] for row in self.fixed_terms), default=0)
        if given > kmax:
            raise ValueError(f"{given} harmonics of the trend clock are above its limit K_max = {kmax} "
                             f"(2 n / max(periods) - 2 with n = {M / 2:g}; Rayleigh resolution, see "
                             "twist.search.trend_clock): give at most K_max, or 'auto'")
        self._trend = {"start": start, "M": M, "K_max": kmax, "end": float(np.max(t))}

    def _trend_level(self):
        """level_ of smoother='twist': the trend clock (d = 1: it is not warped)."""
        return {"method": "twist", **self._trend, "d": 1.0}

    def _fit_cycles(self, t, y, start):
        if self.auto and start is None:
            return self._fit_auto(t, y)
        self._start = start
        return self._fit_with_level(t, y)

    def _cos_means(self, net):
        return net.cos_means()

    # ------------------------------------------------------------ features
    @staticmethod
    def _columns(X, t):
        X = np.asarray(X, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        if len(X) != np.size(t) or X.shape[1] == 0:
            raise ValueError("X needs one row for every time and at least one column")
        return X

    def _waves(self, t):
        """Sines and cosines of the terms, the columns of the head (centred with warp="tan")."""
        with torch.no_grad():
            return design(self.net_(self._prep(t)), cos_means=self._cos_means(self.net_)).numpy()[:, 1:]

    def _span_of(self, t, y):
        return None if self._method in (None, "diff") else self._default_span(t, y) if self.span is None else self.span

    def _lambda(self):
        """lambda of the Whittaker level in the features: that of the fit of the cycles, held
        fixed (the estimator of Robinson and Speckman needs one linear smoother); (lambda,
        lambda2) with trend='local'."""
        if self._method == "ses":
            return self.level_["alpha"]
        if self._method != "whittaker":
            return None
        if self.trend == "local":
            return self.level_["lambda"], self.level_["lambda2"]
        return self.level_["lambda"]

    def _fit_features(self, t, y, X, start):
        def joint(number=0, theta=None):
            j = Joint(t, y, X, self._waves(t), self.ridge, self._method, self._span_of(t, y), self._lambda(),
                      self.trend)
            if theta is not None:
                j.units.theta = theta
                j.units.train()
            for _ in range(number):
                j.units.grow()
            return j
        mse = choose_number(t, y, X, self._waves(t), self.ridge, self._method, self._span_of, max(self.periods),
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
        self.coef_ = torch.tensor(np.r_[c0 if self._method is None else 0.0, extra], dtype=DTYPE)
        rest = y - j.effects()
        if self._method is None:
            self.level_ = None
        elif self._method == "diff":
            order = np.argsort(t, kind="stable")
            self.level_ = {"method": "diff", "t": t[order], "values": rest[order]}
        else:
            self.level_ = {"method": self._method, "span": float(j.span), "t": j.times, "values": j.smooth(rest)}
            if j.lam is not None:
                key = "alpha" if self._method == "ses" else "lambda"
                self.level_[key] = float(j.lam[0] if self.trend == "local" else j.lam)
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
            if self._method in (None, "diff", "twist"):
                return np.zeros(len(z)), 0.0
            span = self._default_span(t, z) if self.span is None else self.span
            times, values, record = self._smooth(t, z, span)
            return np.interp(t, times, values), record.get("slope", 0.0)
        path, record = choose_terms(self, t, y, level_of)
        self._set_terms(path.terms)
        C, K, kept = len(self.periods), len(path.terms), (self.n_restarts, self.n_steps)
        self._start = {"warp": self.warp, "m": self.periods, "N": path.terms,
                       "t0": path.theta[:C] * np.array(self.periods),
                       self._shape_key(self.warp): np.exp(path.theta[C:2 * C]),
                       "c0": 0.0, "a": np.zeros(K), "e": np.zeros(K)}
        if self._trend is not None:
            self._start["level"] = {"method": "twist", **self._trend, "d": 1.0}
        try:                          # the search has trained the warps: only the polish is left
            self.n_restarts, self.n_steps = 1, 0
            self._fit_with_level(t, y)
        finally:
            self.n_restarts, self.n_steps = kept
        self.diagnostics_["search"] = record
        return self

    # ------------------------------------------------------------ hidden layer
    def _layer_one(self, N):
        """(this model without the hidden layer and without its idle clocks, the places of the others). Idle:
        no harmonics in N and none searched."""
        on = [c for c, s in enumerate(self.searched) if s or any(row[c] for row in N)]
        if not on:
            raise ValueError("layer 1 has no harmonics: give at least one period harmonics")
        first = copy.copy(self)
        first.hidden, first.hidden_ = None, None
        first.periods, first.searched = [self.periods[c] for c in on], [self.searched[c] for c in on]
        if isinstance(self.harmonics, (list, tuple)):
            first.harmonics = [self.harmonics[c] for c in on]
        first.fixed_terms = [[row[c] for c in on] for row in self.fixed_terms]
        first._set_terms(first.fixed_terms)
        return first, on

    def _fit_hidden(self, t, y, start):
        """Layer 1 by the ordinary fit; then the nodes, from all starts together, at its clocks and
        alpha; then the level of y less the seasonal part averaged over the starts."""
        t, y = (np.asarray(v, dtype=float).ravel() for v in (t, y))
        seen = np.isfinite(y)
        t, y = t[seen], y[seen]
        if start is not None:                       # its terms of layer 1, without those added for the nodes
            N = np.asarray(start["N"]).astype(int)
            N = N[:start["hidden"]["own"]] if "hidden" in start else N
            if list(map(float, start["m"])) != self.periods or not self.auto and N.tolist() != self.fixed_terms:
                raise ValueError("start must have the model's periods and multipliers")
        first, on = self._layer_one(self.fixed_terms if start is None else N.tolist())
        if start is not None:
            start = {**start, "N": N[:, on], **{k: np.asarray(start[k])[on] for k in ("m", "t0", self._shape_key(self.warp))}}
        first.fit(t, y, start=start)
        for name in ("runs_", "best_restart_", "y_mean_", "y_sd_", "features_", "diagnostics_", "level_", "_start"):
            setattr(self, name, getattr(first, name))

        own = [[row[on.index(c)] if c in on else 0 for c in range(len(self.periods))] for row in first.multipliers]
        H = self.hidden_harmonics
        if H is None:
            H = default_harmonics(self.periods, float(np.median(np.diff(np.unique(t)))))
        rows = signal_rows([H] * len(self.periods) if isinstance(H, Integral) else H)
        self._set_terms(own + [row for row in rows if row not in own])
        self.net_ = SeasonalNet(self.periods, self.multipliers, self.shift_units, self.warp)   # idle clocks: not warped
        with torch.no_grad():
            self.net_.phi[on], self.net_.delta[on] = first.net_.phi, first.net_.delta
        self._prep_train = prep = self._prep(t)

        signals = [self.multipliers.index(row) for row in rows]
        phases = self.net_(prep).detach().numpy()
        alpha = None if self._method is None else self.level_["alpha"]
        problem = NodeTraining(t, y, self._waves(t).T, HiddenLayer.inputs(phases, signals), self.activation, self.ridge,
                               alpha, self.trend)
        fits = problem.train(problem.starts(self.hidden_starts, self.hidden, self.seed))
        act, V, K = problem.act, fits["V"], len(problem.head)
        self.hidden_ = HiddenLayer(self.activation, signals, len(own), act.weights(V), act.natural(V), fits["c"][:, K:])
        c0 = problem.intercepts(fits) if alpha is None else np.zeros(len(V))     # with a level: in the level
        self.coef_ = torch.tensor(np.r_[c0.mean(), fits["c"][:, :K].mean(0)], dtype=DTYPE)
        fitted = self._predict_prepared(prep)
        level = 0.0
        if alpha is not None:
            times, values, record = ses_fit(t, y - fitted, self.trend, alpha=alpha)
            self.level_ = {**self.level_, "t": times, "values": values, **record}
            level = np.interp(t, times, values)
        self.diagnostics_ = {**self.diagnostics_, "mse": float(np.mean((y - level - fitted) ** 2)), "hidden": {
            "harmonics": [sum(row[c] != 0 for row in rows) for c in range(len(self.periods))],
            "objective": fits["f"].tolist(), "steps": fits["steps"].tolist(), "stop": fits["stop"],
            "c0": c0, "a": fits["c"][:, :K // 2].copy(), "e": fits["c"][:, K // 2:K].copy()}}
        return self

    def _predict_prepared(self, prep):
        fitted = super()._predict_prepared(prep)
        if self.hidden_ is None:
            return fitted
        with torch.no_grad():
            return fitted + self.hidden_.effect(self.net_(prep).numpy())

    def _refit_hidden(self, t, rest):
        """The head of every start for given nodes, on rest."""
        layer, phases = self.hidden_, self.phases(t)
        problem = NodeTraining(t, rest, self._waves(t).T, layer.inputs(phases, layer.signals), layer.activation, self.ridge)
        act, K = problem.act, len(problem.head)
        shape = np.concatenate([np.zeros((*layer.h.shape, 0)), *act.free_shape(layer.shape)], axis=-1)
        fits = problem.state(act.free(layer.w, shape))
        layer.h = fits["c"][:, K:].copy()
        self.coef_ = torch.tensor(np.r_[problem.intercepts(fits).mean(), fits["c"][:, :K].mean(0)], dtype=DTYPE)
        return self

    # ------------------------------------------------------------ level
    def _default_span(self, t, y):
        return default_span(self._method, self.periods, t)

    def _fit_with_level(self, t, y):
        """Fit the network to y less its level. With a smoother: smooth y, fit, smooth y less the
        network and solve the head again. The first level still contains a part of the cycles,
        above all at the end of the sample. Training again was no better
        (verification/seasonal_level.py)."""
        y = np.asarray(y, dtype=float).ravel()
        self.level_ = None
        prep = self._prep(t)
        if self._method is None:
            return self._fit_to(prep, y)
        if self._method == "twist":                     # a + b t and the trend clock: in the network
            self._fit_to(prep, y)
            self.level_ = self._trend_level()
            return self
        if self._method == "diff":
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
        times, values, record = self._smooth(t, y - self._predict_prepared(prep), span,
                                             self._waves(t) if self._method == "ses" else None)
        rest = y - np.interp(t, times, values)
        self._refit_head_prepared(prep, rest)
        self.diagnostics_["mse"] = float(np.mean((rest - self._predict_prepared(prep)) ** 2))
        self.level_ = {"method": self._method, "span": float(span), "t": times, "values": values, **record}
        return self

    def _smooth(self, t, z, span, H=None):
        """(times, level at the times, what to record): lambda by REML with 'whittaker', the
        harmonics of the periods as fixed effects; with a trend also its slope. With 'ses' alpha
        by the one-step MSE and regressors H: the model's own waves after training, None before
        (twist.level.first_pass_columns)."""
        if self._method == "ses":
            return ses_fit(t, z, self.trend, H, periods=self.periods if H is None else None)
        if self._method == "whittaker":
            return fit_level(t, z, self.trend, periods=self.periods)
        return (*smooth(self._method, t, z, span), {})

    def _add_level(self, t, fitted):
        """The level at t plus the network. The level is flat outside the sample (after it, it
        follows level_["slope"] with a trend); with differences it is y less the network at the
        observation before t."""
        level = self.level_
        if level is None or level["method"] == "twist":
            return fitted
        t = np.asarray(t, dtype=float).ravel()
        if level["method"] == "diff":
            return last_before(t, level["t"], level["values"]) + fitted
        return extend(t, level["t"], level["values"], level.get("slope", 0.0)) + fitted

    def _less_level(self, t, y):
        level = self.level_
        if level is None or level["method"] == "twist":
            return y
        if level["method"] == "diff":
            raise ValueError("refit_head is not available with smoother='rw'")
        return np.asarray(y, dtype=float).ravel() - extend(np.asarray(t, dtype=float).ravel(),
                                                           level["t"], level["values"], level.get("slope", 0.0))

    def _level_params(self):
        return {} if self.level_ is None else {"level": dict(self.level_)}

    def _set_level(self, params):
        self.level_ = params.get("level")
        self._method = None if self.level_ is None else self.level_["method"]
        self.trend = None if self.level_ is None else self.level_.get("trend")
        self.smoother = public_level(self._method, self.trend)
        twist = self.level_ is not None and self.level_["method"] == "twist"
        self._trend = {k: self.level_[k] for k in ("start", "M", "K_max", "end")} if twist else None

    def _head_dict(self):
        """c0, a, e; with smoother='twist' also b, the slope of a + b t per unit of t."""
        if getattr(self, "_trend", None) is None:
            return super()._head_dict()
        c = self.coef_.numpy()
        K = (len(c) - 2) // 2
        return {"c0": float(c[0]), "a": c[1:K + 1].copy(), "e": c[K + 1:2 * K + 1].copy(),
                "b": float(c[-1]) / self._trend["M"]}

    def _set_head(self, params):
        super()._set_head(params)
        if getattr(self, "_trend", None) is not None:
            self.coef_ = torch.cat([self.coef_, torch.tensor([float(params["b"]) * self._trend["M"]], dtype=DTYPE)])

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
        if self.hidden_ is not None:
            return self._refit_hidden(t, rest)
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
        """The warped clocks and the phases; with a hidden layer then its nodes (times x starts x nodes)."""
        prep = self._prep_train if t is None else self._prep(t)
        with torch.no_grad():
            out = [h.numpy() for h in self.net_.hidden_values(prep)]
        return out if self.hidden_ is None else out + [np.moveaxis(self.hidden_.nodes(out[1]), 2, 0)]

    def phases(self, t=None):
        return self.hidden_values(t)[1]

    def get_params(self):
        net = self.net_
        out = {"warp": net.warp, "m": net.m.numpy().copy(), "t0": net.t0().detach().numpy().copy(),
               self._shape_key(net.warp): net.exponents().detach().numpy()[:len(net.m)].copy(),
               "N": net.N.numpy().astype(int)}
        out.update(self._head_dict())
        out.update(self._level_params())
        if self.features_ is not None:
            out["features"] = dict(self.features_)
        if self.hidden_ is not None:
            out["hidden"] = self.hidden_.params()
        return out

    def set_params(self, params):
        """Load natural parameter values (the layout of get_params)."""
        N = np.asarray(params["N"])
        self.periods = [float(m) for m in params["m"]]
        self._set_terms(N.astype(int).tolist())
        self.auto = False
        self.warp = params.get("warp", "power")
        self.net_ = self._net_from_params(params)
        self._set_level(params)
        self._set_head(params)
        self.features_ = params.get("features")
        self.hidden, self.hidden_ = None, None
        if params.get("hidden") is not None:
            self.hidden_ = HiddenLayer.from_params(params["hidden"])
            self.activation, (self.hidden_starts, self.hidden) = self.hidden_.activation, self.hidden_.h.shape
            rows = N[self.hidden_.signals]
            self.hidden_harmonics = [int((rows[:, c] != 0).sum()) for c in range(len(self.periods))]
            self.fixed_terms = self.multipliers[:self.hidden_.own]
            self.searched = [False] * len(self.periods)
        return self

    @staticmethod
    def _shape_key(warp):
        return "k" if warp == "tan" else "d"

    def _net_from_params(self, params, trend=None):
        """trend: (M, start, end) of the trend clock; None: that of params["level"] (smoother='twist')."""
        N = np.asarray(params["N"])
        warp = params.get("warp", "power")
        if warp != self.warp:
            raise ValueError(f"params are for warp {warp!r}, the model has warp {self.warp!r}")
        key = self._shape_key(warp)
        if not np.all(N == np.round(N)):
            raise ValueError("multipliers N must be whole numbers")
        if not np.all(np.asarray(params[key]) > 0) or not np.all(np.asarray(params["m"]) > 0):
            raise ValueError(f"shape parameters {key} and periods m must be positive")
        level = params.get("level") or {}
        twist = level.get("method") == "twist"
        if trend is None and twist:
            trend = level["M"], level["start"], level["end"]
        shape = np.asarray(params[key], dtype=float)
        net = SeasonalNet([float(m) for m in params["m"]], np.asarray(params["N"]).astype(int).tolist(),
                          self.shift_units, warp, trend)
        net.set_t0(params["t0"])
        with torch.no_grad():
            net.delta.copy_(torch.log(torch.as_tensor(shape, dtype=DTYPE)))
        return net

    def report(self):
        out = self.get_params()
        out.update({"periods": self.periods, "exponents": out[self._shape_key(self.warp)], "terms": self.term_labels,
                    "diagnostics": getattr(self, "diagnostics_", None)})
        if self.hidden_ is not None:
            out["architecture"] = self._architecture()
        return out

    def _architecture(self):
        """The layers in words."""
        layer, key = self.hidden_, self._shape_key(self.warp)
        (R, J), own, signals = layer.h.shape, layer.own, len(layer.signals)
        form = {"square": "s ** 2, w of length 1", "power": "(1 + s) ** d, sum |w| < 1",
                "tan": "(2 / pi) atan(k tan(pi s / 2) + c), sum |w| < 1"}[layer.activation]
        return {"layer 1": f"{len(self.periods)} clocks with periods {', '.join(f'{m:g}' for m in self.periods)}, "
                           f"warp {self.warp!r} ({key} = 1: not warped)",
                "expansion": f"{own} terms of layer 1 and {len(self.multipliers) - own} harmonics added for the hidden "
                             f"layer; {signals} of them, {2 * signals} sines and cosines, are its signals x",
                "hidden layer": f"{J} nodes, activation {layer.activation!r}: {form}, s = w'x",
                "head": f"c0, {2 * len(self.multipliers)} sines and cosines and {J} nodes, by ridge least squares",
                "starts": f"{R}; the forecasts are their average (a, e and c0 are averages, h holds every start)",
                "note": "the weights of the nodes are not unique: other weights can give the same or nearly the "
                        "same fit, so do not read them one by one"}
