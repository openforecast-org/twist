# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TwistTS(harmonics="auto"): harmonics and cross terms chosen by rolling-origin validation.

Terms are added one at a time, that which lowers the in-sample MSE most first. This is done in two
ways: "warped" looks for the next term with the warps trained so far, "plain" without warps (they
are trained afterwards), because a warp trained with too few harmonics can bend to imitate the
missing ones. The way and the number of terms with the lowest MSE over the origins are used.

Only the searched clocks (model.searched; harmonics "auto" or an entry "auto" of the list) get new
terms; the harmonics given as numbers, and the cross terms given, are in every fit from the start
and never change. Cross terms are searched among the searched clocks only.

With smoother="twist" the trend clock (trend_clock) is one more clock, the last: its harmonics
are searched as those of the other clocks (from none, up to the Rayleigh limit K_max of every
sample), never in cross terms; a + b t are in every head, unpenalised. The trend clock is not
warped (d = 1) and is frozen at the last time of every sample, so its forecasts hold the trend
waves at their last value and continue a + b t (b times the slope factor of trend_slope)."""

import itertools
import math

import numpy as np
from scipy.optimize import least_squares

from .level import neighbours

ORIGINS, PATIENCE, MOST, STARTS = 4, 4, 20, 10


def trend_clock(t, periods):
    """smoother="twist": (start, M, K_max) of the trend clock of a sample with times t.

    n = t_max - t_min + step is the length of the sample in time units; the clock has period
    M = 2 n and starts at t_min, so that it does not wrap over the sample and a horizon of up to
    n. K_max: harmonic k of the clock has frequency k / M; it is resolved from the lowest
    seasonal frequency 1 / m_max only if the two differ by at least the Rayleigh resolution
    1 / n of a sample of length n (Priestley 1981, Spectral Analysis and Time Series, section
    6.1), k / M <= 1 / m_max - 1 / n, so k <= 2 n / m_max - 2 (unwarped frequencies). K_max may
    be 0: then the trend is a + b t alone."""
    u = np.unique(np.asarray(t, dtype=float))
    step = float(np.median(np.diff(u))) if len(u) > 1 else 1.0
    n = float(u[-1] - u[0] + step)
    return float(u[0]), 2.0 * n, max(0, int(math.floor(2.0 * n / max(periods) - 2.0 + 1e-9)))


SLOPES = {"full": 1.0, "half": 0.5}     # trend_slope of smoother='twist': the factor of b in forecasts


def slope_factor(trend_slope):
    """The factor of the slope b in the forecasts of smoother='twist' (theta-style 'half':
    Hyndman & Billah 2003, IJF 19(2)); ValueError for other values."""
    if trend_slope not in SLOPES:
        raise ValueError(f"trend_slope must be one of {sorted(SLOPES)}; got {trend_slope!r}")
    return SLOPES[trend_slope]


def linear_time(t, trend, factor=1.0):
    """The column of b (smoother='twist'): (t - start) / M up to the end of the training sample,
    then factor * (t - end) / M more (the slope of the forecasts is factor * b). trend["end"]: a
    number, or one for every row (TwistGlobal: the end of the row's series)."""
    t = np.asarray(t, dtype=float)
    end = trend["end"]
    return (np.minimum(t, end) - trend["start"] + factor * np.maximum(t - end, 0.0)) / trend["M"]


def searched_periods(model):
    """The periods of the searched clocks; all periods when only the trend clock of
    smoother="twist" is searched (the rolling origins then use the longest period)."""
    return [m for m, s in zip(model.periods, model.searched) if s] or list(model.periods)


def initial_terms(model):
    """Where the search starts: the first harmonic of every searched clock and the fixed terms.
    The trend clock of smoother="twist" (the last entry of model.searched, one more than there
    are periods) starts without harmonics."""
    C = len(model.periods)
    terms = [r for c, (r, s) in enumerate(zip(np.eye(len(model.searched), dtype=int).tolist(), model.searched))
             if s and c < C]
    return terms + [r for r in model.fixed_terms if r not in terms]


def parse_harmonics(n_clocks, harmonics):
    """(searched, harmonics for build_multipliers): searched[c] is True for a clock whose
    harmonics are chosen by the search, "auto" or an entry "auto" of a list; such a clock
    starts from its first harmonic."""
    if isinstance(harmonics, str):
        if harmonics != "auto":
            raise ValueError("harmonics must be whole numbers or 'auto'")
        return [True] * n_clocks, 1
    if isinstance(harmonics, (list, tuple)) and any(isinstance(h, str) for h in harmonics):
        if any(isinstance(h, str) and h != "auto" for h in harmonics):
            raise ValueError("harmonics must be whole numbers or 'auto'")
        if len(harmonics) != n_clocks:
            raise ValueError("harmonics must be an int or have one entry per clock")
        return [isinstance(h, str) for h in harmonics], [1 if isinstance(h, str) else h for h in harmonics]
    return [False] * n_clocks, harmonics


def check_searchable(model, t):
    """Raises ValueError, naming the periods, when a searched period repeats too few times in
    the sample for the rolling origins of origins(): 3 cycles plus 3 sampling steps. On such a
    sample the data cannot separate the level from the cycle, so its harmonics are the user's."""
    step = float(np.median(np.diff(np.unique(t))))
    span = t.max() + step - t.min()
    short = [m for m in searched_periods(model) if span - 3 * m < 3 * step]
    if short:
        C = len(model.periods)
        given = list(model.harmonics) if isinstance(model.harmonics, (list, tuple)) else [model.harmonics] * C
        given += ["auto"] * (len(model.searched) - len(given))   # the trend clock left out: "auto"
        fix = ["3" if m in short and s else repr(h) for m, h, s in zip(model.periods, given, model.searched)]
        trend = ""
        if len(model.searched) > C:                              # smoother="twist": the trend clock too
            if model.searched[C]:
                fix.append("K")
                trend = f", K from 0 to K_max = {trend_clock(t, model.periods)[2]} trend harmonics"
            else:
                fix.append(repr(given[C]))
            trend = " and the trend clock" + trend
        raise ValueError(
            "harmonics='auto' needs more than three cycles of every searched period in the sample "
            "(3 cycles plus 3 sampling steps, to place its rolling origins); "
            + "; ".join(f"period {m:g} repeats {span / m:.2f} times in the sample" for m in short)
            + ". So few cycles cannot be told apart from the level: give their harmonics as numbers, "
            f"for example harmonics=[{', '.join(fix)}] for periods ({', '.join(f'{m:g}' for m in model.periods)}){trend}.")


def _positions(t, m):
    """Positions in the cycles, from 0 to 1. Rounded: the same place gets the same number in
    every cycle."""
    return np.round(np.remainder(t[:, None], m) / m, 12) % 1.0


def _clocks(theta, u, warp):
    """Warped clocks in cycles, as twist.ts.SeasonalNet (u ** d, or psi' / pi with warp "tan"),
    for theta = (shifts as shares of the periods, logs of the shapes). With
    the trend clock of smoother="twist" (u has two columns more than there are shifts: the
    frozen position on the trend clock, then the time of b) the trend clock is the column after
    the cycles: neither shifted, wrapped nor warped (d = 1, see TwistTS)."""
    C = len(theta) // 2
    if u.shape[1] > C:
        return np.hstack([_clocks(theta, u[:, :C], warp), np.maximum(u[:, C:C + 1], 0.0)])
    phi, log_shape = np.split(theta, 2)
    shape = np.exp(log_shape)
    u = np.remainder(u + phi, 1.0)
    if warp == "power":
        return u ** shape
    psi = math.pi * (u - np.round(u))
    return np.arctan2(shape * np.sin(psi), np.cos(psi)) / math.pi


def _waves(clocks, N):
    g = 2 * math.pi * clocks @ N.T
    return np.hstack([np.sin(g), np.cos(g)])


def _head(X, y, share, ridge, free=0, parts=False):
    """Intercept and coefficients by ridge least squares (as twist.layers.ridge_head), the rows
    weighted by their shares of the observations. The last `free` columns of X are not
    penalised (the time of smoother="twist"). parts: also the weighted centred columns Z and
    the matrix of the normal equations."""
    mean, ym = share @ X, share @ y
    Z = (X - mean) * np.sqrt(share)[:, None]
    if free:
        power = (share @ X[:, :-free] ** 2).reshape(2, -1).sum(0)
        penalty = np.r_[np.tile(power, 2), np.zeros(free)]
    else:
        power = (share @ X ** 2).reshape(2, -1).sum(0)      # 1, or less for differences
        penalty = np.tile(power, 2)
    M = Z.T @ Z + ridge * np.diag(penalty)
    c = np.linalg.solve(M, Z.T @ ((y - ym) * np.sqrt(share)))
    return (ym - mean @ c, c, Z, M) if parts else (ym - mean @ c, c)


def _clock_slopes(phi, log_shape, u, warp):
    """Derivatives of _clocks of one clock with respect to its shift (a share of the period) and
    the log of its shape. At the start of the cycle the slope of u^d is taken as 0 (it is 0 for
    d > 1 and has no finite value for d < 1)."""
    d, v = math.exp(log_shape), np.remainder(u + phi, 1.0)
    if warp == "power":
        inside = v > 0
        logs = np.log(v, out=np.zeros_like(v), where=inside)
        w = np.where(inside, np.exp(d * logs), 0.0)
        return d * np.divide(w, v, out=np.zeros_like(v), where=inside), d * w * logs
    c, s = np.cos(math.pi * v), np.sin(math.pi * v)
    size = c ** 2 + (d * s) ** 2
    return d / size, d * c * s / (math.pi * size)


class Path:
    """Growing models on one sample. level(z): the level of z at the times, or (that level, the
    slope that its forecasts carry); a level alone is flat in forecasts.

    All terms repeat with the cycles, so observations at the same position in every cycle are
    replaced by their mean with their share as its weight. The least squares solution is the
    same, and hourly data with a weekly cycle come down to 168 rows. With smoother="rw", the rows
    are changes, and so are the waves; level is not used. With smoother="twist" the trend clock
    is fitted with the cycles (its own M and K_max from this sample, trend_clock) and the time
    (t - start) / M is a column of the head; no rows are merged then, level is zero."""

    def __init__(self, t, y, model, level, plain, theta=None):
        self.raw, self.plain, self.end = y, plain, np.argmax(t)
        self.level = lambda z: (lambda out: out if isinstance(out, tuple) else (out, 0.0))(level(z))
        self.m = np.array(model.periods)
        self.C, self.last = len(self.m), t[[self.end]]
        u, self.diff = _positions(t, self.m), model._method == "diff"
        self.trend = int(model._method == "twist")          # 1: one more clock
        if self.trend:
            self.start, self.M, self.kmax = trend_clock(t, model.periods)
            self.stop, self.factor = float(np.max(t)), slope_factor(getattr(model, "trend_slope", "full"))
            u = self.positions(t)
        if self.diff:
            now, before = neighbours(t)
            u, y = np.hstack([u[now], u[before]]), y[now] - y[before]
        else:
            y = y - level(y)[0]
        self.u, self.row, count = np.unique(u, axis=0, return_inverse=True, return_counts=True)
        self.row = self.row.ravel()
        # (distinct positions, place of every row among them) of every clock, where they are fewer
        self.places = None
        if not self.diff and not self.trend:
            places = [np.unique(v, return_inverse=True) for v in self.u.T]
            if sum(len(v) for v, _ in places) < len(self.u):
                self.places = places
        self.count, self.share = count, count / len(y)
        self.y = self.means(y)
        self.warp, self.ridge = model.warp, model.ridge
        self.step = float(np.median(np.diff(np.unique(t))))
        self.straight = np.zeros(2 * self.C)
        self.trained = model.fix_exponents is not True
        self.terms, self.searched = initial_terms(model), model.searched
        if theta is None:
            rng = np.random.default_rng(model.seed)
            q = np.column_stack([np.arange(STARTS)] + [rng.permutation(STARTS) for _ in self.m[1:]])
            shape = math.log(0.5) if self.warp == "tan" else 0.0
            half = 0.5 if self.warp == "tan" else 0.0          # as twist.ts.start_shifts
            theta = [np.r_[(r + 0.5) / STARTS - half, np.full(self.C, shape)] for r in q]
        else:
            theta = [theta]
        self.train(theta)

    def positions(self, t):
        """Positions in the cycles; with smoother="twist" then the position on the trend clock
        (not wrapped, frozen at the last time of the sample) and the time of b (after the last
        time: the slope factor of trend_slope, as twist.ts.linear_time)."""
        u = _positions(t, self.m)
        if not self.trend:
            return u
        frozen = (np.minimum(t, self.stop) - self.start) / self.M
        trend = {"start": self.start, "M": self.M, "end": self.stop}
        return np.hstack([u, frozen[:, None], linear_time(t, trend, self.factor)[:, None]])

    def waves(self, theta, terms, warp=None, u=None):
        """Sines and cosines of the terms at the rows of the sample, or their changes; with
        smoother="twist" followed by the time on the trend clock. u: other positions."""
        u = self.u if u is None else u
        if u is self.u and self.places is not None:
            return self._waves_by_place(theta, terms, warp or self.warp)
        N, parts = np.array(terms, dtype=float), np.split(u, 2, axis=1) if self.diff else [u]
        X = [_waves(_clocks(theta, v, warp or self.warp), N) for v in parts]
        if self.trend:
            return np.hstack([X[0], u[:, -1:]])
        return X[0] - X[1] if self.diff else X[0]

    def _waves_by_place(self, theta, terms, warp):
        """waves at the rows of the sample, every clock warped, and the waves of the terms of one
        clock computed, once per distinct position in its cycle (24 for the hours of a day)."""
        w = [_clocks(theta[[c, self.C + c]], v[:, None], warp)[:, 0] for c, (v, _) in enumerate(self.places)]
        K, rows = len(terms), len(self.u)
        X = np.empty((rows, 2 * K), order="F")
        for k, r in enumerate(terms):
            on = [c for c in range(self.C) if r[c]]
            if len(on) == 1:
                g, back = 2 * math.pi * r[on[0]] * w[on[0]], self.places[on[0]][1]
                X[:, k], X[:, K + k] = np.sin(g)[back], np.cos(g)[back]
            else:
                g = 2 * math.pi * sum(r[c] * w[c][self.places[c][1]] for c in on)
                X[:, k], X[:, K + k] = np.sin(g), np.cos(g)
        return X

    def clock_slopes(self, theta):
        """Derivatives of the warped clocks at the rows: columns shifts, then logs of the shapes."""
        out = np.empty((len(self.u), 2 * self.C))
        for c in range(self.C):
            v, back = self.places[c] if self.places is not None else (self.u[:, c], slice(None))
            for q, d in zip((c, self.C + c), _clock_slopes(theta[c], theta[self.C + c], v, self.warp)):
                out[:, q] = d[back]
        return out

    def means(self, z):
        return np.bincount(self.row, weights=z) / self.count

    def train(self, starts):
        root = np.sqrt(self.share)

        N, last = np.array(self.terms, dtype=float), {}

        def errors(theta):
            X = self.waves(theta, self.terms)
            c0, c, Z, M = _head(X, self.y, self.share, self.ridge, int(self.trend), parts=True)
            r = (self.y - c0 - X @ c) * root
            last.update(theta=theta.copy(), state=(X, c, Z, M, r))
            return r

        def jacobian(theta):
            """Exact derivatives of the errors with the head solved for every theta (variable
            projection, Golub and Pereyra 1973, with the ridge): with r = z - Z c and
            M c = Z'z, dr = -(dZ c + Z dc), M dc = dZ'r - Z'(dZ c). The penalty does not move:
            the squares of the sine and cosine of a term sum to 1."""
            if "theta" not in last or not np.array_equal(theta, last["theta"]):
                errors(theta)
            X, c, Z, M, r = last["state"]
            K = len(N)
            S, C, slopes = X[:, :K], X[:, K:2 * K], self.clock_slopes(theta)
            dZc, dZr = np.empty((len(r), 2 * self.C)), np.zeros((len(c), 2 * self.C))
            for j in range(self.C):
                on = np.flatnonzero(N[:, j])
                n = 2 * math.pi * N[on, j]
                along = C[:, on] @ (n * c[on]) - S[:, on] @ (n * c[K + on])
                for q in (j, self.C + j):
                    dw = slopes[:, q]
                    dZc[:, q] = along * dw
                    rw = r * root * dw                       # r is orthogonal to the constant
                    dZr[on, q], dZr[K + on, q] = n * (rw @ C[:, on]), -n * (rw @ S[:, on])
            dZc = (dZc - self.share @ dZc) * root[:, None]
            return -(dZc + Z @ np.linalg.solve(M, dZr - Z.T @ dZc))
        if not self.trained:
            self.theta = self.straight
            return
        wide = np.r_[np.full(self.C, np.inf), np.full(self.C, math.log(10.0))]
        fits = [least_squares(errors, s, jac="2-point" if self.diff else jacobian, bounds=(-wide, wide), max_nfev=50, ftol=1e-7, xtol=1e-7)
                for s in starts]
        self.theta = min(fits, key=lambda f: f.cost).x

    def candidates(self):
        """Harmonics up to two above the highest one of a clock and below half its observations
        per cycle, and cross terms of two clocks with multipliers 1 and 2; with smoother="twist"
        the trend harmonics up to two above the highest one and up to K_max."""
        for c in range(self.C):
            if not self.searched[c]:
                continue
            have = {r[c] for r in self.terms if sum(v != 0 for v in r) == 1 and r[c]}
            for n in range(1, max(have) + 3):
                if n not in have and 2 * n * self.step < self.m[c]:
                    yield [n if i == c else 0 for i in range(len(self.searched))]
        if self.trend and self.searched[self.C]:
            have = {r[self.C] for r in self.terms if r[self.C]}
            for n in range(1, min(max(have, default=0) + 2, self.kmax) + 1):
                if n not in have:
                    yield [0] * self.C + [n]
        for i, j in itertools.combinations([c for c in range(self.C) if self.searched[c]], 2):
            for a, b in itertools.product((1, 2), (1, -1, 2, -2)):
                r = [0] * len(self.searched)
                r[i], r[j] = a, b
                if r not in self.terms:
                    yield r

    def grow(self):
        """Adds the term that explains most of what is left. False if there is none."""
        rows = list(self.candidates())
        if not rows:
            return False
        self.add(rows[int(np.argmax(self.gains(rows)))])
        return True

    def gains(self, rows):
        """For every candidate term, the drop in the weighted sum of squares if it were added
        alone (the head solved again, the warps as they are)."""
        clock = (self.straight, "power") if self.plain else (self.theta, self.warp)
        X = np.column_stack([np.ones(len(self.u)), self.waves(clock[0], self.terms, clock[1])])   # and the time
        root = np.sqrt(self.share)
        Q = np.linalg.qr(X * root[:, None])[0]
        rest = self.y * root - Q @ (Q.T @ (self.y * root))
        new = self.waves(clock[0], rows, clock[1])
        new = (new[:, :-1] if self.trend else new) * root[:, None]
        size = np.linalg.norm(new, axis=0)
        new = new - Q @ (Q.T @ new)
        gain = []
        for k in range(len(rows)):
            pair = [k, k + len(rows)]                        # what is in the model already is left out
            U, s, _ = np.linalg.svd(new[:, pair], full_matrices=False)
            gain.append(np.sum((U[:, s > 1e-3 * np.linalg.norm(size[pair])].T @ rest) ** 2))
        return np.array(gain)

    def add(self, row):
        """Adds the term and trains the warps again."""
        self.terms.append(row)
        self.train([self.theta] + ([np.r_[self.theta[:self.C], np.zeros(len(self.theta) - self.C)]] if self.plain else []))

    def forecast(self, t):
        """The level is smoothed and the head solved once more, as in TwistTS.fit."""
        N, X = np.array(self.terms, dtype=float), self.waves(self.theta, self.terms)
        if self.trend:              # no level: a + b t and the trend clock are in the head
            c0, c = _head(X, self.y, self.share, self.ridge, 1)
            return c0 + self.waves(self.theta, self.terms, u=self.positions(t)) @ c
        new, last = (_waves(_clocks(self.theta, _positions(z, self.m), self.warp), N) for z in (t, self.last))
        c0, c = _head(X, self.y, self.share, self.ridge)
        if self.diff:
            return self.raw[self.end] + (new - last) @ c
        level, slope = self.level(self.raw - c0 - (X @ c)[self.row])
        c0, c = _head(X, self.means(self.raw - level), self.share, self.ridge)
        return level[self.end] + slope * (t - self.last) + c0 + new @ c


def origins(model, t):
    """(ends of the training samples, sampling step, longest searched period); ends is None when
    the sample holds fewer than three of the longest searched cycles before the first origin. A
    forecast origin is kept only if its test window holds observations (gaps)."""
    longest = max(searched_periods(model))
    step = float(np.median(np.diff(np.unique(t))))
    stop = t.max() + step                                   # the first time after the sample
    by = min(longest, (stop - t.min() - 3 * longest) / (ORIGINS - 1))
    if by < step:
        return None, step, longest
    ends = [stop - longest - k * by for k in reversed(range(ORIGINS))]
    ends = [e for e in ends if np.any((t >= e - 0.5 * step) & (t < e + longest - 0.5 * step))]   # gaps
    return ends, step, longest


def choose_terms(model, t, y, level_of):
    """(the path at the chosen size on the whole sample, record). level_of(t, z): the level of z
    at the times t and the slope of its forecasts."""
    def new(rows, plain, before):
        return Path(t[rows], y[rows], model, lambda z: level_of(t[rows], z), plain,
                    None if before is None else before.theta)
    order = np.lexsort((y, t))          # the order of the rows cannot matter, not even by rounding
    t, y = t[order], y[order]
    kinds = [False, True] if model.fix_exponents is not True else [True]
    check_searchable(model, t)
    ends, step, longest = origins(model, t)
    starts, first = [], None
    for e in ends:                  # every origin starts from the warps of the one before it
        first = new(t < e - 0.5 * step, False, first)
        starts.append(first)
    record = {}
    for plain in kinds:
        paths = [new(t < e - 0.5 * step, plain, s) for e, s in zip(ends, starts)]
        tests = [(t >= e - 0.5 * step) & (t < e + longest - 0.5 * step) for e in ends]
        mse = []
        while True:
            mse.append(float(np.mean([np.mean((p.forecast(t[i]) - y[i]) ** 2) for p, i in zip(paths, tests)])))
            if len(mse) - 1 - int(np.argmin(mse)) >= PATIENCE or len(mse) > MOST:
                break
            if not all([p.grow() for p in paths]):
                break
        record["plain" if plain else "warped"] = mse
    kind = min(record, key=lambda k: min(record[k]))
    path = new(slice(None), kind == "plain", starts[-1])
    for _ in range(int(np.argmin(record[kind]))):
        path.grow()
    return path, {"mse": record, "kind": kind}


def _takes(path, row):
    """Whether a path takes the term: a trend harmonic of smoother="twist" only up to its K_max."""
    return not (path.trend and row[-1]) or row[-1] <= path.kmax


def _gains(path, rows):
    """path.gains of the rows it takes, 0 for the others."""
    gain, mine = np.zeros(len(rows)), [k for k, r in enumerate(rows) if _takes(path, r)]
    if mine:
        gain[mine] = path.gains([rows[k] for k in mine])
    return gain


def choose_terms_pooled(model, samples, level_of):
    """harmonics="auto" of TwistGlobal: (terms, record). samples: one (t, y, scale) per series.

    As choose_terms, with the series pooled: every series has its own rolling origins (from its
    own end) and its own paths (warps and heads of its own), but all paths grow by the same
    term, the one whose gain summed over all paths is largest, and the size is chosen by the
    forecast MSE averaged over the series. Each series weighs by 1 / scale^2 (standardised
    series) and by 1 / its number of origins. Series too short for the origins take no part;
    if none is long enough, ValueError (check_searchable on the longest series). The terms
    returned are those evaluated, in the order they were added (no path on the whole sample).
    With smoother="twist" a trend harmonic is a candidate if any path offers it, and is added
    only to the paths whose sample resolves it (k <= their K_max): the per-series cap, so that a
    short series does not limit the trend harmonics of the others."""
    usable = []
    for t, y, scale in samples:
        order = np.lexsort((y, t))      # as in choose_terms
        t, y = t[order], y[order]
        ends, step, longest = origins(model, t)
        if ends:
            usable.append((t, y, ends, step, longest, 1.0 / (scale ** 2 * len(ends))))
    if not usable:
        t = max((t for t, _, _ in samples), key=lambda t: np.ptp(t))
        check_searchable(model, t)
        raise ValueError("harmonics='auto': no series has a rolling origin with observations in its test window")
    kinds = [False, True] if model.fix_exponents is not True else [True]

    def new(t, y, rows, plain, before):
        return Path(t[rows], y[rows], model, lambda z: level_of(t[rows], z), plain,
                    None if before is None else before.theta)
    starts = []
    for t, y, ends, step, _, _ in usable:
        first, chain = None, []
        for e in ends:              # every origin starts from the warps of the one before it
            first = new(t, y, t < e - 0.5 * step, False, first)
            chain.append(first)
        starts.append(chain)
    record, added = {}, {}
    for plain in kinds:
        paths, tests, weights = [], [], []
        for (t, y, ends, step, longest, w), chain in zip(usable, starts):
            for e, s in zip(ends, chain):
                paths.append(new(t, y, t < e - 0.5 * step, plain, s))
                tests.append((t, y, (t >= e - 0.5 * step) & (t < e + longest - 0.5 * step)))
                weights.append(w)
        weights = np.array(weights) / len(usable)
        mse, terms = [], []
        while True:
            errors = [np.mean((p.forecast(t[i]) - y[i]) ** 2) for p, (t, y, i) in zip(paths, tests)]
            mse.append(float(weights @ errors))
            if len(mse) - 1 - int(np.argmin(mse)) >= PATIENCE or len(mse) > MOST:
                break
            rows = [list(r) for r in paths[0].candidates()]
            for p in paths[1:]:
                theirs = list(p.candidates())
                rows = [r for r in rows if r in theirs]
            if paths[0].trend:          # trend harmonics: offered by any path, taken by those that resolve them
                trend = [list(r) for p in paths for r in p.candidates() if r[-1]]
                rows = [r for r in rows if not r[-1]] + [r for k, r in enumerate(trend) if r not in trend[:k]]
            if not rows:
                break
            gain = sum(w * _gains(p, rows) for w, p in zip(weights, paths))
            row = rows[int(np.argmax(gain))]
            for p in paths:
                if _takes(p, row):
                    p.add(row)
            terms.append(row)
        key = "plain" if plain else "warped"
        record[key], added[key] = mse, terms
    kind = min(record, key=lambda k: min(record[k]))
    return initial_terms(model) + added[kind][:int(np.argmin(record[kind]))], {"mse": record, "kind": kind}
