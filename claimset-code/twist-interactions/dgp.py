# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Simulated hourly and daily series with a known interaction of two seasonal cycles, or a trap without one.

y = level + main seasonal effects + interaction + noise, total variance about 1 in the training sample.
The interaction has the share `size` of it, the noise the share `noise`; the rest is split between
the main effects and the level by MAIN. All curves have random harmonics and phases.

  day-year   a1(year) (day curve + change) + 0.6 a2(year) (another day curve): amplitude and shape change
  day-week   (weekend indicator, centred) x a day curve
  week-year  a(year) x a week curve
Day curves have harmonics 1 to 6 and the blocks fitted later only 1 to 4, so the block is not the true model.

Added for the second warp layer (simulate_layers.py), short: day or, in daily data, week:
  node    two harmonics of a warped combined angle, W(short + sign year + location; k), k = 1/3 or 3
  shape   the shortest cycle is a curve of a clock whose log k swings over the year as a + s cos; size is the share
          of what differs from its average profile, s is found from it
  amp     every harmonic of the shortest cycle (hourly 1 to 4, daily 1 to 3) has a yearly wave of its own as amplitude

Added for the test of two shapes (simulate_rules.py). P, Q, Y: one profile each of the day (harmonics 1 to 4), the
week (1 to 3) and the year (1, 2), unit variance; in daily data the week (1 to 3) takes the place of the day:
  one shape   P Y + P Q + Q Y (daily: P Y), parts of equal variance: every cycle has one profile, so the table of the
              products of the profiles has an empty diagonal and rank 3 (daily 2), the number of clocks
  two shapes  the same and P' Y2, of the variance of each other part. P' (unit variance) is the derivative of P, the
              first-order change when the peak moves; Y2 is another yearly curve, made orthogonal to Y. Y changes the
              amplitude of P, Y2 its timing. The table has rank 5 (daily 4), the number of clocks + 2
All curves lie in the harmonics given to the layers. The same seed gives both families the same curves, level and noise.

Traps, no interaction of two cycles:
  mult    the short cycles (day and week) are multiplied by a trend, 0.7 to 1.3 over the training sample and
          rising on, which is also in the level
  warp    the shortest cycle is two harmonics of a warped clock (tan warp, k = 1/3 or 3)
  drift   the profile of the shortest cycle changes as a random walk (one step a day), share 0.05
"""
import numpy as np
from scipy.signal import lfilter

SETUP = {"hourly": {"per_day": 24, "days": 1095, "lags": (24.0, 168.0, 8766.0), "H": 48},
         "daily": {"per_day": 1, "days": 1826, "lags": (7.0, 365.25), "H": 14}}
MAIN = {"hourly": (0.45, 0.10, 0.35, 0.10), "daily": (0.30, 0.50, 0.20)}      # the cycles, then the level
ORIGINS, STEP = 12, 31                      # test origins every 31 days, so that weekdays and seasons vary
TRAPS = ("mult", "warp", "drift")


def curve(rng, u, orders, decay=1.0):
    """Random harmonics of the position u in the cycle, amplitudes about h ** -decay."""
    return sum(rng.uniform(0.5, 1.5) * h ** -decay * np.cos(2 * np.pi * h * u + rng.uniform(0, 2 * np.pi)) for h in orders)


def profile(rng, u, orders, decay=1.0):
    """(a curve as above, its derivative by the position, up to a factor)."""
    parts = [(h, rng.uniform(0.5, 1.5) * h ** -decay, 2 * np.pi * h * u + rng.uniform(0, 2 * np.pi)) for h in orders]
    return sum(a * np.cos(x) for _, a, x in parts), -sum(h * a * np.sin(x) for h, a, x in parts)


def warp(r, k):
    """The tan warp of positions r in [0, 1)."""
    return 0.5 + np.arctan2(-k * np.cos(np.pi * r), np.sin(np.pi * r)) / np.pi


def swinging(rng, u, year, period, orders, wanted, n):
    """(curve of a clock whose log shape is a + s cos of the year, unit variance; share of the variance that differs
    from the mean profile; [shift, a, phase of the year at time 0, s]): s so that the share is `wanted`, at most 3."""
    shift, a, phase, seed = rng.uniform(), rng.uniform(-0.5, 0.5), rng.uniform(), rng.integers(2 ** 31)
    place = (np.arange(len(u)) % period).astype(int)[:n]

    def at(s):
        w = warp((u + shift) % 1, np.exp(a + s * np.cos(2 * np.pi * (year + phase))))
        x = curve(np.random.default_rng(seed), w, orders)
        x = (x - x[:n].mean()) / x[:n].std()
        return x, 1 - np.var((np.bincount(place, x[:n]) / np.bincount(place))[place])
    lo, hi = 0.0, 3.0
    for _ in range(30):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if at(s)[1] < wanted else (lo, s)
    return *at(s), [float(v) for v in (shift, a, (year[0] + phase) % 1, s)]


def simulate(freq, kind, size, phi, noise, seed):
    """(y, target, n): the series with its future, n the training length; target(o) the conditional mean of
    the H values from index o given everything before o and the true process."""
    s, rng = SETUP[freq], np.random.default_rng(seed)
    d, n = s["per_day"], s["days"] * s["per_day"]
    N = n + (STEP * (ORIGINS - 1)) * d + s["H"]
    t = np.arange(N, dtype=float)
    unit = lambda x: (x - x[:n].mean()) / x[:n].std()
    u = [(t / p + (rng.uniform() if p > 200 else 0)) for p in s["lags"]]
    shapes = [range(1, 7), range(1, 4), (1, 2)] if freq == "hourly" else [range(1, 4), (1, 2)]
    main = [unit(curve(rng, x, h)) for x, h in zip(u, shapes)]
    if kind == "warp":
        k, r = 3.0 ** rng.choice([-1, 1]), (u[0] + rng.uniform()) % 1
        w = 0.5 + np.arctan2(-k * np.cos(np.pi * r), np.sin(np.pi * r)) / np.pi
        main[0] = unit(curve(rng, w, (1, 2)))
    share, truth = 0.05 if kind == "drift" else size, {}
    parts = np.sqrt(np.array(MAIN[freq]) * (1 - share - noise))
    if kind == "shape":                                 # the interaction is a part of the short cycle
        parts[0] = np.sqrt(parts[0] ** 2 + size)
        main[0], got, s_year = swinging(rng, u[0], u[-1], s["lags"][0], (1, 2, 3), size / parts[0] ** 2, n)
        truth = {"share": float(got * parts[0] ** 2), "swing": s_year[-1], "clock": s_year}
    grow = 0.7 + 0.6 * t / n if kind == "mult" else np.ones(N)
    fixed = sum(a * m * (grow if i < len(main) - 1 else 1) for i, (a, m) in enumerate(zip(parts, main)))
    walk = np.cumsum(rng.standard_normal(N))
    level = parts[-1] * walk / walk[:n].std()
    if kind == "mult":
        fixed = fixed + 0.5 * unit(grow)
    if kind == "day-year":
        a1, a2 = unit(curve(rng, u[2], (1, 2), 1.5)), unit(curve(rng, u[2], (1, 2), 1.5))
        X = a1 * unit(main[0] + 0.5 * unit(curve(rng, u[0], shapes[0]))) + 0.6 * a2 * unit(curve(rng, u[0], shapes[0]))
    elif kind == "day-week":
        weekend = (np.floor(t / 24) % 7 >= 5).astype(float)
        X = (weekend - 2 / 7) * curve(rng, u[0], shapes[0])
    elif kind == "week-year":
        X = unit(curve(rng, u[-1], (1, 2), 1.5)) * curve(rng, u[-2], (1, 2, 3))
    elif kind == "node":
        k, sign = 3.0 ** rng.choice([-1, 1]), rng.choice([-1, 1])
        X = curve(rng, warp((u[0] + sign * u[-1] + rng.uniform()) % 1, k), (1, 2))
        truth = {"k": float(k), "sign": int(sign)}
    elif kind == "amp":
        X = sum(rng.uniform(0.5, 1.5) / h * np.cos(2 * np.pi * (h * u[0] + rng.uniform())) * np.cos(2 * np.pi * (u[-1] + rng.uniform()))
                for h in ((1, 2, 3, 4) if freq == "hourly" else (1, 2, 3)))
    elif kind in ("one shape", "two shapes"):
        P, move = map(unit, profile(rng, u[0], (1, 2, 3, 4) if freq == "hourly" else (1, 2, 3)))
        Y, Y2 = (unit(curve(rng, u[-1], (1, 2), 1.5)) for _ in range(2))
        Y2 = unit(Y2 - (Y[:n] @ Y2[:n]) / (Y[:n] @ Y[:n]) * Y)
        X = unit(P * Y)
        if freq == "hourly":
            Q = unit(curve(rng, u[1], (1, 2, 3)))
            X = X + unit(P * Q) + unit(Q * Y)
        if kind == "two shapes":
            X = X + unit(move * Y2)
    else:
        X = None
    if X is not None:
        fixed = fixed + np.sqrt(size) * unit(X)
    drift = Q = np.zeros(N)
    if kind == "drift":
        drift = np.repeat(np.cumsum(rng.standard_normal(N // d + 1)), d)[:N]
        Q = unit(curve(rng, u[0], shapes[0]))
        drift = (drift - drift[:n].mean()) * np.sqrt(share) / (((drift - drift[:n].mean()) * Q)[:n]).std()
    burn = 500
    e = lfilter([1.0], [1.0, -phi], rng.standard_normal(N + burn))[burn:] * np.sqrt(noise * (1 - phi ** 2))
    y = fixed + level + drift * Q + e

    def target(o):
        h = np.arange(o, o + s["H"])
        return fixed[h] + level[o - 1] + drift[o - 1] * Q[h] + phi ** (h - o + 1) * e[o - 1]
    target.truth = truth
    return y, target, n
