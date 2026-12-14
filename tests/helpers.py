# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Random natural parameters and inputs for the verification tests."""
import numpy as np

from twist import SeasonalTwist, Twist

GENERAL_CONFIGS = [  # (n_features, has_time, hidden)
    (1, False, (3,)),
    (0, True, (4,)),
    (0, True, (5, 3)),
    (2, True, (4, 3)),
    (1, True, (6, 4, 2)),
]


def random_d(rng, size):
    """Exponents on both sides of 1: d = exp(U(-0.7, 0.7))."""
    return np.exp(rng.uniform(-0.7, 0.7, size))


def random_general_params(rng, F, has_time, hidden, shared_later=False):
    n_in = 2 * F + (1 if has_time else 0)
    layers = []
    for i, H in enumerate(hidden):
        last = i == len(hidden) - 1
        b = np.zeros(H) if last else rng.uniform(0, 2, H)
        if i == 0:
            layers.append({"p": rng.dirichlet(np.ones(n_in), H), "A": np.exp(rng.uniform(0, 4, H)),
                           "d": random_d(rng, H), "b": b,
                           "s": np.exp(rng.uniform(-4, -0.5, H)) if has_time else None})
        else:
            d = np.full(H, random_d(rng, 1)[0]) if shared_later else random_d(rng, H)
            layers.append({"w": rng.lognormal(0, 1, (H, hidden[i - 1])) / hidden[i - 1],
                           "d": d, "b": b})
    K = hidden[-1]
    return {"eps": 0.01,
            "feat_lo": rng.normal(0, 1, F) - 2 if F else None,
            "feat_hi": rng.normal(0, 1, F) + 2 if F else None,
            "t_lo": 10.0 if has_time else None, "t_hi": 110.0 if has_time else None,
            "layers": layers, "c0": rng.normal(), "a": rng.normal(size=K), "e": rng.normal(size=K)}


def random_general_inputs(rng, params, n=60, beyond=True):
    """Features partly outside the training range; times up to 50% past the end."""
    Xf = t = None
    if params["feat_lo"] is not None:
        lo, hi = params["feat_lo"], params["feat_hi"]
        span = hi - lo
        Xf = lo + span * rng.uniform(-0.3 if beyond else 0, 1.3 if beyond else 1, (n, len(lo)))
    if params["t_lo"] is not None:
        top = 1.5 if beyond else 1.0
        t = params["t_lo"] + (params["t_hi"] - params["t_lo"]) * np.sort(rng.uniform(0, top, n))
        t[0] = params["t_lo"]
    return Xf, t


def stack(Xf, t):
    cols = ([] if Xf is None else [Xf]) + ([] if t is None else [t[:, None]])
    return np.hstack(cols)


def general_model(params, sharing="individual", **kw):
    """sharing='individual' in every layer, or 'default' (individual first, shared later)."""
    L = len(params["layers"])
    m = Twist(hidden=tuple(len(l["d"]) for l in params["layers"]),
              sharing=None if sharing == "default" else ["individual"] * L, **kw)
    return m.set_params(params)


SEASONAL_CONFIGS = [  # (periods, multiplier rows)
    ([24.0], [[1], [2], [3]]),
    ([7.0], [[1], [3]]),
    ([24.0, 168.0], [[1, 0], [2, 0], [0, 1], [1, 1]]),
    ([12.0, 52.18], [[1, 0], [0, 2], [1, -1]]),
    ([24.0, 24.0, 168.0], [[1, 0, 0], [0, 2, 0], [0, 0, 1], [1, 1, 0], [0, 1, -2]]),
]


def random_seasonal_params(rng, periods, N):
    m = np.array(periods)
    K = len(N)
    return {"m": m, "t0": rng.uniform(-1, 1, len(m)) * m, "d": random_d(rng, len(m)),
            "N": np.array(N), "c0": rng.normal(), "a": rng.normal(size=K), "e": rng.normal(size=K)}


def seasonal_model(params, **kw):
    return SeasonalTwist(periods=list(params["m"]), harmonics=[[]] * len(params["m"]), **kw).set_params(params)
