# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
#
# Independent NumPy reference, written by a separate agent from the "Reference
# specification" alone, without access to the twist/ source or its tests. Do not edit it
# to agree with twist/: a disagreement is a finding.
"""Independent plain-NumPy reference implementation of the twist models (from SPEC.md only)."""
import numpy as np


# ---------------------------------------------------------------- inputs

def _feature_inputs(Xf, lo, hi, eps):
    """Return (n, 2F) inputs: per feature theta/pi then (pi - theta)/pi."""
    Xf = np.asarray(Xf, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    span = hi - lo
    # AMBIGUOUS: constant feature (hi == lo) divides by zero in the spec. Chosen: xs = 0
    # (the centre of the range), so theta = pi/2 and both inputs are 0.5.
    safe_span = np.where(span == 0, 1.0, span)
    scaled = np.where(span == 0, 0.0, 2.0 * (Xf - lo) / safe_span - 1.0)
    xs = (1.0 - eps) * scaled
    xs = np.clip(xs, -(1.0 - eps), 1.0 - eps)
    theta = np.arccos(xs)
    n, F = Xf.shape
    out = np.empty((n, 2 * F))
    out[:, 0::2] = theta / np.pi
    out[:, 1::2] = (np.pi - theta) / np.pi
    return out


def _tau(t, t_lo, t_hi):
    t = np.asarray(t, dtype=np.float64)
    span = t_hi - t_lo
    # AMBIGUOUS: t_hi == t_lo divides by zero. Chosen: tau = 0 everywhere.
    if span == 0:
        return np.zeros_like(t)
    # Not clipped: tau may fall outside [0, 1] for out-of-range t.
    return (t - t_lo) / span


def _power(z, d):
    # AMBIGUOUS: "not clipped" tau means (tau + s_j)/(1 + s_j) < 0 when tau < -s_j, so z_j can be
    # negative and z^d is undefined for non-integer d. Implemented literally: np.power -> NaN.
    # z = 0 gives 0 (d > 0).
    with np.errstate(invalid="ignore"):
        return np.power(z, d)


# ---------------------------------------------------------------- general model

def general_phases(params, Xf, t):
    """Phases g (n, K) of the last hidden layer."""
    eps = params["eps"]
    layers = params["layers"]
    first = layers[0]
    s = first.get("s")

    if Xf is not None and params.get("feat_lo") is not None:
        feat = _feature_inputs(Xf, params["feat_lo"], params["feat_hi"], eps)
    else:
        feat = None

    p = np.asarray(first["p"], dtype=np.float64)          # (H1, n_in)
    H1 = p.shape[0]

    if feat is not None:
        n = feat.shape[0]
        n_feat_in = feat.shape[1]
        z = feat @ p[:, :n_feat_in].T                      # (n, H1)
    else:
        n = np.asarray(t).shape[0]
        n_feat_in = 0
        z = np.zeros((n, H1))

    has_time = t is not None and params.get("t_lo") is not None
    if has_time:
        tau = _tau(t, params["t_lo"], params["t_hi"])     # (n,)
        s = np.asarray(s, dtype=np.float64)                # (H1,)
        time_in = (tau[:, None] + s[None, :]) / (1.0 + s[None, :])   # (n, H1), per-unit input
        z = z + time_in * p[:, n_feat_in][None, :]

    # AMBIGUOUS: the spec says b_j = 0 in the last hidden layer; the contract says it is supplied
    # as zeros. Chosen: use the supplied b as given (no forcing to zero).
    h = np.asarray(first["A"])[None, :] * _power(z, np.asarray(first["d"])[None, :]) \
        + np.asarray(first["b"])[None, :]

    for layer in layers[1:]:
        w = np.asarray(layer["w"], dtype=np.float64)       # (H_l, H_{l-1})
        z = h @ w.T
        h = _power(z, np.asarray(layer["d"])[None, :]) + np.asarray(layer["b"])[None, :]
    return h


def _output(g, c0, a, e):
    return c0 + np.sin(g) @ np.asarray(a, dtype=np.float64) + np.cos(g) @ np.asarray(e, dtype=np.float64)


def _head(g, y, ridge):
    """Minimise mean((y - yhat)^2) + ridge * sum(a^2 + e^2); intercept unpenalised."""
    y = np.asarray(y, dtype=np.float64)
    n, K = g.shape
    Phi = np.hstack([np.ones((n, 1)), np.sin(g), np.cos(g)])
    # Multiply objective by n: ||y - Phi b||^2 + n*ridge*||b[1:]||^2 -> augmented least squares.
    pen = np.sqrt(n * ridge) * np.hstack([np.zeros((2 * K, 1)), np.eye(2 * K)])
    A = np.vstack([Phi, pen])
    rhs = np.concatenate([y, np.zeros(2 * K)])
    # AMBIGUOUS: with ridge = 0 and collinear columns (e.g. a constant phase makes sin/cos collinear
    # with the intercept, or two identical phases) the minimiser is not unique. Chosen: the
    # minimum-norm solution over (c0, a, e) from np.linalg.lstsq (intercept included in the norm).
    beta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return float(beta[0]), beta[1:K + 1].copy(), beta[K + 1:].copy()


def general_predict(params, Xf, t):
    g = general_phases(params, Xf, t)
    return _output(g, params["c0"], params["a"], params["e"])


def general_head(params, Xf, t, y, ridge):
    g = general_phases(params, Xf, t)
    return _head(g, y, ridge)


# ---------------------------------------------------------------- seasonal model

def seasonal_phases(params, t):
    t = np.asarray(t, dtype=np.float64)
    m = np.asarray(params["m"], dtype=np.float64)
    t0 = np.asarray(params["t0"], dtype=np.float64)
    d = np.asarray(params["d"], dtype=np.float64)
    N = np.asarray(params["N"], dtype=np.float64)          # (K, S)
    u = np.mod(t[:, None] + t0[None, :], m[None, :]) / m[None, :]   # (n, S), floor-mod: >= 0
    # AMBIGUOUS: in floating point np.mod of a tiny negative number can return exactly m, giving
    # u = 1 (outside the stated [0, 1)). Chosen: map u >= 1 to 0.
    u = np.where(u >= 1.0, 0.0, u)
    clock = np.where(u == 0.0, 0.0, np.power(np.where(u == 0.0, 1.0, u), d[None, :]))
    return 2.0 * np.pi * clock @ N.T                        # (n, K)


def seasonal_predict(params, t):
    g = seasonal_phases(params, t)
    return _output(g, params["c0"], params["a"], params["e"])


def seasonal_head(params, t, y, ridge):
    g = seasonal_phases(params, t)
    return _head(g, y, ridge)
