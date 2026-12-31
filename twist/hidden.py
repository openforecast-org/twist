# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The hidden layer of TwistTS (argument `hidden`), above the signals of layer 1.

    x_i           the signals: sines and cosines of the harmonics of every warped clock, in [-1, 1]
    s_j = w_j'x   the mixtures, one per node
    node_j = g(s_j)
    seasonal part = c_0 + (waves of the terms and of all signals) c + (nodes) h

The products of signals of two cycles, which let the shape of one follow the other, are sums of such
nodes: 4 a b = (a + b)^2 - (a - b)^2.

Layer 1 is held. The objective is the mean squared error of what a linear map (the one-step errors of
the level at a held alpha, or the errors about a mean) leaves, plus the ridge, with the head and the level
solved for every value of the weights. It is minimised by Levenberg-Marquardt with exact slopes
(variable projection), from several starts at once: every array below has the starts as its first
axis R, then the nodes J, then the numbers of a node or the observations. In NumPy, as twist/search.py."""

import math

import numpy as np
from scipy.signal import lfilter

from .level import _observed, _ses_parts

BEND, SHIFT, LEAST = math.log(10.0), 10.0, math.log(1e-9)    # limits, as TwistNet.limit_: d and k in
FLOOR = 1e-300                                               # [0.1, 10], mixing weights from 1e-9; |c| <= 10
TOL, MOST_STEPS = 1e-7, 200      # stops at this relative gain, or after so many steps
MOST_HARMONICS, LONGEST = 4, 2   # default_harmonics: of any cycle, and of the longest
BLOCK = 4096                     # observations filtered at once (they stay in the processor's cache)


# ---------------------------------------------------------------- activations
def _square(S, shape):
    return S ** 2, 2 * S, []


def _power(S, shape):
    d = np.exp(shape[0])
    z = np.maximum(1 + S, FLOOR)
    g = np.exp(d * np.log(z))
    return g, d * g / z, [d * g * np.log(z)]


def _tan(S, shape):
    """(2 / pi) atan(k tan(a) + c), a = pi s / 2, as atan2(k sin a + c cos a, cos a): cos a >= 0 for s in
    [-1, 1], so neither the value nor a slope has a pole at the ends."""
    k, c = np.exp(shape[0]), shape[1]
    sin, cos = np.sin(0.5 * math.pi * S), np.cos(0.5 * math.pi * S)
    up = k * sin + c * cos
    size = up ** 2 + cos ** 2
    return (2 / math.pi * np.arctan2(up, cos), k / size,
            [2 / math.pi * k * sin * cos / size, 2 / math.pi * cos ** 2 / size])


class Activation:
    """g with the free numbers of a node: its mixing weights, then the numbers of its shape.

    g(S, shape): (values, slopes by s, [slopes by every free number of the shape]).
    logs: names of the shape numbers -> whether the free number is the logarithm.
    starts: free shape numbers of a node that starts at an eigenvector, and at a random direction.
    bounded: False: w is free and scaled to length 1 (the head takes the scale). True: w = p - q, where
    (p, q) are positive and add up to 1 (a softmax of 2 x signals free numbers), as if every signal came
    with its mirror image, like the angles of Twist; so sum |w_i| < 1 and s lies in (-1, 1)."""

    def __init__(self, g, bounded, logs, starts):
        self.g, self.bounded, self.logs, self.starts = g, bounded, logs, starts

    def split(self, V):
        """(free numbers of the weights, free numbers of the shape, each with an axis for time)."""
        at = V.shape[-1] - len(self.logs)
        return V[..., :at], [V[..., at + i, None] for i in range(len(self.logs))]

    def limited(self, V):
        """The free numbers within their limits, the weights scaled."""
        V = np.array(V, dtype=float)
        a = self.split(V)[0]
        if not self.bounded:
            a /= np.linalg.norm(a, axis=-1, keepdims=True)
            return V
        a -= a.max(-1, keepdims=True)
        a -= np.log(np.exp(a).sum(-1, keepdims=True))
        np.maximum(a, LEAST, out=a)
        for i, log in enumerate(self.logs.values()):
            v, most = V[..., a.shape[-1] + i], BEND if log else SHIFT
            np.clip(v, -most, most, out=v)
        return V

    def _shares(self, V):
        a = self.split(V)[0]
        e = np.exp(a - a.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def weights(self, V):
        if not self.bounded:
            return self.split(V)[0]
        p, q = np.split(self._shares(V), 2, axis=-1)
        return p - q

    def by_free(self, V):
        """Derivatives (R, J, free numbers, weights and shape numbers) of (w, shape) by the free numbers."""
        extra = len(self.logs)
        p = self.weights(V).shape[-1]
        own = V.shape[-1] - extra
        D = np.zeros((*V.shape, p + extra))
        D[..., range(own, own + extra), range(p, p + extra)] = 1.0
        if not self.bounded:
            D[..., :own, :p] = np.eye(p)
        else:                                       # of a softmax: share_l (signed unit vector l - w)
            sign = np.vstack([np.eye(p), -np.eye(p)])
            D[..., :own, :p] = self._shares(V)[..., None] * (sign - self.weights(V)[..., None, :])
        return D

    def free(self, w, shape):
        """The free numbers for weights w (bounded: sum |w_i| < 1, what is left shared evenly) and free
        shape numbers."""
        w = np.asarray(w, dtype=float)
        if self.bounded:
            spare = (1 - np.abs(w).sum(-1, keepdims=True)) / (2 * w.shape[-1])
            with np.errstate(divide="ignore"):                    # sum |w_i| = 1: shares of zero
                w = np.log(np.concatenate([np.maximum(w, 0) + spare, np.maximum(-w, 0) + spare], axis=-1))
        return np.concatenate([w, np.broadcast_to(np.asarray(shape, dtype=float), (*w.shape[:-1], len(self.logs)))], axis=-1)

    def start(self, w, kind):
        """Free numbers of a start at the directions w; kind 0: eigenvectors, 1: random."""
        size = 2 * np.abs(w).sum(-1, keepdims=True) if self.bounded else np.linalg.norm(w, axis=-1, keepdims=True)
        return self.free(w / size, self.starts[kind])

    def natural(self, V):
        """{name: (R, J)} of the shape."""
        return {name: np.exp(v[..., 0]) if log else v[..., 0].copy()
                for (name, log), v in zip(self.logs.items(), self.split(V)[1])}

    def free_shape(self, natural):
        """Free shape numbers, each with an axis for time, from {name: (R, J)}."""
        return [(np.log(natural[name]) if log else np.asarray(natural[name], dtype=float))[..., None]
                for name, log in self.logs.items()]


ACTIVATIONS = {
    "square": Activation(_square, False, {}, ((), ())),
    "power": Activation(_power, True, {"d": True}, ((math.log(2.0),), (math.log(0.5),))),   # d = 1: in the head already
    "tan": Activation(_tan, True, {"k": True, "c": False}, ((0.0, 1.0), (0.0, 1.0))),   # so is k = 1, c = 0
}


# ---------------------------------------------------------------- arguments
def _whole(v, least):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= least


def parse_hidden(hidden, n_periods, activation, harmonics, starts):
    """The number of nodes, or None; ValueError for arguments that do not fit."""
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
    if not _whole(starts, 1):
        raise ValueError("hidden_starts must be a whole number from 1")
    if hidden is None:
        if harmonics is not None:
            raise ValueError("hidden_harmonics needs a hidden layer: set hidden")
        return None
    if isinstance(hidden, (tuple, list)):
        if len(hidden) > 1:
            raise NotImplementedError("several hidden layers are not implemented: give hidden one whole number")
        hidden = hidden[0] if hidden else 0
    if isinstance(hidden, str) and hidden == "clocks":
        hidden = n_periods
    if not _whole(hidden, 1):
        raise ValueError("hidden must be None, 'clocks', a whole number from 1 or a tuple of one such number")
    if n_periods < 2:
        raise ValueError("a hidden layer combines cycles: it needs at least two periods")
    if harmonics is not None:
        given = [harmonics] * n_periods if _whole(harmonics, 0) else harmonics
        if not isinstance(given, (tuple, list)) or len(given) != n_periods or not all(_whole(h, 0) for h in given):
            raise ValueError("hidden_harmonics must be None, a whole number or one whole number per period")
        if not any(given):
            raise ValueError("hidden_harmonics leaves the hidden layer without signals")
    return int(hidden)


def default_harmonics(periods, step):
    """Harmonics of every cycle that feed the hidden layer. Up to 4, and up to 2 for the longest of
    two or more cycles; not above the cap: below half the observations per cycle for the shortest one, half
    the ratio to the next shorter one for the others, since a faster harmonic of a long cycle is as
    fast as a wave around the first harmonic of the shorter one; at least 1. A rule from the
    values tried, (4, 3, 2) for (24, 168, 8766) and (3, 2) for (7, 365.25); untested elsewhere."""
    distinct = sorted(set(periods))
    out = {}
    for i, m in enumerate(distinct):
        cap = int(m / distinct[i - 1] / 2) if i else math.ceil(m / step / 2) - 1
        most = LONGEST if i and i == len(distinct) - 1 else MOST_HARMONICS
        out[m] = max(min(most, cap), 1)
    return [out[m] for m in periods]


def signal_rows(harmonics):
    """Multiplier rows of the harmonics 1, ..., H_j of every clock j."""
    return [[n if i == j else 0 for i in range(len(harmonics))] for j, H in enumerate(harmonics) for n in range(1, H + 1)]


# ---------------------------------------------------------------- the fitted layer
class HiddenLayer:
    """The nodes of all starts. signals: rows of N that feed them; w (R, J, 2 x signals): weights of the sines
    of the signals, then of their cosines; shape {name: (R, J)}; h (R, J): their weights in the head."""

    def __init__(self, activation, signals, own, w, shape, h):
        self.activation, self.signals, self.own = activation, [int(i) for i in signals], int(own)
        self.w, self.h = np.array(w, dtype=float), np.array(h, dtype=float)
        self.shape = {k: np.array(v, dtype=float) for k, v in shape.items()}

    @staticmethod
    def inputs(phases, signals):
        """The signals (2 x signals, observations): not centred, so that they stay in [-1, 1]."""
        g = phases[:, signals].T
        return np.vstack([np.sin(g), np.cos(g)])

    def nodes(self, phases):
        """(R, J, observations)."""
        act = ACTIVATIONS[self.activation]
        return act.g(self.w @ self.inputs(phases, self.signals), act.free_shape(self.shape))[0]

    def effect(self, phases):
        """What the nodes add, averaged over the starts."""
        return np.einsum("rj,rjt->t", self.h, self.nodes(phases)) / len(self.h)

    def params(self):
        """own: the number of rows of N that are terms of layer 1 (the first ones)."""
        return {"activation": self.activation, "signals": list(self.signals), "own": self.own, "w": self.w.copy(),
                **{k: v.copy() for k, v in self.shape.items()}, "h": self.h.copy()}

    @classmethod
    def from_params(cls, p):
        act = ACTIVATIONS[p["activation"]]
        w, shape = np.asarray(p["w"], dtype=float), {k: np.asarray(p[k], dtype=float) for k in act.logs}
        if w.ndim != 3 or w.shape[2] != 2 * len(p["signals"]) or any(np.shape(v) != w.shape[:2] for v in (p["h"], *shape.values())):
            raise ValueError("hidden: w must be starts x nodes x (2 x signals), h and the shapes starts x nodes")
        if act.bounded and np.any(np.abs(w).sum(-1) > 1 + 1e-12):
            raise ValueError(f"hidden: sum |w| must not exceed 1 with activation={p['activation']!r}")
        if any(np.any(shape[k] <= 0) for k, log in act.logs.items() if log):
            raise ValueError("hidden: d and k must be positive")
        return cls(p["activation"], p["signals"], p["own"], w, shape, p["h"])


# ---------------------------------------------------------------- training
class NodeTraining:
    """The objective of the nodes of several starts on one sample.

    t, y: the sample; head (columns, observations): sines of the terms, then their cosines; x: the
    signals; alpha, trend: of the level (alpha None: a constant only). Rows go through the one-step
    errors of SES from a start of zero, then the columns Q of the start and the drift are taken out
    (Frisch-Waugh-Lovell, as twist.level.ses_smoother); with alpha None only the constant is."""

    def __init__(self, t, y, head, x, activation, ridge, alpha=None, trend=None):
        self.act, self.ridge, self.alpha, self.n = ACTIVATIONS[activation], ridge, alpha, len(y)
        if alpha is None:
            self.order, Q = np.arange(self.n), np.ones((self.n, 1))
        else:
            _, i, _, tau = _observed(t)
            self.order = np.argsort(i)
            g = _ses_parts(alpha, tau)[1]
            Q = np.column_stack([g, self.filtered(tau)]) if trend else g[:, None]
        self.Q = np.linalg.qr(Q)[0].T
        self.head, self.x, self.y = head[:, self.order], x[:, self.order], np.asarray(y, dtype=float)[self.order]
        self.E = self.through(np.vstack([self.y, self.head]))
        self.G = self.E @ self.E.T / self.n

    def filtered(self, W):
        return W if self.alpha is None else lfilter([1.0, -1.0], [1.0, self.alpha - 1.0], W, axis=-1)

    def through(self, W):
        W = self.filtered(W)
        return W - (W @ self.Q.T) @ self.Q

    def state(self, V):
        """Values and solved heads at the free numbers V (R, J, numbers). c: weights of the head's
        columns, then of the nodes."""
        S = self.act.weights(V) @ self.x
        g, dg, dshape = self.act.g(S, self.act.split(V)[1])
        Z = self.through(g)
        R, J, m = len(V), V.shape[1], len(self.E)
        G = np.empty((R, m + J, m + J))
        G[:, :m, :m] = self.G
        G[:, m:, :m] = Z @ self.E.T / self.n
        G[:, :m, m:] = np.swapaxes(G[:, m:, :m], 1, 2)
        G[:, m:, m:] = Z @ np.swapaxes(Z, 1, 2) / self.n
        size = self.sizes(G, J)
        A = G[:, 1:, 1:] + self.ridge * size[:, :, None] * np.eye(m + J - 1)
        c = np.linalg.solve(A, G[:, 1:, :1])[..., 0]
        z = np.concatenate([np.ones((R, 1)), -c], axis=1)
        mse = np.einsum("ri,rij,rj->r", z, G, z)
        return {"V": V, "g": g, "dg": dg, "dshape": dshape, "Z": Z, "A": A, "c": c, "mse": mse,
                "f": mse + self.ridge * (size * c ** 2).sum(1)}

    @staticmethod
    def sizes(G, J):
        """Ridge weights: of a sine and its cosine the sum of their mean squares (twist.layers.wave_power);
        twice the mean square of a node, which is alone."""
        d = np.einsum("rii->ri", G)[:, 1:]
        own = d.shape[1] - J
        pair = d[:, :own // 2] + d[:, own // 2:own]
        return np.concatenate([pair, pair, 2 * d[:, own:]], axis=1)

    def normal(self, st):
        """(minus half the gradient of the objective, Gauss-Newton matrix) by the free numbers of every
        start, with the columns of the head taken out."""
        V, h = st["V"], st["c"][:, len(self.E) - 1:, None]
        R, J, p, n = len(V), V.shape[1], len(self.x), self.n
        q = p + len(st["dshape"])
        A = np.concatenate([np.broadcast_to(self.E, (R, *self.E.shape)), st["Z"]], axis=1)
        FF, FA, FQ = np.zeros((R, J * q, J * q)), np.zeros((R, J * q, A.shape[1])), np.zeros((R, J * q, len(self.Q)))
        by_s, by_shape = h * st["dg"], [h * v for v in st["dshape"]]
        F, memory = np.empty((R, J, q, min(BLOCK, n))), np.zeros((R, J, q, 1))
        for lo in range(0, n, BLOCK):               # the change of the fit with w and the shape, head held
            at = slice(lo, min(lo + BLOCK, n))
            B = F[..., :at.stop - lo]
            np.multiply(by_s[:, :, None, at], self.x[:, at], out=B[:, :, :p])
            for i, v in enumerate(by_shape):
                B[:, :, p + i] = v[..., at]
            if self.alpha is not None:
                B, memory = lfilter([1.0, -1.0], [1.0, self.alpha - 1.0], B, axis=-1, zi=memory)
            B = B.reshape(R, J * q, -1)
            FF += B @ np.swapaxes(B, 1, 2)
            FA += B @ np.swapaxes(A[..., at], 1, 2)
            FQ += B @ self.Q[:, at].T
        FF = (FF - FQ @ np.swapaxes(FQ, 1, 2)) / n    # A is free of Q already
        D = self.act.by_free(V)                       # the chain rule from (w, shape) to the free numbers
        k = V.shape[2]
        T = np.zeros((R, J * k, J * q))
        for j in range(J):
            T[:, j * k:(j + 1) * k, j * q:(j + 1) * q] = D[:, j]
        FF, FA = T @ FF @ np.swapaxes(T, 1, 2), T @ FA / n
        z = np.concatenate([np.ones((R, 1)), -st["c"]], axis=1)
        slope = (FA @ z[..., None])[..., 0]
        for j in range(J):                            # the ridge weight of a node moves with it (sizes)
            at = slice(j * k, (j + 1) * k)
            slope[:, at] -= 2 * self.ridge * h[:, j] * FA[:, at, len(self.E) + j]
        return slope, FF - FA[:, :, 1:] @ np.linalg.solve(st["A"], np.swapaxes(FA[:, :, 1:], 1, 2))

    def gradient(self, V):
        """Of the objective by the free numbers."""
        return -2 * self.normal(self.state(V))[0].reshape(np.shape(V))

    def train(self, V, most=MOST_STEPS):
        """Levenberg-Marquardt, every start with its own damping; a start that has stopped is left out.
        Returns the state of all starts, with their numbers of steps and why they stopped."""
        full = self.state(self.act.limited(V))
        R, numbers = len(V), V.shape[1] * V.shape[2]
        damp, steps, stop, active = np.full(R, 1e-3), np.zeros(R, dtype=int), np.full(R, "limit", dtype=object), np.arange(R)
        for _ in range(most):
            if not len(active):
                break
            now = {k: [v[active] for v in w] if k == "dshape" else w[active] for k, w in full.items()}
            slope, J = self.normal(now)
            scale = np.maximum(np.einsum("rii->ri", J), 1e-12 * now["f"][:, None])
            todo, done = np.arange(len(active)), np.zeros(len(active), dtype=bool)
            while len(todo):                        # places in active
                at = active[todo]
                M = J[todo] + (damp[at, None] * scale[todo])[:, :, None] * np.eye(numbers)
                step = np.linalg.solve(M, slope[todo][..., None])[..., 0]
                trial = self.state(self.act.limited(now["V"][todo] + step.reshape(-1, *V.shape[1:])))
                better = trial["f"] < now["f"][todo]
                won = at[better]
                gain = now["f"][todo[better]] - trial["f"][better]
                for k, w in trial.items():
                    if k == "dshape":
                        for v, new in zip(full[k], w):
                            v[won] = new[better]
                    else:
                        full[k][won] = w[better]
                steps[won] += 1
                damp[won] = np.maximum(damp[won] / 10, 1e-9)
                small = gain < TOL * now["f"][todo[better]]
                stop[won[small]], done[todo[better][small]] = "tolerance", True
                todo, at = todo[~better], at[~better]
                damp[at] *= 10
                lost = damp[at] >= 1e8
                stop[at[lost]], done[todo[lost]] = "no step", True
                todo = todo[~lost]
            active = active[~done]
        return {**full, "steps": steps, "stop": stop.tolist()}

    def starts(self, R, J, seed):
        """Free numbers of R starts with J nodes. w'Mw, M = sum_t q_t x_t x_t' with q the errors of the model
        without nodes passed back through the filter, is the inner product of these errors with the
        filtered square of w'x: how well one square node fits them. Start 0: the eigenvectors of M with
        the J largest eigenvalues; start 1: with the J smallest (most negative); the others: random directions."""
        p, rng = len(self.x), np.random.default_rng(seed)
        c = self.state(np.zeros((1, 0, self.act.free(np.zeros((1, p)), self.act.starts[0]).shape[-1])))["c"][0]
        e = self.E[0] - c @ self.E[1:]
        q = self.filtered(e[::-1])[::-1]
        U = np.linalg.eigh((self.x * q) @ self.x.T)[1].T
        ends, V = [U[::-1], U], []
        for r in range(R):
            w = rng.standard_normal((J, p))
            if r < 2:
                w[:min(J, p)] = ends[r][:J]        # more nodes than signals: the rest stay random
            V.append(self.act.start(w, min(r // 2, 1)))
        return np.array(V)

    def intercepts(self, st):
        """c_0 of every start for alpha None: the constant that Q took out."""
        c, m = st["c"], len(self.head)
        return self.y.mean() - c[:, :m] @ self.head.mean(1) - np.einsum("rj,rjt->r", c[:, m:], st["g"]) / self.n
