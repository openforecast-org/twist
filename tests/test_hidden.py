# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The hidden layer of TwistTS (twist/hidden.py). Its gradients are checked in test_gradcheck.py."""
import warnings

import numpy as np
import pytest
import torch

from twist import TwistGlobal, TwistTS
from twist.hidden import ACTIVATIONS, HiddenLayer, NodeTraining, default_harmonics, signal_rows

torch.set_num_threads(1)
QUICK = dict(n_restarts=2, n_steps=100, screen_steps=None, seed=1)
PERIODS, N = (12.0, 90.0), 540


def series(n=N, seed=1):
    """A short cycle whose amplitude and place follow the long one, a random walk and noise."""
    rng, t = np.random.default_rng(seed), np.arange(n, dtype=float)
    a, b = 2 * np.pi * t / PERIODS[0], 2 * np.pi * t / PERIODS[1]
    return t, (20 + np.cumsum(0.05 * rng.standard_normal(n)) + np.sin(b) + (1 + 0.6 * np.cos(b)) * np.sin(a)
               + 0.4 * np.sin(b) * np.cos(a) + 0.1 * rng.standard_normal(n))


def model(**kw):
    return TwistTS(**{"periods": PERIODS, "harmonics": [3, 0], "hidden": "clocks", **QUICK, **kw})


@pytest.fixture(scope="module")
def fitted():
    t, y = series()
    return {a: model(activation=a, hidden_starts=2).fit(t[:480], y[:480]) for a in ACTIVATIONS}


def problem(ridge=1e-6, alpha=0.3, activation="square", rows=((1, 0), (2, 0), (0, 1), (0, 2))):
    """A sample with unwarped clocks whose head has the harmonics `rows`; the signals are the first of each clock."""
    t, y = series()
    g = 2 * np.pi * np.array(rows) @ np.array([t / m for m in PERIODS])
    head, x = np.vstack([np.sin(g), np.cos(g)]), HiddenLayer.inputs(g.T, [0, 2])
    return NodeTraining(t, y, head, x, activation, ridge, alpha, "theta" if alpha else None), head, x, y


def errors(p, st):
    """The filtered errors of start 0: (I - S)(y - fit), up to the factor of the level."""
    K = len(p.head)
    return p.E[0] - st["c"][0, :K] @ p.E[1:] - st["c"][0, K:] @ st["Z"][0]


# ---------------------------------------------------------------- the nodes
@pytest.mark.parametrize("alpha", [0.3, None])
def test_square_nodes_span_the_cross_terms(alpha):
    """(a + b)^2 and (a - b)^2 against a^2 + b^2 and ab; and one square of a + b, whose a^2 and b^2 are in the head
    (second harmonics), against ab. No ridge, as it depends on how a space is written in columns."""
    p, head, x, _ = problem(0.0, alpha)
    a, b = x[0], x[3]
    for w, columns in (([[1, 0, 0, 1], [1, 0, 0, -1]], [a * a + b * b, a * b]), ([[1, 0, 0, 1]], [a * b])):
        w = np.array(w[:1] if len(w) == 1 else w, dtype=float)
        # a^2 + b^2 is in the head too, so the least-norm solution stands for both fits
        nodes = (w @ x) ** 2
        fits = []
        for extra in (nodes, np.array(columns)):
            X = p.through(np.vstack([head, extra])).T
            fits.append(X @ np.linalg.lstsq(X, p.E[0], rcond=1e-10)[0])
        assert np.abs(fits[0] - fits[1]).max() < 1e-10
        if len(w) == 1:
            st = p.state(p.act.limited(w[None]))
            assert np.abs(p.E[0] - errors(p, st) - fits[1]).max() < 1e-10


@pytest.mark.parametrize("activation, shape", [("power", [0.0]), ("tan", [0.0, 0.0])])
def test_nodes_at_the_identity_add_nothing(activation, shape):
    """d = 1, or k = 1 and c = 0: g(s) is 1 + s or s, whose signals are in the head."""
    p = problem(activation=activation)[0]
    w = np.random.default_rng(1).standard_normal((1, 2, 4))
    w *= 0.9 / np.abs(w).sum(-1, keepdims=True)
    V = p.act.free(w, shape)
    assert np.abs(p.act.weights(V) - w).max() < 1e-14
    s = w @ p.x
    st, none = p.state(V), p.state(V[:, :0])
    assert np.abs(st["g"] - (s + (activation == "power"))).max() < 1e-14
    assert np.abs(errors(p, st) - errors(p, none)).max() < 1e-5 * p.y.std()      # the ridge alone: 1e-6


def test_activations_in_closed_form():
    s = np.linspace(-1, 1, 41)[None, None]
    inside = s[..., 1:-1]
    power, tan = ACTIVATIONS["power"], ACTIVATIONS["tan"]
    assert np.allclose(power.g(inside, power.free_shape({"d": np.array([[2.5]])}))[0], (1 + inside) ** 2.5, rtol=1e-13)
    shape = tan.free_shape({"k": np.array([[0.4]]), "c": np.array([[0.7]])})
    assert np.allclose(tan.g(inside, shape)[0], 2 / np.pi * np.arctan(0.4 * np.tan(np.pi * inside / 2) + 0.7), atol=1e-13)
    g, slope, _ = tan.g(s, shape)
    assert np.allclose(g[0, 0, [0, -1]], [-1, 1]) and np.allclose(slope[0, 0, [0, -1]], 1 / 0.4)     # no pole at the ends


@pytest.mark.parametrize("activation", list(ACTIVATIONS))
def test_starts_together_equal_one_by_one(activation):
    p = problem(activation=activation)[0]
    V = p.starts(4, 2, 0)
    together, alone = p.train(V, 12), [p.train(v[None], 12) for v in V]
    assert together["steps"].tolist() == [int(a["steps"][0]) for a in alone]
    assert np.allclose(together["f"], [a["f"][0] for a in alone], rtol=1e-8, atol=0)
    assert np.all(together["f"] < p.state(p.act.limited(V))["f"])


# ---------------------------------------------------------------- the model
def test_layer_one_is_the_ordinary_fit(fitted):
    """The clock without harmonics takes no part in it and stays unwarped."""
    t, y = series()
    plain, m = TwistTS(periods=PERIODS[:1], harmonics=3, **QUICK).fit(t[:480], y[:480]), fitted["square"]
    a, b = plain.get_params(), m.get_params()
    assert a["t0"][0] == b["t0"][0] and a["k"][0] == b["k"][0] and b["k"][1] == 1.0
    assert a["level"]["alpha"] == b["level"]["alpha"]
    assert b["N"].tolist() == [[1, 0], [2, 0], [3, 0], [4, 0], [0, 1], [0, 2]] and b["hidden"]["own"] == 3


def test_the_hidden_layer_catches_the_interaction(fitted):
    """The spread of the forecast errors, which leaves out most of the drift of the random walk."""
    t, y = series()
    plain = model(hidden=None, harmonics=[3, 2]).fit(t[:480], y[:480])
    spread = lambda m: np.std(m.predict(t[480:]) - y[480:])
    assert spread(fitted["square"]) < 0.7 * spread(plain)


def test_forecasts_are_averages_over_the_starts(fitted):
    """Every start alone, with its own level, against the averaged model."""
    from twist.level import ses_fit
    t, y = series()
    m, out = fitted["square"], []
    d, layer, t0, new = m.diagnostics_["hidden"], m.hidden_, t[:480], t[480:]
    for r in range(2):
        def net(times):
            return m._waves(times) @ np.r_[d["a"][r], d["e"][r]] + layer.h[r] @ layer.nodes(m.phases(times))[r]
        _, level, record = ses_fit(t0, y[:480] - net(t0), "theta", alpha=m.level_["alpha"])
        out.append(level[-1] + record["slope"] * (new - t0[-1]) + net(new))
    assert np.abs(np.mean(out, axis=0) - m.predict(new)).max() < 1e-9


@pytest.mark.parametrize("activation", list(ACTIVATIONS))
def test_parameters_round_trip(fitted, activation):
    t, y = series()
    m = fitted[activation]
    p = m.get_params()
    assert p["hidden"]["w"].shape == (2, 2, 12) and p["hidden"]["h"].shape == (2, 2)
    other = TwistTS(periods=PERIODS, harmonics=0).set_params(p)
    assert np.allclose(other.predict(t), m.predict(t), rtol=0, atol=1e-11)          # k passes through its logarithm
    assert (other.hidden, other.activation, other.hidden_starts, other.hidden_harmonics) == (2, activation, 2, [4, 2])
    for key, v in p["hidden"].items():
        assert np.array_equal(v, other.get_params()["hidden"][key])
    a, b = other.refit_head(t[:480], y[:480] + 1).predict(t), TwistTS(periods=PERIODS, harmonics=0).set_params(p)
    assert np.allclose(a, b.refit_head(t[:480], y[:480]).predict(t) + 1, atol=1e-6)
    words = m.report()["architecture"]
    assert "2 nodes" in words["hidden layer"] and activation in words["hidden layer"] and "not unique" in words["note"]
    assert m.hidden_values(t[:5])[2].shape == (5, 2, 2) and m.phases(t[:5]).shape == (5, 6)


@pytest.mark.parametrize("smoother", ["ses", None])
def test_other_levels_gaps_and_order(smoother):
    """Missing values are left out, and the order of the rows does not matter."""
    t, y = series()
    y[100:130] = np.nan
    m = model(smoother=smoother, hidden_starts=2).fit(t[:480], y[:480])
    p = np.random.default_rng(1).permutation(480)
    other = model(smoother=smoother, hidden_starts=2).fit(t[p], y[p])
    assert np.isfinite(m.predict(t)).all()
    assert m.diagnostics_["mse"] < 0.7 * np.nanvar(y[:480])
    assert np.allclose(m.predict(t[480:]), other.predict(t[480:]), atol=1e-3)


def test_fitting_again_and_starting_from_a_fit():
    t, y = series()
    m = model(hidden_starts=1)
    first = m.fit(t, y).predict(t)
    assert np.array_equal(m.fit(t, y).predict(t), first)
    again = model(hidden_starts=1).fit(t, y, start=m.get_params())
    assert again.multipliers == m.multipliers and np.isfinite(again.predict(t)).all()


# ---------------------------------------------------------------- arguments
def test_default_harmonics():
    assert default_harmonics([24.0, 168.0, 8766.0], 1.0) == [4, 3, 2]
    assert default_harmonics([7.0, 365.25], 1.0) == [3, 2]
    assert default_harmonics([24.0, 24.0, 168.0], 1.0) == [4, 4, 2]
    assert default_harmonics([12.0, 12.5], 1.0) == [4, 1]
    assert signal_rows([2, 1]) == [[1, 0], [2, 0], [0, 1]]


def test_arguments():
    assert TwistTS().hidden is None
    assert model().hidden == model(hidden=2).hidden == model(hidden=(2,)).hidden == 2
    with pytest.raises(NotImplementedError, match="several hidden layers"):
        model(hidden=(3, 2))
    for kw, words in ((dict(periods=(24,), harmonics=3), "at least two periods"), (dict(hidden=0), "hidden must be"),
                      (dict(hidden="auto"), "hidden must be"), (dict(activation="cube"), "activation"),
                      (dict(hidden_harmonics=[1]), "hidden_harmonics"), (dict(hidden_harmonics=0), "without signals"),
                      (dict(hidden=None, hidden_harmonics=2), "needs a hidden layer"), (dict(hidden_starts=0), "hidden_starts"),
                      (dict(smoother="lowess"), "smoother")):
        with pytest.raises(ValueError, match=words):
            model(**kw)
    t, y = series(200)
    with pytest.raises(ValueError, match="features"):
        model().fit(t, y, X=t)
    with pytest.raises(ValueError, match="layer 1 has no harmonics"):
        model(harmonics=0).fit(t, y)
    with pytest.raises(TypeError, match="hidden"):
        TwistGlobal(periods=PERIODS, hidden="clocks")


def test_hidden_harmonics_as_given():
    t, y = series()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = model(hidden=1, hidden_harmonics=[2, 1], hidden_starts=1).fit(t, y)
    assert m.diagnostics_["hidden"]["harmonics"] == [2, 1] and len(m.hidden_.signals) == 3
