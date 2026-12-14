# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Check A: twist against the independent NumPy reference, parameters loaded by set_params."""
import numpy as np
import pytest

import reference_numpy as ref
from helpers import (GENERAL_CONFIGS, SEASONAL_CONFIGS, general_model, random_general_inputs,
                     random_general_params, random_seasonal_params, seasonal_model, stack)

N_SETS = 5          # per configuration: 5 configurations x 5 = 25 parameter sets per model
TOL = 1e-10


def _close(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


@pytest.mark.parametrize("config", GENERAL_CONFIGS, ids=str)
@pytest.mark.parametrize("draw", range(N_SETS))
def test_general_matches_reference(config, draw):
    rng = np.random.default_rng(1000 * draw + GENERAL_CONFIGS.index(config))
    params = random_general_params(rng, *config)
    Xf, t = random_general_inputs(rng, params)
    m = general_model(params)
    err = _close(m.predict(stack(Xf, t)), ref.general_predict(params, Xf, t))
    assert err < TOL, f"prediction discrepancy {err:.3g}"
    # head: re-solve on training-range inputs against the reference solve
    Xf, t = random_general_inputs(rng, params, beyond=False)
    y = rng.normal(size=len(Xf) if Xf is not None else len(t))
    m.ridge = 1e-6
    m.refit_head(stack(Xf, t), y)
    c0, a, e = ref.general_head(params, Xf, t, y, 1e-6)
    p2 = dict(params, c0=c0, a=a, e=e)
    err = _close(m.predict(stack(Xf, t)), ref.general_predict(p2, Xf, t))
    assert err < TOL, f"head fitted-value discrepancy {err:.3g}"


@pytest.mark.parametrize("config", SEASONAL_CONFIGS, ids=str)
@pytest.mark.parametrize("draw", range(N_SETS))
def test_seasonal_matches_reference(config, draw):
    rng = np.random.default_rng(2000 * draw + SEASONAL_CONFIGS.index(config))
    params = random_seasonal_params(rng, *config)
    m0 = max(config[0])
    t = np.concatenate([np.arange(-50.0, 3 * m0),                 # integers, incl. negative
                        rng.uniform(0, 20 * m0, 100),              # non-integers, far beyond
                        -params["t0"][0] + np.arange(4.0) * params["m"][0]])  # u = 0 on clock 0
    m = seasonal_model(params)
    err = _close(m.predict(t), ref.seasonal_predict(params, t))
    assert err < TOL, f"prediction discrepancy {err:.3g}"
    y = rng.normal(size=t.size)
    m.ridge = 1e-6
    m.refit_head(t, y)
    c0, a, e = ref.seasonal_head(params, t, y, 1e-6)
    err = _close(m.predict(t), ref.seasonal_predict(dict(params, c0=c0, a=a, e=e), t))
    assert err < TOL, f"head fitted-value discrepancy {err:.3g}"
