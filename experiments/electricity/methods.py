# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The Python methods of the electricity experiment: seasonal naive, TwistTS, TwistGlobal,
linear regression, random forest and LightGBM. Every one forecasts the mean (squared-error
training, no transformation of y).

The regressions and the machine-learning methods use only time-series features, as TwistTS
does (a level or trend and the daily and weekly cycles), no lags of y and no annual position:
* hourly: the time t (hours), the hour of the day (0-23) and the day of the week (0-6);
  the linear regression uses t and dummies of the hour of the week (168 levels);
* daily: the time t (days) and the day of the week; the linear regression t and its dummies.
LightGBM and the random forest are tuned by a rolling origin inside the training window
(common.N_TUNE_ORIGINS origins, H apart, at its end; mean squared error), over the
candidate settings below (6 each: the same budget).
"""
import time
import warnings

import numpy as np

from common import FREQS, N_TUNE_ORIGINS

RF_GRID = [{"min_samples_leaf": leaf, "max_features": mf}
           for leaf in (1, 5, 20) for mf in (1.0, 0.5)]
LGBM_GRID = [{"num_leaves": nl, "n_estimators": ne}
             for nl in (15, 63) for ne in (100, 300, 1000)]
RF_TREES = 200
LGBM_RATE = 0.05


def calendar(t, freq):
    """(hour of day, day of week, hour of week) for hourly t, (None, day of week, None) daily.
    t counts from 2000-01-01 00:00 (a Saturday), so the phases are those of the calendar."""
    if freq == "hourly":
        ti = np.rint(t).astype(int)
        return ti % 24, (ti // 24) % 7, ti % 168
    return None, np.rint(t).astype(int) % 7, None


def features(t, freq):
    hod, dow, _ = calendar(t, freq)
    cols = [t] + ([hod] if hod is not None else []) + [dow]
    return np.column_stack(cols).astype(float)


def snaive(t, y, t_new, freq, **_):
    m = FREQS[freq]["snaive"]
    k = np.arange(len(t_new))
    return y[len(y) - m + (k % m)], {}


def lr(t, y, t_new, freq, **_):
    def design(tt):
        _, dow, how = calendar(tt, freq)
        cyc, m = (how, 168) if freq == "hourly" else (dow, 7)
        D = np.zeros((len(tt), m))
        D[np.arange(len(tt)), cyc] = 1.0
        return np.column_stack([tt - t[-1], D])     # t centred at the origin; dummies span 1
    beta, *_ = np.linalg.lstsq(design(t), y, rcond=None)
    return design(t_new) @ beta, {}


def _rf(params, seed):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=RF_TREES, random_state=seed, n_jobs=1, **params)


def _lgbm(params, seed):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(learning_rate=LGBM_RATE, random_state=seed, n_jobs=1, verbose=-1,
                         deterministic=True, force_row_wise=True, **params)


def tune(make, grid, t, y, freq, H, seed):
    """Rolling origin inside the training window: the candidate with the lowest MSE of its
    H-step forecasts from N_TUNE_ORIGINS origins at the end of the window, H apart."""
    X = features(t, freq)
    scores = []
    for params in grid:
        err = []
        for i in range(N_TUNE_ORIGINS, 0, -1):
            cut = len(y) - i * H
            stop = cut + H
            model = make(params, seed).fit(X[:cut], y[:cut])
            err.append(np.mean((model.predict(X[cut:stop]) - y[cut:stop]) ** 2))
        scores.append(float(np.mean(err)))
    best = int(np.argmin(scores))
    return grid[best], scores


def _tuned(make, grid, t, y, t_new, freq, seed):
    H = len(t_new)
    params, scores = tune(make, grid, t, y, freq, H, seed)
    model = make(params, seed).fit(features(t, freq), y)
    return model.predict(features(t_new, freq)), {"chosen": params, "tune_mse": scores}


def rf(t, y, t_new, freq, seed=0, **_):
    return _tuned(_rf, RF_GRID, t, y, t_new, freq, seed)


def lgbm(t, y, t_new, freq, seed=0, **_):
    return _tuned(_lgbm, LGBM_GRID, t, y, t_new, freq, seed)


def twistts(t, y, t_new, freq, seed=0, warp="power", **_):
    from twist import TwistTS
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = TwistTS(periods=FREQS[freq]["periods"], seed=seed, warp=warp).fit(t, y)
        fc = m.predict(t_new)
    d = m.diagnostics_
    info = {"terms": [str(x) for x in m.term_labels], "n_terms": len(m.term_labels),
            "warnings": [str(w.message)[:200] for w in caught],
            "nonfinite_restarts": sum(bool(r.get("nonfinite")) for r in d.get("restarts", [])),
            "aliasing": bool(d.get("aliasing", False)),
            "floor_hits_final": int(d.get("floor_hits_final", 0)), "mse": float(d.get("mse", np.nan))}
    return np.asarray(fc, float), info


def twistts_tan(t, y, t_new, freq, seed=0, **_):
    return twistts(t, y, t_new, freq, seed=seed, warp="tan")


def twistglobal(panel, t_new, freq, seed=0, warp="power"):
    """panel: list of (label, t, y). Returns {label: forecast}, info."""
    from twist import TwistGlobal
    t = np.concatenate([p[1] for p in panel])
    y = np.concatenate([p[2] for p in panel])
    lab = np.concatenate([[p[0]] * len(p[1]) for p in panel])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = TwistGlobal(periods=FREQS[freq]["periods"], seed=seed, warp=warp).fit(t, y, lab)
        fc = {p[0]: np.asarray(m.predict(t_new, np.full(len(t_new), p[0])), float) for p in panel}
    info = {"warnings": [str(w.message)[:200] for w in caught]}
    for key in ("converged", "n_iter", "objective", "lambda", "weight"):
        if key in m.diagnostics_:
            info[key] = _plain(m.diagnostics_[key])
    return fc, info


def twistglobal_tan(panel, t_new, freq, seed=0):
    return twistglobal(panel, t_new, freq, seed=seed, warp="tan")


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)[:200]


PY_METHODS = {"snaive": snaive, "lr": lr, "rf": rf, "lgbm": lgbm, "twistts": twistts, "twistts_tan": twistts_tan}
GLOBAL_METHODS = {"twistglobal": twistglobal, "twistglobal_tan": twistglobal_tan}


def run_py(method, t, y, t_new, freq, seed=0):
    """Fit and forecast; returns (forecast or None, info with seconds and error)."""
    tic = time.process_time()
    wall = time.time()
    try:
        fc, info = PY_METHODS[method](t, y, t_new, freq, seed=seed)
        fc = np.asarray(fc, float)
        ok = fc.shape == (len(t_new),) and np.all(np.isfinite(fc))
        info.update({"failed": not ok, "error": None if ok else "non-finite or wrong length"})
    except Exception as e:                       # a failure is recorded, not hidden
        fc, info = None, {"failed": True, "error": f"{type(e).__name__}: {e}"[:300]}
    info["cpu_seconds"] = time.process_time() - tic
    info["wall_seconds"] = time.time() - wall
    return (fc if not info["failed"] else None), info
