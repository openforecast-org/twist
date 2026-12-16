# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Check D: self-recovery on noise-free data simulated from TWIST with known parameters,
and the two signals of the first report. Default settings unless a row says otherwise.

Usage:  python verification/self_recovery.py JOB      (one job per process)
        python verification/self_recovery.py summary  (table from the saved results)
Jobs: gen1 gen2 gen3 sea1 sea2 (each: perturbed start, default and lambda_exponent=1e-3, then 20
restarts from the default initialisation), sig1 sig2 (20 restarts, default), sig1s sig2s
(20 restarts, init='spread', not default).
"""
import copy
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twist import SeasonalTwist, Twist  # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), "results")
TOL_D = 0.05            # "reached the true exponent": |d - d_true| < 0.05
N_RESTARTS = 20


# ---------------------------------------------------------------- true models
def general_truth(name):
    if name == "gen1":    # time only, one hidden layer of 2 units
        t = np.arange(300.0)
        params = {"eps": 0.01, "feat_lo": None, "feat_hi": None, "t_lo": 0.0, "t_hi": 299.0,
                  "layers": [{"p": np.ones((2, 1)), "A": np.array([20.0, 45.0]),
                              "d": np.array([1.4, 0.75]), "b": np.zeros(2), "s": np.array([0.03, 0.1])}],
                  "c0": 0.3, "a": np.array([1.0, -0.6]), "e": np.array([0.4, 0.5])}
        return params, t[:, None], dict(time=0), (2,)
    if name == "gen3":    # gen2 with the second-layer exponent at 1 (fitted with it fixed at 1)
        params, X, cols, hidden = general_truth("gen2")
        params["layers"][1]["d"] = np.ones(2)
        return params, X, cols, hidden
    if name == "gen2":    # one feature + time, 4-2, default sharing (individual, shared)
        rng = np.random.default_rng(7)
        n = 400
        t = np.arange(float(n))
        x = rng.uniform(-2, 2, n)
        params = {"eps": 0.01, "feat_lo": np.array([x.min()]), "feat_hi": np.array([x.max()]),
                  "t_lo": 0.0, "t_hi": n - 1.0,
                  "layers": [{"p": rng.dirichlet(np.ones(3), 4), "A": np.array([6.0, 10.0, 15.0, 25.0]),
                              "d": np.array([1.3, 0.8, 1.1, 1.6]), "b": np.array([0.5, 0.0, 1.0, 0.2]),
                              "s": np.array([0.05, 0.02, 0.1, 0.04])},
                             {"w": rng.lognormal(0, 0.5, (2, 4)) / 4, "d": np.array([1.2, 1.2]),
                              "b": np.zeros(2)}],
                  "c0": 0.0, "a": np.array([0.8, -0.5]), "e": np.array([0.3, 0.6])}
        return params, np.column_stack([x, t]), dict(features=[0], time=1), (4, 2)
    raise KeyError(name)


def seasonal_truth(name):
    if name == "sea1":
        t = np.arange(24 * 60.0)
        params = {"m": np.array([24.0]), "t0": np.array([3.0]), "d": np.array([1.6]),
                  "N": np.array([[1], [2]]), "c0": 0.1, "a": np.array([1.0, 0.4]), "e": np.array([-0.5, 0.3])}
        return params, t, dict(periods=[24], harmonics=2)
    if name == "sea2":
        t = np.arange(24 * 7 * 10.0)
        params = {"m": np.array([24.0, 168.0]), "t0": np.array([2.0, 30.0]), "d": np.array([0.7, 1.3]),
                  "N": np.array([[1, 0], [2, 0], [0, 1], [1, 1]]), "c0": 0.0,
                  "a": np.array([1.0, 0.4, 0.7, 0.3]), "e": np.array([-0.5, 0.3, 0.2, -0.4])}
        return params, t, dict(periods=[24, 168], harmonics=[2, 1], cross_terms=[{0: 1, 1: 1}])
    raise KeyError(name)


def perturb(params, rng, rel=0.03):
    """Multiply every natural parameter by exp(rel * N(0,1)); renormalise mixing weights."""
    q = copy.deepcopy(params)
    f = lambda v: v * np.exp(rel * rng.normal(size=np.shape(v)))   # noqa: E731
    if "layers" in q:
        for L in q["layers"]:
            shared = np.ptp(L["d"]) == 0
            for k in ("A", "d", "b", "s", "w", "p"):
                if L.get(k) is not None:
                    L[k] = f(L[k])
            if shared:                 # a shared layer keeps one exponent
                L["d"] = np.full_like(L["d"], L["d"][0])
            if "p" in L:
                L["p"] = L["p"] / L["p"].sum(1, keepdims=True)
        q["layers"][-1]["b"] = np.zeros_like(q["layers"][-1]["b"])
    else:
        q["t0"], q["d"] = f(q["t0"]), f(q["d"])
    return q


def exps(model):
    r = model.report()
    return [np.asarray(x) for x in r["exponents"]] if isinstance(r["exponents"], list) else [np.asarray(r["exponents"])]


def true_exps(params):
    return [np.asarray(L["d"]) for L in params["layers"]] if "layers" in params else [np.asarray(params["d"])]


def match(d_fit, d_true, exchangeable):
    """Max |d - d_true| over all units; units within a layer are exchangeable in the
    general model, so they are compared sorted."""
    err = 0.0
    for a, b in zip(d_fit, d_true):
        a, b = (np.sort(a), np.sort(b)) if exchangeable else (a, b)
        err = max(err, float(np.max(np.abs(a - b))))
    return err


# ---------------------------------------------------------------- jobs
def run_model_job(name):
    general = name.startswith("gen")
    if general:
        params, X, cols, hidden = general_truth(name)
        y = Twist(hidden=hidden, sharing=None).set_params(params, **{k: v for k, v in cols.items()}).predict(X)
        fixed = {"fix_exponents": [1]} if name == "gen3" else {}
        if name != "gen1":
            fixed["init"] = "spread"    # the default with features when the results were saved
        make = lambda **kw: Twist(hidden=hidden, **fixed, **kw)                    # noqa: E731
        fit = lambda m, **kw: m.fit(X, y, **cols, **kw)                             # noqa: E731
    else:
        params, X, cfg = seasonal_truth(name)
        y = SeasonalTwist(periods=[1]).set_params(params).predict(X)
        make = lambda **kw: SeasonalTwist(level=None, **cfg, screen_steps=None, **kw)                              # noqa: E731
        fit = lambda m, **kw: m.fit(X, y, **kw)                                     # noqa: E731
    d_true = true_exps(params)
    var_y = float(np.var(y))
    out = {"job": name, "var_y": var_y, "true_d": [d.tolist() for d in d_true]}
    rng = np.random.default_rng(123)
    start = perturb(params, rng)
    if name == "gen3":
        start["layers"][1]["d"] = np.ones(2)      # held fixed at 1
    for label, kw in (("perturbed_default", {}), ("perturbed_lambda1e-3", {"lambda_exponent": 1e-3})):
        m = fit(make(n_restarts=1, **kw), start=start)
        out[label] = {"mse_over_var": m.diagnostics_["mse"] / var_y,
                      "max_d_error": match(exps(m), d_true, general),
                      "d": [d.tolist() for d in exps(m)]}
    tic = time.time()
    m = fit(make(n_restarts=N_RESTARTS))
    out["restarts_seconds"] = time.time() - tic
    rows = []
    for r in m.diagnostics_["restarts"]:
        d_fit = [np.asarray(x) for x in r["exponents"]] if isinstance(r["exponents"], list) else [np.asarray(r["exponents"])]
        rows.append({"mse_over_var": r["mse"] / var_y, "max_d_error": match(d_fit, d_true, general),
                     "d": [d.tolist() for d in d_fit]})
    out["restarts"] = rows
    out["init_used"] = getattr(m, "init_used_", "n/a")
    return out


def run_signal_job(name):
    spread = name.endswith("s")
    base = name.rstrip("s")
    rng = np.random.default_rng(1)
    if base == "sig1":
        n, cyc, d_true = 200, 3, 1.5
    else:
        n, cyc, d_true = 400, 6, 1.6
    t = np.linspace(0, 1, n)
    y = np.sin(2 * np.pi * cyc * t ** d_true) + 0.1 * rng.normal(size=n)
    kw = {"init": "spread"} if spread else {}
    tic = time.time()
    m = Twist(hidden=(1,), n_restarts=N_RESTARTS, **kw).fit(t[:, None], y, time=0)
    rows = [{"mse": r["mse"], "d": float(r["exponents"][0][0]),
             "max_d_error": abs(float(r["exponents"][0][0]) - d_true)} for r in m.diagnostics_["restarts"]]
    return {"job": name, "true_d": [[d_true]], "signal": f"sin(2 pi {cyc} t^{d_true}), n={n}, noise sd 0.1",
            "init_used": m.init_used_, "restarts": rows, "restarts_seconds": time.time() - tic}


def summary():
    lines = ["| job | init | perturbed start: MSE/var(y), max d error (default lambda=0 / lambda=1e-3) | "
             "restarts reaching true d (|err|<0.05) | d range over restarts | best-restart d |",
             "|---|---|---|---|---|---|"]
    for f in sorted(os.listdir(OUT)):
        if f[:3] not in ("gen", "sea", "sig") or "_" in f:    # results of the other scripts
            continue
        r = json.load(open(os.path.join(OUT, f)))
        rows = r["restarts"]
        ok = sum(x["max_d_error"] < TOL_D for x in rows)
        ds = np.array([np.concatenate([np.ravel(v) for v in x["d"]]) if isinstance(x["d"], list) else [x["d"]]
                       for x in rows])
        rng_txt = "; ".join(f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(ds.min(0), ds.max(0)))
        key = "mse_over_var" if "mse_over_var" in rows[0] else "mse"
        best = rows[int(np.argmin([x[key] for x in rows]))]
        best_txt = ", ".join(f"{v:.3f}" for v in np.concatenate([np.ravel(v) for v in best["d"]])
                             ) if isinstance(best["d"], list) else f"{best['d']:.3f}"
        if "perturbed_default" in r:
            p0, p1 = r["perturbed_default"], r["perturbed_lambda1e-3"]
            pert = (f"{p0['mse_over_var']:.1e}, {p0['max_d_error']:.3f} / "
                    f"{p1['mse_over_var']:.1e}, {p1['max_d_error']:.4f}")
        else:
            pert = "—"
        truth = "; ".join(", ".join(f"{v:g}" for v in d) for d in r["true_d"])
        lines.append(f"| {r['job']} (true d {truth}) | {r['init_used']} | {pert} | {ok}/{len(rows)} | "
                     f"{rng_txt} | {best_txt} |")
    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "summary":
        summary()
    else:
        os.makedirs(OUT, exist_ok=True)
        res = run_signal_job(job) if job.startswith("sig") else run_model_job(job)
        json.dump(res, open(os.path.join(OUT, f"{job}.json"), "w"), indent=1)
        print(job, "done")
