# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Fresh-seed check of the linear head of TwistGlobal (0.23.0, no alpha) against 0.22.0
(verification/global_plan.md, "Changes after results"): the data of verification/global_sim.py
(`draw`), reps 100 to 104 of scenarios 1 to 5 with K = 10, n = 48, and reps 100 to 102 of
scenario 4 with K = 50, n = 48 (28 sets, 400 series), TwistGlobal fitted by `fit_global`.

Usage:  nice -n 19 .venv/bin/python verification/global_head_check.py fit ROOT OUT.json
            (ROOT: the directory holding the twist package to test, e.g. a `git archive` export)
        nice -n 19 .venv/bin/python verification/global_head_check.py compare OLD.json NEW.json
            (writes verification/results/global_head_check.json)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ([(s, 10, 48, r) for s in range(1, 6) for r in range(100, 105)]
        + [(4, 50, 48, r) for r in range(100, 103)])


def fit(root, out):
    sys.path.insert(0, root)
    import twist                                    # before global_sim, which puts the repo first
    import torch
    assert os.path.dirname(os.path.abspath(twist.__file__)) == os.path.join(os.path.abspath(root), "twist")
    sys.path.insert(1, HERE)
    import global_sim as gs
    import warnings
    assert sys.modules["twist"].__file__ == twist.__file__
    torch.set_num_threads(1)
    print("twist", twist.__version__, "from", twist.__file__, flush=True)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gs.fit_global(gs.draw(1, 10, 48, 999), None)                  # warm-up, not timed
        for spec in SETS:
            series = gs.draw(*spec)
            fc, sec, sel = gs.fit_global(series, None)
            rows.append({"set": spec, "seconds": sec, "weight": sel["weight"],
                         "rmse": [gs.rmse(f, s["yh"]) for f, s in zip(fc, series)]})
            print(spec, round(sec, 2), sel["weight"], flush=True)
    with open(out, "w") as f:
        json.dump({"version": twist.__version__, "file": twist.__file__, "rows": rows}, f)


def compare(old_file, new_file):
    import numpy as np
    old, new = (json.load(open(p)) for p in (old_file, new_file))
    rng = np.random.default_rng(0)
    groups = {"all": list(range(len(SETS)))}
    for s, K in [(1, 10), (2, 10), (3, 10), (4, 10), (5, 10), (4, 50)]:
        groups[f"s{s} K{K}"] = [k for k, v in enumerate(SETS) if v[0] == s and v[1] == K]
    logr = [np.log(np.array(n["rmse"]) / np.array(o["rmse"])) for o, n in zip(old["rows"], new["rows"])]
    summary = {}
    for name, idx in groups.items():
        boot = [np.exp(np.mean(np.concatenate([logr[k] for k in rng.choice(idx, len(idx))])))
                for _ in range(10000)]
        summary[name] = {
            "ratio": float(np.exp(np.mean(np.concatenate([logr[k] for k in idx])))),
            "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "weight_old": [old["rows"][k]["weight"] for k in idx],
            "weight_new": [new["rows"][k]["weight"] for k in idx],
            "seconds_old": float(np.mean([old["rows"][k]["seconds"] for k in idx])),
            "seconds_new": float(np.mean([new["rows"][k]["seconds"] for k in idx]))}
    worst = sorted(((float(np.exp(v)), SETS[k], i) for k, lr in enumerate(logr) for i, v in enumerate(lr)),
                   reverse=True)[:10]
    result = {"old": old["version"], "new": new["version"], "groups": summary,
              "worst_new_over_old": [{"ratio": r, "set": s, "series": i} for r, s, i in worst],
              "best_new_over_old": [{"ratio": float(np.exp(v)), "set": SETS[k], "series": i} for v, k, i in
                                    sorted((v, k, i) for k, lr in enumerate(logr) for i, v in enumerate(lr))[:5]]}
    with open(os.path.join(HERE, "results", "global_head_check.json"), "w") as f:
        json.dump(result, f, indent=1)
    for name, g in summary.items():
        print(f"{name:8s} {g['ratio']:.4f} [{g['ci95'][0]:.4f}, {g['ci95'][1]:.4f}]  "
              f"s/fit {g['seconds_old']:.2f} -> {g['seconds_new']:.2f}  w old {g['weight_old']}  new {g['weight_new']}")
    print("worst", result["worst_new_over_old"][:5])
    print("best", result["best_new_over_old"][:3])


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    {"fit": fit, "compare": compare}[sys.argv[1]](*sys.argv[2:])
