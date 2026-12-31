# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Checks of the hidden layer of the package (twist/hidden.py) in numbers; the same ones are tests in tests/test_hidden.py.
  1 hidden=None: the fits of tests/default_cases.py and two fits with all defaults, against the package of the commit
    --reference (its folder twist/ is unpacked to a temporary folder and run in a process of its own);
  2 on a simulated hourly series: square nodes set by hand against a fit on the products they span, power at d = 1 and tan at
    k = 1, c = 0 against no nodes, with the ridge of the package and with a ridge of 1e-12: errors after the filter of the
    level, largest difference in standard deviations of the series;
  3 the slopes against central differences.

Usage: python check_package_layer.py --reference COMMIT"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FITS = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.append(sys.argv[2])
import twist
assert twist.__file__.startswith(sys.argv[1]), twist.__file__
from default_cases import compute
out = compute()
rng = np.random.default_rng(5)
for i, (n, periods) in enumerate(((24 * 60, (24, 168)), (1200, (7, 365.25)))):
    t = np.arange(n, dtype=float)
    y = 10 + np.cumsum(0.05 * rng.standard_normal(n)) + sum(np.exp(np.sin(2 * np.pi * t / m)) for m in periods) + 0.2 * rng.standard_normal(n)
    m = twist.TwistTS(periods=periods).fit(t, y)
    out[f"defaults{i}"] = np.r_[m.predict(np.r_[t, t[-1] + np.arange(1, 49)]), m.coef_.numpy(), m.get_params()["t0"], m.get_params()["k"]]
np.savez(sys.argv[3], **out)
"""
out = []


def put(what, value, **cond):
    print(what, cond, f"{value:.3g}", flush=True)
    out.append({"variable": what, "value": float(value), "conditions": cond})


def unchanged(commit):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        archive = subprocess.run(["git", "-C", ROOT, "archive", commit, "twist"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", folder], input=archive, check=True)
        runs = {}
        for name, place in (("before", folder), ("now", ROOT)):
            subprocess.run([sys.executable, "-c", FITS, str(place), str(ROOT / "tests"), str(folder / f"{name}.npz")], check=True)
            runs[name] = dict(np.load(folder / f"{name}.npz"))
    assert runs["before"].keys() == runs["now"].keys()
    for case, v in runs["before"].items():
        new = runs["now"][case]                             # smoother="rw" has no fitted value at the first time
        assert np.array_equal(np.isnan(v), np.isnan(new))
        put("largest difference from the version before, hidden=None", np.nanmax(np.abs(v - new)), case=case)


def nodes():
    sys.path.insert(0, str(ROOT))
    from dgp import SETUP, simulate
    from twist import TwistTS
    from twist.hidden import ACTIVATIONS, HiddenLayer, NodeTraining, default_harmonics, signal_rows
    s = SETUP["hourly"]
    y, _, n = simulate("hourly", "day-year", 0.2, 0.9, 0.02, [20261229, 1])
    t, y = np.arange(n, dtype=float), y[:n]
    m = TwistTS(periods=s["lags"], harmonics=["auto", "auto", 0], seed=1, hidden="clocks", hidden_starts=1).fit(t, y)
    H, phases, head = default_harmonics(m.periods, 1.0), m.phases(t), m._waves(t).T
    rows = signal_rows(H)
    x = HiddenLayer.inputs(phases, m.hidden_.signals)
    day, year = 0, rows.index([0, 0, 1])                       # sines of the first harmonics
    a, b = x[day], x[year]

    def errors(p, st):
        return p.E[0] - st["c"][0] @ np.vstack([p.E[1:], st["Z"][0]])
    for ridge in (m.ridge, 1e-12):
        new = lambda kind, head=head: NodeTraining(t, y, head, x, kind, ridge, m.level_["alpha"], m.trend)
        far = lambda e, f: np.abs(e - f).max() / y.std()
        p = new("square")
        w = np.zeros((1, 1, len(x)))
        w[..., day] = w[..., year] = 1.0
        product = NodeTraining(t, y, np.vstack([head[:len(head) // 2], a * b, head[len(head) // 2:], a * b * 0]), x, "square", ridge, m.level_["alpha"], m.trend)
        put("square of a + b against the product column ab", far(errors(p, p.state(p.act.limited(w))), errors(product, product.state(w[:, :0]))), ridge=ridge)
        w = np.random.default_rng(1).standard_normal((1, 3, len(x)))
        w *= 0.9 / np.abs(w).sum(-1, keepdims=True)
        for kind, shape in (("power", [0.0]), ("tan", [0.0, 0.0])):
            p = new(kind)
            V = p.act.free(w, shape)
            put("three nodes at the identity against none", far(errors(p, p.state(V)), errors(p, p.state(V[:, :0]))), activation=kind, ridge=ridge)
    for kind in ACTIVATIONS:
        p = NodeTraining(t, y, head, x, kind, m.ridge, m.level_["alpha"], m.trend)
        V = p.act.limited(p.starts(4, 3, 1))
        E = np.random.default_rng(2).standard_normal((20, *V.shape[1:]))
        exact = p.gradient(V)
        num = np.array([(p.state(V + 1e-5 * e)["f"] - p.state(V - 1e-5 * e)["f"]) / 2e-5 for e in E])
        put("largest difference of a slope from central differences, share of the largest slope",
            np.abs(num - np.einsum("rjq,ejq->er", exact, E)).max() / np.abs(num).max(), activation=kind)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    unchanged(ap.parse_args().reference)
    nodes()
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))
