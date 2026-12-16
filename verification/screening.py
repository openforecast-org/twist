# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Check: does a restart's loss early in Adam predict whether it ends in the right basin?
If so, many restarts could be run for a few steps and only the best few finished.

Series of verification/seasonal_series.py; SeasonalTwist on default settings, every restart
finished (screen_steps=None), 20 finished (screen_steps=None), 20 restarts, seeds 0, 1, 2. For each restart: its MSE after s
Adam steps (from the loss path)
and whether it succeeded at the end: MSE within 1% of the best over all seeds of the series
(for year also exponents within 0.05 and shifts within 1% of the period); for the noise-free
sea1 and sea2, exponents within 0.05. Screening "s steps, keep k" succeeds for a fit when one of
the k restarts with the lowest loss at step s succeeded.

Usage:  python verification/screening.py run
        python verification/screening.py summary
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from twist import SeasonalTwist  # noqa: E402
from seasonal_series import SERIES, record, series  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
STEPS = [25, 50, 100, 200, 400, 1000, 1999]
KEEP = [1, 2, 3, 4]
SEEDS = [0, 1, 2]


def job(spec):
    torch.set_num_threads(1)
    name, seed = spec
    t, y, cfg, truth = series(name)
    m = SeasonalTwist(level=None, **cfg, seed=seed, screen_steps=None).fit(t, y)
    rows = []
    for r in m.diagnostics_["restarts"]:
        row = record(r["mse"], r["exponents"], r["t0"], truth)
        path = np.asarray(r["loss_path"])
        row["early"] = {s: float(path[min(s, len(path) - 1)]) for s in STEPS}
        rows.append(row)
    return {"series": name, "seed": seed, "restarts": rows}


def run():
    specs = [(s, seed) for s in SERIES for seed in SEEDS]
    with Pool(len(specs)) as pool:
        res = pool.map(job, specs)
    json.dump(res, open(os.path.join(OUT, "screening.json"), "w"), indent=1)


def summary():
    res = json.load(open(os.path.join(OUT, "screening.json")))
    fits = []
    for name in SERIES:
        runs = [r for r in res if r["series"] == name]
        best = min(x["mse"] for r in runs for x in r["restarts"])

        def ok(x):
            if name.startswith("sea"):
                return x["d_ok"]
            good = x["mse"] <= 1.01 * best
            return good and x["d_ok"] and x["t0_ok"] if name == "year" else good
        for r in runs:
            fits.append((name, [ok(x) for x in r["restarts"]], r["restarts"]))
    n = len(fits)
    print(f"{n} fits ({len(SERIES)} series x {len(SEEDS)} seeds), 20 restarts each; "
          f"fits with at least one successful restart: {sum(any(o) for _, o, _ in fits)}")
    print("\nFits whose top-k restarts by loss at step s include a success")
    print("| step s | " + " | ".join(f"keep {k}" for k in KEEP) + " | random k = 4 (expected) |")
    print("|---|" + "---|" * (len(KEEP) + 1))
    for s in STEPS:
        cells = []
        for k in KEEP:
            hit = sum(any(o[i] for i in np.argsort([x["early"][str(s)] for x in R])[:k]) for _, o, R in fits)
            cells.append(f"{hit}/{n}")
        rand = sum(1 - np.prod([(20 - sum(o) - j) / (20 - j) for j in range(4)]) for _, o, _ in fits)
        print(f"| {s} | " + " | ".join(cells) + f" | {rand:.1f}/{n} |")
    print("\nPer series, keep 3 at step 200 / step 400:")
    for name in SERIES:
        f = [x for x in fits if x[0] == name]
        h = lambda s: sum(any(o[i] for i in np.argsort([x["early"][str(s)] for x in R])[:3]) for _, o, R in f)  # noqa: E731
        print(f"  {name}: {h(200)}/{len(f)}, {h(400)}/{len(f)}  (successful restarts per fit: "
              f"{[sum(o) for _, o, _ in f]})")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    run() if sys.argv[1] == "run" else summary()
