# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Diagnostic: does a log transform, or do forced day-by-year cross terms, let TwistTS follow the
yearly change of the daily profile and close its gap to TBATS? Exploration data only; the package
is not changed.

The specification below was fixed (and committed) before any forecast error of arms B, C, C0 or D
was computed. Same series, windows, seed and origins as ar_diagnostic.py and error_analysis.py:
hourly the 22 origins with TBATS, daily all 50.

A   TwistTS with the defaults, from the cache of ar_diagnostic.py (hourly: its terms from the cache of
    error_analysis.py). Daily A is refitted for its terms and must repeat the cached forecasts;
    so must hourly A at the first origin of every series.
B   A fitted to log(y); the forecasts are exp() of its forecasts, without a bias correction.
    TwistTS has no argument `transform` (only TwistGlobal has); this is what TwistGlobal does.
C   A with a clock of one year added (8766 hours; 365.25 days), which the defaults lack, and
      hourly: cross terms of daily harmonics 1, 2, 3, 4 with yearly harmonics 1, 2, both signs: 16 terms;
      daily:  cross terms of weekly harmonics 1, 2, 3 with yearly harmonics 1, 2, both signs: 12 terms.
    Both signs give all four products of sines and cosines. The yearly clock also gets its own
    harmonics 1 and 2: the first smoothing of the package takes yearly harmonics out of the level
    as soon as there is a yearly clock, and the cross terms should not have to imitate them. The
    other clocks stay "auto" (the search runs again with the forced terms in every fit). Ridge
    and all other settings: the defaults. Through the public API: periods, harmonics, cross_terms.
D   C fitted to log(y), forecasts as in B.
C0  control: C without the cross terms. It separates the interaction from the yearly clock itself.

Why these orders: daily harmonics 1 to 4 can draw a rise limited to hours 13-19, and 4 is the highest
that the default fits use often; 3 is the highest a weekly cycle of daily data has; 2 yearly
harmonics allow different summer and winter effects, and two years of data support few more.
A fit counts as extreme when a warp shape k is outside [0.1, 10].

Usage: python interaction_diagnostic.py fit|evaluate [--workers N]   (resumable, cached per fit)
"""
import argparse
import json
import multiprocessing
import sys
import time

import ar_diagnostic as ad            # first: it pins the numerical libraries to one thread
import error_analysis as ea
import numpy as np
import pandas as pd

from common import FREQS, HERE, scale, seeds, time_index, window

CACHE = HERE / "output" / "interaction_diagnostic"
MARK = "<!-- tables below are written by interaction_diagnostic.py evaluate -->"
YEAR = {"hourly": 8766.0, "daily": 365.25}
SHORT = {"hourly": (1, 2, 3, 4), "daily": (1, 2, 3)}      # harmonics of the first clock in the cross terms
YEARLY = (1, 2)
ARMS = ("A", "B", "C", "D", "C0")
AFTERNOON = {"hourly": [*range(13, 20), *range(37, 44)]}  # hours 13-19 of both days; origins are midnights


def forced(freq):
    """The cross terms of arms C and D as {clock: multiplier}; the yearly clock is the last."""
    year = len(FREQS[freq]["periods"])
    return [{0: d, year: sign * k} for d in SHORT[freq] for k in YEARLY for sign in (1, -1)]


def model(freq, arm):
    from twist import TwistTS
    periods, seed = FREQS[freq]["periods"], seeds()[0]
    if arm in "AB":
        return TwistTS(periods=periods, seed=seed)
    return TwistTS(periods=(*periods, YEAR[freq]), harmonics=["auto"] * len(periods) + [len(YEARLY)],
                   cross_terms=() if arm == "C0" else forced(freq), seed=seed)


def origins(data, freq, s):
    return ea.tbats_origins(data["hourly"][s][0]) if freq == "hourly" else ad.origins(data[freq][s][0], freq)


def fit_path(freq, arm, s, label):
    return CACHE / freq / arm / f"{s}_{label}.json"


def fit_one(job):
    freq, arm, s, o, times, y = job
    import torch
    torch.set_num_threads(1)
    t, logs, out = time_index(times, freq), arm in "BD", {}
    tic = time.process_time()
    try:
        m = model(freq, arm).fit(t, np.log(y) if logs else y)
        fc = m.predict(t[-1] + np.arange(1, o["H"] + 1))
        p = m.get_params()
        out = {"fc": (np.exp(fc) if logs else fc).tolist(), "alpha": float(m.level_["alpha"]),
               **{k: np.asarray(p[k]).tolist() for k in ("m", "k", "t0", "N", "a", "e")}}
    except Exception as error:                         # a failure is a result: recorded and reported
        out = {"failed": repr(error)}
    out["cpu"] = time.process_time() - tic
    if arm == "A" and "fc" in out:
        same = np.allclose(out["fc"], np.load(ad.fit_path(freq, s, o["label"]))["fc"], rtol=1e-8)
        assert same, f"arm A does not repeat the cache: {freq} {s} {o['label']}"
    path = fit_path(freq, arm, s, o["label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)


def run_fits(data, workers):
    jobs = []
    for freq in FREQS:
        for arm in ("C", "D", "C0", "B", "A"):
            for s in ad.included(data):
                os = origins(data, freq, s)
                os = os[:1] if (freq, arm) == ("hourly", "A") else os
                jobs += [(freq, arm, s, o, *window(*data[freq][s], freq, o["origin"])) for o in os
                         if not fit_path(freq, arm, s, o["label"]).exists()]
    print(f"{len(jobs)} fits, {workers} workers", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            if i % 100 == 0:
                print(i, flush=True)
    (CACHE / "fit.done").write_text("done\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "evaluate"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = ad.read_data()
    if args.stage == "fit":
        run_fits(data, args.workers)
    else:
        import interaction_tables
        interaction_tables.evaluate(data)


if __name__ == "__main__":
    sys.exit(main())
