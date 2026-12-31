# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Added after the electricity run of simulate_rules.py was seen: which cycle makes the rules auto and spectrum worse than
the fixed harmonics there? Full only (one solve, no starts), the exploration data, the harmonics of the short cycles from
one rule and those of the year from another.

Usage: python harmonics_by_cycle.py --workers W
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import simulate_rules as sr
import numpy as np

import layer_rules as lr
import second_layer as sl
import simulate_mixing as sm
from dgp import SETUP

PAIRS = (("fixed", "fixed"), ("auto", "auto"), ("spectrum", "spectrum"), ("auto", "fixed"), ("spectrum", "fixed"), ("fixed", "auto"), ("fixed", "first"))


def fit(job):
    import torch
    import interaction_diagnostic as idg
    from common import scale, time_index
    torch.set_num_threads(1)
    _, s, label, H, times, y, future = job
    n, t, lags = len(y), time_index(times, "hourly"), SETUP["hourly"]["lags"]
    count, gap = sm.CV["hourly"]
    m = new.default_fit(idg.model("hourly", "A"), t, y, sr.TIMES)[0]
    x = sl.Series(np.r_[y, np.zeros(H)], np.r_[t, t[-1] + np.arange(1, H + 1)], n, lags, m.get_params())
    rule = {"fixed": lr.FIXED["hourly"], "auto": lr.auto_orders(x, [(0, n - H - j * gap * 24) for j in range(count)], H),
            "spectrum": lr.spectrum_orders(y, lags, 168)[0], "first": ((1,),) * 3}
    out = {}
    for short, year in PAIRS:
        r = lr.Rule(x, "hourly", (*rule[short][:-1], rule[year][-1]), 1)
        fc = r.forecasts([(0, n)], H, [])[0]["Full"][0]
        out[f"day and week {short}, year {year}"] = float(np.sqrt(np.mean((future - fc) ** 2)) / scale(y))
    return {"series": s, "origin": str(label), "test": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        recs = pool.map(fit, sr.electricity_jobs(), chunksize=1)
    if os.environ.get("CLAIMSET_RUN_DIR"):
        (Path(os.environ["CLAIMSET_RUN_DIR"]) / "harmonics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    out, place = [], np.array([r["origin"] for r in recs])
    base = np.array([r["test"]["day and week fixed, year fixed"] for r in recs])
    for a in recs[0]["test"]:
        v = np.array([r["test"][a] for r in recs])
        d = np.array([(v - base)[place == o].mean() for o in np.unique(place)])     # standard error over origins
        got = {"mean RMSSE": v.mean(), "median RMSSE": np.median(v), "difference in mean RMSSE from fixed": d.mean(), "standard error of the difference": d.std(ddof=1) / np.sqrt(len(d))}
        print(f"| {a} | " + " | ".join(f"{q:.3f}" for q in got.values()) + " |")
        out += [{"variable": k, "value": float(q), "conditions": {"data": "electricity", "arm": "Full", "harmonics": a}} for k, q in got.items()]
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
