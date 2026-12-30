# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The arms of simulate_mixing.py on the exploration data of the electricity study, hourly, 48 hours ahead, at the
series and origins of electricity_layers.py. Reads data/explore_hourly.csv and explore_daily.csv (a check of
read_data) only; no holdout file. TBATS is joined later, by evaluate_mixing.py, from results/rank_one_prototype.csv.

Usage: python electricity_mixing.py --workers W [--limits 1,4] [--more]
Writes electricity.jsonl to $CLAIMSET_RUN_DIR (or ./output) and a summary to $CLAIMSET_RESULTS.
"""
import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import simulate_mixing as sm
import numpy as np
import interaction_diagnostic as idg
import rank_one_prototype as r1
from common import scale, time_index, window


def fit(job):
    s, label, H, times, y, future, limits, more = job
    import torch
    torch.set_num_threads(1)
    while old.others_busy() > old.OTHERS:
        time.sleep(15)
    try:
        n, t = len(y), time_index(times, "hourly")
        t = np.r_[t, t[-1] + np.arange(1, H + 1)]
        count, gap = sm.CV["hourly"]
        cv = [(0, n - H - j * gap * 24) for j in range(count)]
        recs = sm.study(np.r_[y, np.zeros(H)], t, n, "hourly", lambda: idg.model("hourly", "A"), cv, [(0, n)], H, [1, n], limits, more,
                        scale(y), lambda i: future)             # the future is used for the errors only
        return [{"data": "electricity", "series": s, "origin": label, **r} for r in recs]
    except Exception as error:              # a failure is a result: recorded and reported
        return [{"data": "electricity", "series": s, "origin": label, "failed": repr(error)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--more", action="store_true")
    ap.add_argument("--limits", type=lambda v: tuple(map(int, v.split(","))), default=(1,))
    args = ap.parse_args()
    data, jobs = r1.ad.read_data(), []
    for s in r1.ad.included(data):
        times, y = data["hourly"][s]
        for o in r1.used_origins(data, "hourly", s):
            i = o["origin"]
            jobs.append((s, o["label"], o["H"], *window(times, y, "hourly", i), y[i:i + o["H"]], args.limits, args.more))
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", new.ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    recs, tic = [], time.time()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "electricity.jsonl", "w") as out:
        for r in pool.imap_unordered(fit, jobs):
            recs += r
            out.writelines(json.dumps(v) + "\n" for v in r)
            out.flush()
    good = [r for r in recs if "failed" not in r]
    print(len(good), "good,", len(recs) - len(good), "failed", {r["failed"] for r in recs if "failed" in r}, round(time.time() - tic), "s")
    results = [{"variable": "mean RMSSE", "value": float(np.mean([r["test"][a] for r in good if r["limit"] == k])),
                "conditions": {"data": "electricity", "arm": a, "limit": k}} for k in args.limits for a in good[0]["test"]]
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
