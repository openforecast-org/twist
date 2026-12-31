# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""After the package moved the zero of its clocks (0.38.0): the first series of every data set of the recorded runs RN22
(simulate_mixing.py) and RN21 (electricity_mixing.py), fitted again with the same seeds at the default limit on
training steps, against the numbers recorded then. Power nodes: one, not three (they are not compared).

Usage: python check_convention.py --recorded mixing.jsonl.gz electricity.jsonl.gz --workers W
"""
import argparse
import gzip
import json
import multiprocessing
import os
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import electricity_mixing as em
import simulate_mixing as sm
import numpy as np
import rank_one_prototype as r1
from common import window

COUNT = {"hourly": 3, "daily": 6, "hourly short": 2, "daily short": 4, "four": 1, "electricity": 3}
ARMS = ("Basic", "Basic+", "Full", "Square 1", "Square 2", "Square 3", "Square-auto")


whole = sm.study
sm.study = lambda *a: whole(*a[:10], lambda times: (sm.MOST, 1), *a[11:])      # three square nodes, one power node


def again(rec):
    if rec["data"] != "electricity":
        return rec, sm.one((rec["data"], (rec["kind"], rec["size"], rec["phi"], rec["noise"]), rec["rep"], 20261231, (1,)))[0]
    data = r1.ad.read_data()
    times, y = data["hourly"][rec["series"]]
    o = next(o for o in r1.used_origins(data, "hourly", rec["series"]) if str(o["label"]) == str(rec["origin"]))
    i = o["origin"]
    return rec, em.fit((rec["series"], o["label"], o["H"], *window(times, y, "hourly", i), y[i:i + o["H"]], (1,)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recorded", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    recs = [json.loads(v) for p in args.recorded for v in gzip.open(p, "rt")]
    jobs = [r for d, k in COUNT.items() for r in [r for r in recs if r["data"] == d and r["limit"] == 1][:k]]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        pairs = pool.map(again, jobs, chunksize=1)
    print("failed:", [b for _, b in pairs if "failed" in b])
    out = []
    for d in COUNT:
        mine = [(a, b) for a, b in pairs if a["data"] == d and "failed" not in b]
        for arm in ARMS:
            far = max(np.abs(np.subtract(a["test"][arm], b["test"][arm])).max() for a, b in mine)
            out.append({"variable": "largest difference of the RMSSE at one origin from the recorded run", "value": float(far), "conditions": {"data": d, "arm": arm, "series": len(mine)}})
            print(d, arm, len(mine), f"{far:.1e}")
        far = max(abs(b["f"]["Square 3"] / a["f"]["Square 3"] - 1) for a, b in mine)
        out.append({"variable": "largest relative difference of the training objective from the recorded run", "value": float(far), "conditions": {"data": d, "arm": "Square 3"}})
        print(d, "objective of Square 3", f"{far:.1e}")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
