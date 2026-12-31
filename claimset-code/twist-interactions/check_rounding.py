# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Is a difference of check_convention.py rounding? The short daily and the four-cycle series of that check, the clocks
of Basic moved by a few 1e-13 of a cycle, as rounding does, and the square nodes trained again from the same seeds. For
every arm: the largest difference of the RMSSE at one origin from the recorded run, for the closest and the farthest of
the moved fits.

Usage: python check_rounding.py --recorded mixing.jsonl.gz --workers W
"""
import argparse
import gzip
import json
import multiprocessing
import os
from pathlib import Path

import check_convention as cc               # first: it pins the numerical libraries to one thread
import numpy as np
import second_layer as sl

MOVES, plain = 12, sl.package_shifts


def fits(job):
    rec, move = job
    noise = np.random.default_rng(move).uniform(-1, 1, 9) * 3e-13 * (move > 0)
    sl.package_shifts = lambda t0, m: plain(t0, m) + noise[:len(np.atleast_1d(m))]
    r = cc.again(rec)[1]
    return {a: np.abs(np.subtract(r["test"][a], rec["test"][a])).max() for a in cc.ARMS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recorded", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    recs, out = [json.loads(v) for p in args.recorded for v in gzip.open(p, "rt")], []
    mine = [r for d, k in (("daily short", 4), ("four", 1)) for r in [r for r in recs if r["data"] == d and r["limit"] == 1][:k]]
    jobs = [(r, j) for r in mine for j in range(MOVES if r["data"] != "four" else MOVES // 2)]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        got = pool.map(fits, jobs, chunksize=1)
    for i, r in enumerate(mine):
        for a in cc.ARMS:
            v = [g[a] for (q, _), g in zip(jobs, got) if q is r]
            print(r["data"], i, a, f"closest {min(v):.1e}, farthest {max(v):.1e}")
            for what, x in (("closest", min(v)), ("farthest", max(v))):
                out.append({"variable": f"largest difference of the RMSSE at one origin from the recorded run, {what} of the moved fits", "value": float(x), "conditions": {"data": r["data"], "series": i, "arm": a, "fits": len(v)}})
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
