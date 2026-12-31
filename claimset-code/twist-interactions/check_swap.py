# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Where the differences of check_convention.py come from. A tan warp with k and shift phi is the same function as with
1/k and phi + 1/2, and rounding decides which of the two the package reports. The odd harmonics then change sign, which
changes nothing in Basic, Full or at the eigenvectors, but moves the random starts of the nodes. Every series of that
check is fitted again with every choice of the two forms, a clock at a time; one of the choices should give the recorded
numbers to rounding.

Usage: python check_swap.py --recorded mixing.jsonl.gz electricity.jsonl.gz --workers W
"""
import argparse
import gzip
import itertools
import json
import multiprocessing
import os
from pathlib import Path

import check_convention as cc               # first: it pins the numerical libraries to one thread
import numpy as np
import second_layer as sl

plain = sl.Series.__init__


def fits(job):
    rec, swap = job

    def start(self, *args, **kw):
        plain(self, *args, **kw)
        for c, turned in enumerate(swap):
            if turned:
                self.start.phi[c] += 0.5
                self.start.s[c] *= -1
    sl.Series.__init__ = start
    r = cc.again(rec)[1]
    return {a: np.abs(np.subtract(r["test"][a], rec["test"][a])).max() for a in cc.ARMS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recorded", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    recs, out = [json.loads(v) for p in args.recorded for v in gzip.open(p, "rt")], []
    clocks = {"daily": 1, "daily short": 1, "four": 3}
    mine = [r for d, k in cc.COUNT.items() for r in [r for r in recs if r["data"] == d and r["limit"] == 1][:k]]
    jobs = [(r, s) for r in mine for s in itertools.product((0, 1), repeat=clocks.get(r["data"], 2))]
    jobs.sort(key=lambda j: j[0]["data"] != "four")
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        got = pool.map(fits, jobs, chunksize=1)
    for i, r in enumerate(mine):
        v = [(max(g.values()), s, g) for (q, s), g in zip(jobs, got) if q is r]
        far, swap, g = min(v, key=lambda w: w[0])
        first = next(w[0] for w in v if not any(w[1]))
        print(r["data"], i, "as reported", f"{first:.1e}", "best choice", swap, f"{far:.1e}", {a: f"{x:.0e}" for a, x in g.items() if x > 2e-5})
        for what, x in (("as the package reports the clocks", first), ("closest choice of the two forms of every clock", far)):
            out.append({"variable": "largest difference of the RMSSE at one origin from the recorded run, all arms", "value": float(x), "conditions": {"data": r["data"], "series": i, "clocks": what, "turned": str(swap)}})
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
