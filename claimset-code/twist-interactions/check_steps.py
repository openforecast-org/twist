# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Before the run with more training steps: how often the limit of 50 steps stopped the training in the earlier runs,
and whether --limits repeats those runs at 1 and whether the reuse of stages is exact.

Usage: python check_steps.py layers.jsonl.gz diagnose.jsonl.gz electricity.jsonl      (of RN10, RN13, RN12)
"""
import gzip
import json
import os
import sys
from pathlib import Path

import simulate_layers as new               # first: it pins the numerical libraries to one thread
import numpy as np


def main():
    old, diagnosis, power = ([json.loads(v) for v in (gzip.open(p, "rt") if p.endswith("gz") else open(p))] for p in sys.argv[1:4])
    out = []

    def put(what, value, **cond):
        print(what, cond, f"{value:.3g}", flush=True)
        out.append({"variable": what, "value": float(value), "conditions": cond})
    for name, recs in (("hourly", [r for r in old if r["freq"] == "hourly"]), ("daily", [r for r in old if r["freq"] == "daily"]), ("electricity", power)):
        for a in recs[0]["steps"]:
            v = [np.array(r["steps"][a]) >= 50 for r in recs]
            put("share of training runs that took all 50 steps", np.concatenate(v).mean(), data=name, arm=a)
            put("share of fits with such a run", np.mean([w.any() for w in v]), data=name, arm=a)
    key = lambda r: tuple(r[k] for k in ("freq", "kind", "size", "phi", "noise", "rep"))
    R, D = {key(r): r for r in old}, {key(r): r for r in diagnosis}
    rng, first, reuse = np.random.default_rng(1), 0.0, 0.0
    keys = [k for f, count in (("hourly", 3), ("daily", 20)) for k in [[k for k in D if k[0] == f][i] for i in rng.permutation(sum(k[0] == f for k in D))[:count]]]
    far = lambda a, b: max(np.abs(np.array(v) - b[k]).max() for k, v in a.items())
    for k in keys:
        job = (k[0], k[1:5], k[5], 20261231)
        runs, alone = new.one(job, False, (1, 4, 16)), new.one(job, False, (16,))[0]
        before = {**R[k]["test"], **{a: D[k]["test"][a] for a in ("W2 k=1 j", "grow0j")}}
        first, reuse = max(first, far(runs[0]["test"], before)), max(reuse, far(alone["test"], runs[2]["test"]))
    put("series checked", len(keys))
    put("largest difference of the RMSSE at limit 1 from the earlier runs", first)
    put("largest difference of the RMSSE at limit 16 with and without reuse of stages", reuse)
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
