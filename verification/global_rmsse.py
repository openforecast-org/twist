# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Mean and median RMSSE of TwistGlobal and TwistTS per cell of verification/global_sim.py,
with the computational times, from its part files (verification/global_plan.md, "Rerun on
0.23.0"). RMSSE: RMSE over the horizon over the root mean square of the in-sample one-step
naive errors, over pairs of observed values one step apart.

Usage:  .venv/bin/python verification/global_rmsse.py  -> verification/results/global_rmsse.md"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rmsse(t, y, th, yh, fc):
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    pair = np.isclose(np.diff(t), 1.0)
    scale = np.sqrt(np.mean(np.diff(y)[pair] ** 2))
    return np.sqrt(np.mean((np.asarray(fc, float) - np.asarray(yh, float)) ** 2)) / scale


def main(parts=os.path.join(HERE, "global_sim_parts"), out_dir=None):
    """out_dir: where global_rmsse.md goes (None: verification/results/); with
    $CLAIMSET_RESULTS set, the mean and median RMSSE per cell are written there too."""
    cells = {}
    for f in sorted(glob.glob(os.path.join(parts, "*.json"))):
        part = json.load(open(f))
        s = part["set"]
        key = (s["scenario"], s["K"], s["n"])
        c = cells.setdefault(key, {"gl": [], "ts": [], "log": [], "sec_gl": [], "sec_ts": []})
        for cv in part["curves"]:
            c["gl"].append(rmsse(cv["t"], cv["y"], cv["th"], cv["yh"], cv["fc_global"]))
            c["ts"].append(rmsse(cv["t"], cv["y"], cv["th"], cv["yh"], cv["fc_ts"]))
            if cv.get("fc_global_log") is not None:
                c["log"].append(rmsse(cv["t"], cv["y"], cv["th"], cv["yh"], cv["fc_global_log"]))
        c["sec_gl"].append(s["seconds_global"])
        c["sec_ts"].append(s["seconds_ts"])
    lines = ["# RMSSE and time: TwistGlobal against TwistTS (0.23.0)", "",
             "Per cell: K series x 10 replications. Seconds: per set (fit and forecast of all K "
             "series), mean over replications.", "",
             "| scenario | K | n | mean G | mean TS | median G | median TS | sec G | sec TS | sec G / TS |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (sc, K, n), c in sorted(cells.items()):
        g, ts = np.array(c["gl"]), np.array(c["ts"])
        sg, st = np.mean(c["sec_gl"]), np.mean(c["sec_ts"])
        lines.append(f"| {sc} | {K} | {n} | {g.mean():.3f} | {ts.mean():.3f} | {np.median(g):.3f} | "
                     f"{np.median(ts):.3f} | {sg:.2f} | {st:.2f} | {sg / st:.2f} |")
        if c["log"]:
            lg = np.array(c["log"])
            lines.append(f"| {sc} log | {K} | {n} | {lg.mean():.3f} | | {np.median(lg):.3f} | | | | |")
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        res = []
        for (sc, K, n), c in sorted(cells.items()):
            for model, key in (("TwistGlobal", "gl"), ("TwistTS", "ts"), ("TwistGlobal log", "log")):
                if c[key]:
                    v = np.array(c[key])
                    cond = {"scenario": sc, "K": K, "n": n, "model": model}
                    res += [{"variable": "RMSSE, mean over series", "value": float(v.mean()), "conditions": cond},
                            {"variable": "RMSSE, median over series", "value": float(np.median(v)), "conditions": cond}]
            res.append({"variable": "seconds of fit and forecast per set, TwistGlobal over the sum of TwistTS",
                        "value": float(np.mean(c["sec_gl"]) / np.mean(c["sec_ts"])),
                        "conditions": {"scenario": sc, "K": K, "n": n}})
        with open(path, "w") as f:
            json.dump(res, f)
    out = os.path.join(out_dir or os.path.join(HERE, "results"), "global_rmsse.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
