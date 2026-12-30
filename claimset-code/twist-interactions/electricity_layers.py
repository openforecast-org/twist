# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The arms of simulate_layers.py on the exploration data of the electricity study, hourly, at the origins of
experiments/electricity/rank_one_prototype.py. Reads data/explore_hourly.csv and explore_daily.csv (a check of
read_data) and, for comparison, results/rank_one_prototype.csv; no holdout file. Fa: all three blocks here; day-year
alone, as in rank_one_prototype.py, comes from that file, as do C (day-year) and TBATS.

Usage: python electricity_layers.py --workers W [--limits 1,4,16] (as in simulate_layers.py: the tables are then those of
evaluate_steps.py)
"""
import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

import simulate as old                      # first: it pins the numerical libraries to one thread
import simulate_layers as new
import numpy as np
import pandas as pd
import interaction_diagnostic as idg
import rank_one_prototype as r1
import second_layer as sl
from common import FREQS, scale, time_index, window

ONLY = ("W2", "W2s", "W2j", "auto", "autoj", "grow0", "K")


def fit(job):
    s, label, H, times, y, future, limits = job
    import torch
    torch.set_num_threads(1)
    while old.others_busy() > old.OTHERS:
        time.sleep(15)
    out, m, stages = [], None, None
    try:
        n, t = len(y), time_index(times, "hourly")
        t = np.r_[t, t[-1] + np.arange(1, H + 1)]
        lags = (*map(float, FREQS["hourly"]["periods"]), idg.YEAR["hourly"])
        count, gap = old.CV["hourly"]
        for k in limits:
            rec = {"series": s, "origin": label, **({} if limits == (1,) else {"limit": k})}
            if m is None or stops["search"][0] or stops["polish"][0]:       # else a higher limit gives the same A
                m, seconds, stops = new.default_fit(idg.model("hourly", "A"), t[:n], y, k)
                stages = None
            x = sl.Series(np.r_[y, np.zeros(H)], t, n, lags, m.get_params())        # the future is not given
            arms, more, extra, stages = new.fit_arms(x, "hourly", [(0, n - H - j * gap * 24) for j in range(count)], H, [1, n],
                                                     ONLY if limits == (1,) else new.STEP_ARMS, k, stages)
            fc, rec["columns"] = new.forecasts(x, "hourly", arms, [(0, n)], H)
            rec.update(more, cpu={"A": seconds, **extra}, n=n, alpha=x.alpha)
            rec["stops"].update({"A " + w: v for w, v in stops.items()})
            rec["rmsse"] = {a: float(np.sqrt(np.mean((future - v[0]) ** 2)) / scale(y)) for a, v in fc.items()}
            out.append(rec)
    except Exception as error:              # a failure is a result: recorded and reported
        return [{"series": s, "origin": label, "failed": repr(error)}]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limits", type=lambda v: tuple(map(int, v.split(","))), default=(1,), help="ascending multiples of the step limits")
    args = ap.parse_args()
    data, jobs = r1.ad.read_data(), []
    for s in r1.ad.included(data):
        times, y = data["hourly"][s]
        for o in r1.used_origins(data, "hourly", s):
            i = o["origin"]
            jobs.append((s, o["label"], o["H"], *window(times, y, "hourly", i), y[i:i + o["H"]], args.limits))
    folder = Path(os.environ.get("CLAIMSET_RUN_DIR", new.ROOT / "claimset-code" / "twist-interactions" / "output"))
    folder.mkdir(parents=True, exist_ok=True)
    recs = []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool, open(folder / "electricity.jsonl", "w") as out:
        for new_recs in pool.imap_unordered(fit, jobs):
            recs += new_recs
            out.writelines(json.dumps(rec) + "\n" for rec in new_recs)
            out.flush()
    good = [r for r in recs if "failed" not in r]
    print(len(recs), "fits,", len(recs) - len(good), "failed", {r["failed"] for r in recs if "failed" in r})
    if args.limits != (1,):
        import evaluate_steps
        return evaluate_steps.main([folder / "electricity.jsonl"])
    d = pd.DataFrame([{"series": r["series"], "origin": r["origin"], **r["rmsse"]} for r in good])
    known = pd.read_csv(r1.ad.RESULTS / "rank_one_prototype.csv").query("freq == 'hourly'")
    known = known[["series", "origin", "rmsse_A", "rmsse_Fa", "rmsse_C", "rmsse_TBATS"]]
    known.columns = ["series", "origin", "A cached", "Fa day-year", "C", "TBATS"]
    d = d.merge(known, on=["series", "origin"], validate="one_to_one")
    print("largest difference of A from the cached RMSSE:", (d["A"] - d["A cached"]).abs().max())
    arms = [c for c in d.columns if c not in ("series", "origin", "A cached")]
    by = d.groupby("origin")[arms].mean()   # the standard error is over origins: the series are close to each other
    rows, results = [], [{"variable": "largest difference of A from the cached RMSSE", "value": float((d["A"] - d["A cached"]).abs().max()), "conditions": {"data": "electricity"}}]
    parts = {"GEF14": d["series"] == "GEF14", "New England": d["series"] != "GEF14"}
    for a in arms:
        row = [a, f"{d[a].mean():.3f}", f"{d[a].median():.3f}", *(f"{d.loc[on, a].mean():.3f}" for on in parts.values())]
        results.append({"variable": "mean RMSSE", "value": float(d[a].mean()), "conditions": {"data": "electricity", "arm": a, "against": "-"}})
        for b in ("Fa", "Fa day-year", "A"):
            v = by[a] - by[b]
            se = v.std(ddof=1) / np.sqrt(len(v))
            row.append(f"{v.mean():+.3f} ({se:.3f})" if a != b else "")
            if a != b:
                results.append({"variable": "difference in mean RMSSE", "value": float(v.mean()), "conditions": {"data": "electricity", "arm": a, "against": b}})
                results.append({"variable": "standard error of the difference", "value": float(se), "conditions": {"data": "electricity", "arm": a, "against": b}})
        col = [r["columns"][a] for r in good if a in r["columns"]]
        row += [f"{np.mean([c[0] for c in col]):.0f}", f"{np.mean([c[1] for c in col]):.0f}"] if col else ["", ""]
        rows.append(row)
    text = ["| arm | mean RMSSE | median | GEF14 | New England | less Fa | less Fa day-year | less A | head columns | shapes beyond A |", "|" + " --- |" * 10]
    text += ["| " + " | ".join(r) + " |" for r in rows]
    text.append("\nMedian CPU seconds: " + ", ".join(f"{k} {np.median([r['cpu'][k] for r in good]):.1f}" for k in good[0]["cpu"]))
    for a in ("auto", "grow0"):
        n = [len(r["nodes"][a]) for r in good]
        text.append(f"\nNodes added, {a}: mean {np.mean(n):.1f}, median {np.median(n):.0f}, from {min(n)} to {max(n)}")
        results.append({"variable": "mean number of nodes added", "value": float(np.mean(n)), "conditions": {"data": "electricity", "arm": a, "against": "-"}})
    for a in ("W2", "W2s"):
        text.append(f"\n{a}: random starts at the best objective {np.mean([r['agree'][a]['same'] for r in good]):.2f}; "
                    f"series whose equally good starts differ in a shape by over 0.1: {np.mean([r['agree'][a]['far'] > 0.1 for r in good]):.2f}")
    print("\n".join(text))
    (folder / "electricity.md").write_text("\n".join(text) + "\n")
    if os.environ.get("CLAIMSET_RESULTS"):
        Path(os.environ["CLAIMSET_RESULTS"]).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
