# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Forecasting experiment on hourly and daily electricity demand (questions Q2 and Q3).

Q2: TwistTS against seasonal naive, TBATS, dynamic harmonic regression, ETS with several
seasonal cycles (ADAM), LightGBM, a random forest, linear regression and a GAM, on the 12
series (GEFCom2014-L, the ten GEFCom2017-D zones, vic_elec), hourly and daily, in two horizon
sets (common.py). Q3: TwistGlobal fitted to the ten GEFCom2017-D zones together against TwistTS
fitted to each zone alone, on the same origins.

Every forecast is written to its own file under --cache (resumable: a file that exists is not
computed again), then evaluated. A fit without a forecast is NA: means over seeds, series and
origins skip NA and the NA are counted per method, frequency and horizon set. Measures: RMSSE
(M5: the RMSE over the scored steps over the root mean square of the one-step naive errors in
the training window), per origin and (Q2) per horizon step. For both questions: mean, median and
quartiles of the RMSSE over series and origins, per set (frequency and horizon set) and pooled
over the four sets (every series x origin has the same weight, so the weekly sets, with 52
origins against 12, weigh more); and a Friedman test with Nemenyi post-hoc comparisons per set,
on the (series, origin) blocks where every ranked method has a forecast, when three or more
ranked methods run. The summaries and the Friedman tests are repeated per margin of the four sets
(hourly, daily, weekly, monthly: two sets pooled each), with the Holm adjustment over the four
margins. Marginal rows are named "pooled over two sets: ..." and have the condition margin instead
of frequency and horizon set. They are descriptive: a margin pools the hourly and daily versions of
the same series (weekly, monthly) or overlapping origins (hourly, daily), so its blocks are more
dependent than those of one set. Q2 is on the 12 series, Q3 on the ten zones (condition zone = "all ten").
For Q3 also the RMSE ratio TwistGlobal / TwistTS per zone. The methods with warp="tan" run only
when named in --methods: they are in the summaries, but not in the Friedman tests or the ratios,
and are compared with their warp="power" version in power_tan.py, which also compares TwistGlobal
with TwistTS. Results go to $CLAIMSET_RESULTS (JSON list) and the RMSSE per origin to
$CLAIMSET_RUN_DIR (or --cache).

Usage:
  python run_experiment.py --question Q2 --data FILE [FILE ...] --cache DIR --workers N
      [--max-origins K] [--series S ...] [--methods M ...] [--seeds K]
All tables, rankings and comparisons of two methods take two runs, one after the other, with the
same --cache (the second fits only the two global methods):
  1. --question Q2 --methods snaive twistts tbats dhr adam lgbm rf lr gam twistts_tan
     12 series: summaries of ten methods, ranking of nine, TwistTS power against tan
  2. --question Q3 --methods snaive twistts tbats dhr adam lgbm rf lr gam twistts_tan twistglobal twistglobal_tan
     ten zones: summaries of 12 methods, ranking of ten (with twistglobal), ratios TwistGlobal /
     TwistTS, TwistGlobal power against tan, TwistGlobal against TwistTS (and TwistTS power
     against tan on the ten zones, condition zone = "all ten")
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))       # the twist package
from common import (FREQS, GEF17, GLOBAL, HERE, MARGINS, METHODS_Q2, METHODS_Q3,  # noqa: E402
                    R_METHODS, SCHEMES, STOCHASTIC, TAN_PAIRS, load, origins, scale, seeds, time_index, window)
import power_tan                                        # noqa: E402

CHUNK = 13          # origins per task


def out_path(cache, method, series, freq, scheme, label, seed):
    return Path(cache) / "fc" / method / f"{freq}_{scheme}" / f"{series}_{label}_s{seed}.json"


def build_tasks(data, args):
    tasks = []
    methods = args.methods or (METHODS_Q2 if args.question == "Q2" else METHODS_Q3)
    seed_list = seeds()[:args.seeds]
    series_list = args.series or (list(data["hourly"]) if args.question == "Q2" else GEF17)
    for freq in FREQS:
        for scheme in SCHEMES:
            for method in methods:
                sds = seed_list if method in STOCHASTIC else [0]
                if method in GLOBAL:
                    times = data[freq][GEF17[0]][0]
                    for sd in sds:
                        for o in origins(GEF17[0], times, freq, scheme, args.max_origins):
                            tasks.append({"kind": "global", "method": method, "freq": freq,
                                          "scheme": scheme, "seed": sd, "origin": o})
                    continue
                for s in series_list:
                    times, _ = data[freq][s]
                    ors = origins(s, times, freq, scheme, args.max_origins)
                    for sd in sds:
                        for c in range(0, len(ors), CHUNK):
                            tasks.append({"kind": "r" if method in R_METHODS else "py",
                                          "method": method, "series": s, "freq": freq,
                                          "scheme": scheme, "seed": sd,
                                          "origins": ors[c:c + CHUNK]})
    cost = {"tbats": 0, "dhr": 1, "twistglobal": 2, "twistglobal_tan": 2, "adam": 3,
            "twistts": 4, "twistts_tan": 4, "gam": 5}
    tasks.sort(key=lambda t: (t["freq"] != "hourly", cost.get(t["method"], 9)))
    return tasks


def run_task(task):
    data, cache = DATA, CACHE
    freq, scheme, method = task["freq"], task["scheme"], task["method"]
    if task["kind"] == "global":
        o = task["origin"]
        path = out_path(cache, method, "GEF17", freq, scheme, o["label"], task["seed"])
        if path.exists():
            return 0
        from methods import GLOBAL_METHODS
        panel = []
        for z in GEF17:
            times, y = data[freq][z]
            tw, yw = window(times, y, freq, o["origin"])
            panel.append((z, time_index(tw, freq), yw))
        times = data[freq][GEF17[0]][0]
        t_new = time_index(times[o["origin"]:o["origin"] + 1], freq)[0] + np.arange(1, o["H"] + 1) - 1
        tic, wall = time.process_time(), time.time()
        try:
            fc, info = GLOBAL_METHODS[method](panel, t_new, freq, seed=task["seed"])
            failed = not all(np.all(np.isfinite(v)) for v in fc.values())
            err = None
        except Exception as e:
            fc, info, failed, err = {}, {}, True, f"{type(e).__name__}: {e}"[:300]
        rec = {"method": method, "series": "GEF17", "freq": freq, "scheme": scheme,
               "label": o["label"], "seed": task["seed"], "failed": failed, "error": err,
               "forecast": None if failed else {k: v.tolist() for k, v in fc.items()},
               "info": info, "cpu_seconds": time.process_time() - tic,
               "wall_seconds": time.time() - wall}
        _write(path, rec)
        return 1
    s = task["series"]
    times, y = data[freq][s]
    todo = [o for o in task["origins"]
            if not out_path(cache, method, s, freq, scheme, o["label"], task["seed"]).exists()]
    if not todo:
        return 0
    if task["kind"] == "r":
        last = max(o["origin"] for o in todo)
        lo = max(0, min(o["origin"] for o in todo) - FREQS[freq]["window"])
        tfile = Path(cache) / "tasks" / f"{method}_{s}_{freq}_{scheme}_{todo[0]['label']}.json"
        tfile.parent.mkdir(parents=True, exist_ok=True)
        spec = {"method": method, "series": s, "freq": freq, "scheme": scheme,
                "periods": list(FREQS[freq]["periods"]), "window": FREQS[freq]["window"],
                "y": y[lo:last].tolist(), "t": time_index(times[lo:last], freq).tolist(),
                "origins": [{"label": o["label"], "origin": o["origin"] - lo, "H": o["H"],
                             "out": str(out_path(cache, method, s, freq, scheme, o["label"], 0))}
                            for o in todo]}
        for o in spec["origins"]:
            Path(o["out"]).parent.mkdir(parents=True, exist_ok=True)
        tfile.write_text(json.dumps(spec))
        r = subprocess.run(["Rscript", str(HERE / "methods.R"), str(tfile)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"R task {tfile.name} exited {r.returncode}: {r.stderr[-500:]}", flush=True)
        tfile.unlink(missing_ok=True)
        return len(todo)
    import torch
    torch.set_num_threads(1)
    from methods import run_py
    for o in todo:
        tw, yw = window(times, y, freq, o["origin"])
        t = time_index(tw, freq)
        t_new = t[-1] + np.arange(1, o["H"] + 1)
        fc, info = run_py(method, t, yw, t_new, freq, seed=task["seed"])
        rec = {"method": method, "series": s, "freq": freq, "scheme": scheme,
               "label": o["label"], "seed": task["seed"], "failed": info.pop("failed"),
               "error": info.pop("error"), "forecast": None if fc is None else fc.tolist(),
               "cpu_seconds": info.pop("cpu_seconds"), "wall_seconds": info.pop("wall_seconds"),
               "info": info}
        _write(out_path(cache, method, s, freq, scheme, o["label"], task["seed"]), rec)
    return len(todo)


def _write(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(path)


def _init(data, cache):
    global DATA, CACHE
    DATA, CACHE = data, cache
    try:
        os.nice(0)
    except OSError:
        pass


# ------------------------------------------------------------------------------- evaluation
def read_forecasts(data, args, methods):
    """One row per (method, series, freq, scheme, origin, seed) with the scaled errors (NaN when
    there is no forecast)."""
    rows, steps = [], []
    seed_list = seeds()[:args.seeds]
    series_list = args.series or (list(data["hourly"]) if args.question == "Q2" else GEF17)
    for freq in FREQS:
        for scheme in SCHEMES:
            for s in series_list:
                times, y = data[freq][s]
                for o in origins(s, times, freq, scheme, args.max_origins):
                    _, yw = window(times, y, freq, o["origin"])
                    sc = scale(yw)
                    a, b = o["score"]
                    actual = y[o["origin"]:o["origin"] + o["H"]][a:b]
                    stamp = times[o["origin"]:o["origin"] + o["H"]][a:b]
                    lead = (np.arange(a, b) - a) if (scheme == "weekly" or freq == "daily") \
                        else np.asarray((stamp - stamp[0]) // pd.Timedelta("1D"))
                    for method in methods:
                        for sd in (seed_list if method in STOCHASTIC else [0]):
                            if method in GLOBAL:
                                p = out_path(args.cache, method, "GEF17", freq, scheme, o["label"], sd)
                            else:
                                p = out_path(args.cache, method, s, freq, scheme, o["label"], sd)
                            rec = json.loads(p.read_text()) if p.exists() else None
                            fc = np.full(b - a, np.nan)
                            failed = rec is None or rec["failed"]
                            if not failed:
                                fc = rec["forecast"][s] if method in GLOBAL else rec["forecast"]
                                fc = np.asarray(fc, float)[a:b]
                            e = (fc - actual) / sc
                            rows.append({"method": method, "series": s, "freq": freq,
                                         "scheme": scheme, "origin": o["label"], "seed": sd,
                                         "rmsse": float(np.sqrt(np.mean(e ** 2))),
                                         "rmse": float(np.sqrt(np.mean((fc - actual) ** 2))),
                                         "failed": failed, "missing": rec is None,
                                         "cpu": None if rec is None else rec["cpu_seconds"],
                                         "warned": bool(rec and rec.get("info") and rec["info"].get("warnings"))})
                            steps.append(pd.DataFrame({"method": method, "series": s, "freq": freq,
                                                       "scheme": scheme, "seed": sd,
                                                       "lead": lead + 1, "e2": e ** 2}))
    return pd.DataFrame(rows), pd.concat(steps, ignore_index=True)


def gmean(x):
    """Geometric mean of the values that are not NA (NaN when there are none)."""
    x = x[~np.isnan(x)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def nemenyi_cd(k, n, alpha):
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, 1e7) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


PER_SET = "over series and origins"
POOLED = "over series, origins and the four sets"
NA_COUNT = "number of NA (no forecast from any seed) "


def rmsse_summary(x, over, c):
    """Mean, median and quartiles of the RMSSE (a Series of seed means) without the NA."""
    return [{"variable": f"RMSSE, {name} {over}", "value": float(v), "conditions": c}
            for name, v in (("mean", x.mean()), ("median", x.median()),
                            ("first quartile", x.quantile(0.25)), ("third quartile", x.quantile(0.75)))]


def friedman_nemenyi(sub, c, alpha):
    """Friedman test with Nemenyi comparisons in one set: blocks are (series, origin), values the
    RMSSE (seed mean). Returns the result rows and whether there is a test to count (pilots may
    run fewer than three ranked methods). The tan methods are not ranked."""
    from scipy.stats import friedmanchisquare, rankdata
    ranked = sub[~sub.method.isin([tan for _, tan in TAN_PAIRS])]
    every = ranked.pivot(index=["series", "origin"], columns="method", values="rmsse")
    wide = every.dropna()                      # complete blocks only
    k, n = wide.shape[1], wide.shape[0]
    if k < 3:
        return [], False
    res = [{"variable": "number of blocks (series x origins) in the Friedman test", "value": n, "conditions": c},
           {"variable": "number of blocks dropped from the Friedman test (a ranked method is NA)",
            "value": len(every) - n, "conditions": c}]
    if n:
        stat, p = friedmanchisquare(*[wide[m].to_numpy() for m in wide.columns])
        ranks = np.apply_along_axis(rankdata, 1, wide.to_numpy()).mean(axis=0)
        cd = nemenyi_cd(k, n, alpha)
        res += [{"variable": "Friedman test p-value", "value": float(p), "conditions": c},
                {"variable": "Friedman test statistic", "value": float(stat), "conditions": c},
                {"variable": "Nemenyi critical difference of mean ranks", "value": cd, "conditions": c}]
        tw = ranks[list(wide.columns).index("twistts")] if "twistts" in wide.columns else None
        for m, rk in zip(wide.columns, ranks):
            res.append({"variable": "mean rank of RMSSE", "value": float(rk), "conditions": {"method": m, **c}})
            if tw is not None and m != "twistts":
                res.append({"variable": "mean rank difference, method minus TwistTS, over the Nemenyi critical difference",
                            "value": float((rk - tw) / cd), "conditions": {"method": m, **c}})
    return res, True


def holm_friedman(res, n_friedman, family="tests"):
    """Holm adjustment over the Friedman tests in res; one without complete blocks counts as p = 1."""
    fr = [r for r in res if r["variable"] == "Friedman test p-value"]
    order = np.argsort([r["value"] for r in fr])
    adj, running = {}, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n_friedman - rank) * fr[i]["value"]))
        adj[i] = running
    return [{"variable": f"Friedman test p-value, Holm-adjusted over the four {family}",
             "value": adj[i], "conditions": r["conditions"]} for i, r in enumerate(fr)]


def marginal_rows(g, c, alpha):
    """Summaries and Friedman-Nemenyi rankings per margin of the four sets. g: the RMSSE (seed mean)
    per method, freq, scheme, series and origin. Blocks are (series, origin, set)."""
    res, n_friedman = [], 0
    g = g.assign(origin=g.freq + " " + g.scheme + " " + g.origin)      # the sets share origin labels
    for level, column in MARGINS:
        cm = {"margin": level, **c}
        sub = g[g[column] == level]
        for method, m in sub.groupby("method"):
            res += rmsse_summary(m.rmsse, PER_SET, {"method": method, **cm})
            res.append({"variable": NA_COUNT + PER_SET, "value": int(m.rmsse.isna().sum()),
                        "conditions": {"method": method, **cm}})
        rows, tested = friedman_nemenyi(sub, cm, alpha)
        res += rows
        n_friedman += tested
    res += holm_friedman(res, n_friedman, "margins")
    return [{**r, "variable": power_tan.POOLED_TWO + r["variable"]} for r in res]


def evaluate_q2(df, steps, alpha=0.01):
    res = []
    n_friedman = 0
    cells = [(f, s) for f in FREQS for s in SCHEMES]
    # per (series, origin): mean over the seeds that ran of the RMSSE and of the RMSE
    g = df.groupby(["method", "freq", "scheme", "series", "origin"], as_index=False)[["rmsse", "rmse"]].mean()
    for freq, scheme in cells:
        c = {"frequency": freq, "horizon set": scheme}
        sub = g[(g.freq == freq) & (g.scheme == scheme)]
        base = sub[sub.method == "snaive"].set_index(["series", "origin"])["rmse"]
        for method, m in sub.groupby("method"):
            cm = {"method": method, **c}
            res += rmsse_summary(m.rmsse, PER_SET, cm)
            ratio = m.set_index(["series", "origin"])["rmse"] / base
            res.append({"variable": "relative RMSE to seasonal naive, geometric mean over series and origins",
                        "value": gmean(ratio.to_numpy()), "conditions": cm})
        # spread over seeds of the stochastic methods
        raw = df[(df.freq == freq) & (df.scheme == scheme)]
        for method in raw.method.unique():
            r = raw[raw.method == method]
            if r.seed.nunique() > 1:
                per_seed = r.groupby("seed").rmsse.mean()
                res.append({"variable": "RMSSE, standard deviation over seeds of the mean over series and origins",
                            "value": float(per_seed.std(ddof=1)), "conditions": {"method": method, **c}})
        # per horizon step (hourly monthly: per day of the target month)
        st = steps[(steps.freq == freq) & (steps.scheme == scheme)]
        ph = st.groupby(["method", "series", "seed", "lead"]).e2.mean().pow(0.5)
        ph = ph.groupby(["method", "series", "lead"]).mean().groupby(["method", "lead"]).mean()
        for (m, lead), v in ph.items():
            res.append({"variable": "RMSSE at horizon step, mean over series", "value": float(v),
                        "conditions": {"method": m, **c, "horizon step": int(lead)}})
        rows, tested = friedman_nemenyi(sub, c, alpha)
        res += rows
        n_friedman += tested
    res += holm_friedman(res, n_friedman)
    for method, m in g.groupby("method"):
        res += rmsse_summary(m.rmsse, POOLED, {"method": method})
        res.append({"variable": NA_COUNT + POOLED, "value": int(m.rmsse.isna().sum()), "conditions": {"method": method}})
    return res + marginal_rows(g, {}, alpha)


def evaluate_q3(df, alpha=0.01):
    res = []
    n_friedman = 0
    for freq in FREQS:
        for scheme in SCHEMES:
            c = {"frequency": freq, "horizon set": scheme}
            sub = df[(df.freq == freq) & (df.scheme == scheme)]
            # the two methods of the ratio only: others may have other seeds
            two = sub[sub.method.isin(["twistglobal", "twistts"])]
            w = two.pivot(index=["series", "origin", "seed"], columns="method", values="rmse")
            ratio = (w["twistglobal"] / w["twistts"]).rename("ratio").reset_index()
            for z, r in ratio.groupby("series"):
                res.append({"variable": "RMSE ratio TwistGlobal to TwistTS, geometric mean over origins and seeds",
                            "value": gmean(r.ratio.to_numpy()), "conditions": {"zone": z, **c}})
            res.append({"variable": "RMSE ratio TwistGlobal to TwistTS, geometric mean over origins and seeds",
                        "value": gmean(ratio.ratio.to_numpy()), "conditions": {"zone": "all ten", **c}})
            res.append({"variable": "zones x origins x seeds left out of the RMSE ratio (a method is NA)",
                        "value": int(ratio.ratio.isna().sum()), "conditions": {"zone": "all ten", **c}})
            g = sub.groupby(["method", "series", "origin"], as_index=False).rmsse.mean()
            for (m, z), r in g.groupby(["method", "series"]):
                res.append({"variable": "RMSSE, mean over origins", "value": float(r.rmsse.mean()),
                            "conditions": {"method": m, "zone": z, **c}})
            for m, r in g.groupby("method"):
                cm = {"method": m, "zone": "all ten", **c}
                res += rmsse_summary(r.rmsse, PER_SET, cm)
                res.append({"variable": NA_COUNT + PER_SET, "value": int(r.rmsse.isna().sum()), "conditions": cm})
            rows, tested = friedman_nemenyi(g, {"zone": "all ten", **c}, alpha)
            res += rows
            n_friedman += tested
    res += holm_friedman(res, n_friedman)
    g = df.groupby(["method", "freq", "scheme", "series", "origin"], as_index=False).rmsse.mean()
    for m, r in g.groupby("method"):
        cm = {"method": m, "zone": "all ten"}
        res += rmsse_summary(r.rmsse, POOLED, cm)
        res.append({"variable": NA_COUNT + POOLED, "value": int(r.rmsse.isna().sum()), "conditions": cm})
    return res + marginal_rows(g, {"zone": "all ten"}, alpha)


def diagnostics(df):
    res = []
    for (m, f, s), r in df.groupby(["method", "freq", "scheme"]):
        none_ran = r.rmsse.isna().groupby([r.series, r.origin]).all()
        c = {"method": m, "frequency": f, "horizon set": s}
        res += [{"variable": "forecast failures (fits without a forecast, recorded as NA)",
                 "value": int(r.failed.sum()), "conditions": c},
                {"variable": "number of NA (series x origins without a forecast from any seed)",
                 "value": int(none_ran.sum()), "conditions": c},
                {"variable": "fits with warnings", "value": int(r.warned.sum()), "conditions": c},
                {"variable": "number of fits", "value": int(len(r)), "conditions": c},
                {"variable": "CPU seconds per fit, mean", "value": float(r.cpu.dropna().mean()) if r.cpu.notna().any() else float("nan"), "conditions": c}]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", choices=["Q2", "Q3"], required=True)
    ap.add_argument("--data", nargs="+", required=True, help="hourly CSV files (daily: the matching *_daily)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-origins", type=int, default=None)
    ap.add_argument("--series", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    data = {"hourly": load(args.data),
            "daily": load([f.replace("_hourly", "_daily") for f in args.data])}
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(data, args)
    print(f"{len(tasks)} tasks, {args.workers} workers", flush=True)
    tic = time.time()
    done = 0
    with Pool(args.workers, initializer=_init, initargs=(data, args.cache), maxtasksperchild=20) as pool:
        for i, n in enumerate(pool.imap_unordered(run_task, tasks), 1):
            done += n
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} tasks, {done} fits, {time.time() - tic:.0f}s", flush=True)
    methods = args.methods or (METHODS_Q2 if args.question == "Q2" else METHODS_Q3)
    df, steps = read_forecasts(data, args, methods)
    outdir = Path(os.environ.get("CLAIMSET_RUN_DIR", args.cache))
    df.to_csv(outdir / f"rmsse_per_origin_{args.question}.csv", index=False)
    res = evaluate_q2(df, steps) if args.question == "Q2" else evaluate_q3(df)
    res += diagnostics(df)
    pairs = power_tan.evaluate(df)
    if args.question == "Q3":                  # TwistTS, power against tan, is also in Q2 on 12 series
        for r in pairs:
            if r["conditions"]["pair"] == "twistts against twistts_tan":
                r["conditions"]["zone"] = "all ten"
    res += pairs
    res.append({"variable": "missing forecast files", "value": int(df.missing.sum()), "conditions": {}})
    path = os.environ.get("CLAIMSET_RESULTS")
    with open(path or outdir / f"results_{args.question}.json", "w") as f:
        json.dump(res, f)
    print(f"done in {time.time() - tic:.0f}s; {len(res)} results; missing {int(df.missing.sum())}, "
          f"failed {int(df.failed.sum())}", flush=True)


if __name__ == "__main__":
    main()
