# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Diagnostic: are the errors of TwistTS autocorrelated, and does an AR correction after the fit
improve its short-horizon forecasts (48 hours, 14 days) and close the gap to TBATS?

Exploration data only (data/explore_hourly.csv; daily: its sums over whole days). The package is
not changed. The rules below were fixed before any forecast error was computed.

Origins: the last N_ORIGINS = 50 weekly origins (midnight, 7 days apart) of each series, the last
one 14 days before the end of the exploration data, the same dates hourly and daily. 50 is the
largest number that leaves the ten GEFCom2017-D zones (1,090 days) a full window of 730 days. A
series that is too short for a full window at every origin is left out and reported.
TBATS (hourly) only at every 7th origin from the first: 8 of the 50; daily at all 50.

Residual: the one-step error under the forecast rule of the fitted model,
e_t = y_t - (L_{t-1} + slope + network_t), with L the filtered level (level_["values"]) and slope
the slope the forecasts carry. y_t less the in-sample fit is not used: L_t has already taken in
alpha e_t, so that residual is about (1 - alpha) e_t.

AR models of e, by least squares without a constant: ar1; ar1s (lags 1 and 24 hourly, 1 and 7
daily); arp (order 1 to 3 by AIC on a common sample). With ehat_h the recursive AR forecast of the
errors after the origin (ar1: phi^h e_n), two ways to correct the forecast of step h:
* added (the correction asked for): forecast + ehat_h;
* level: forecast + ehat_h + alpha (ehat_1 + ... + ehat_{h-1}), which is what the model itself says
  when its errors are predictable: the level at step h - 1 takes in alpha times every error before.
Both are the same at step 1 and nearly so when alpha is near 0; near alpha = 1 they differ.

Usage: python ar_diagnostic.py fit|tbats|evaluate [--workers N]   (resumable, cached per origin)
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import run_experiment as rx          # first: it pins the numerical libraries to one thread
import numpy as np
import pandas as pd

from common import FREQS, HERE, SERIES, load, scale, seeds, time_index, window

N_ORIGINS, LAST_GAP, TBATS_EVERY = 50, 14, 7
CACHE, RESULTS = HERE / "output" / "ar_diagnostic", HERE / "results"
LAGS = {"hourly": (1, 2, 24, 168), "daily": (1, 2, 7)}
SEASON = {"hourly": 24, "daily": 7}
AR = ("ar1", "ar1s", "arp")
METHODS = ("plain", *(f"{a}_{how}" for how in ("added", "level") for a in AR))
MARK = "<!-- tables below are written by ar_diagnostic.py evaluate -->"


def read_data():
    """Hourly exploration data and their daily sums, which must equal data/explore_daily.csv."""
    hourly = load([HERE / "data" / "explore_hourly.csv"])
    known, daily = load([HERE / "data" / "explore_daily.csv"]), {}
    for s, (times, y) in hourly.items():
        assert len(y) % 24 == 0 and times[0].hour == 0
        daily[s] = times[::24], y.reshape(-1, 24).sum(axis=1)
        assert daily[s][0].equals(known[s][0]) and np.allclose(daily[s][1], known[s][1])
    return {"hourly": hourly, "daily": daily}


def origins(times, freq):
    """The origins in the form of common.origins, None when the first has no full window."""
    per_day = FREQS[freq]["per_day"]
    h = FREQS[freq]["h_weekly"]
    last = len(times) - LAST_GAP * per_day
    index = [last - 7 * per_day * (N_ORIGINS - 1 - j) for j in range(N_ORIGINS)]
    if index[0] < FREQS[freq]["window"]:
        return None
    return [{"label": f"e{j + 1:02d}", "origin": o, "time": times[o], "H": h, "score": (0, h)}
            for j, o in enumerate(index)]


def included(data):
    return [s for s in SERIES if all(origins(data[f][s][0], f) for f in FREQS)]


# ------------------------------------------------------------------------------- computing
def fit_path(freq, s, label):
    return CACHE / "twistts" / freq / f"{s}_{label}.npz"


def fit_one(job):
    freq, s, o, times, y = job
    import torch
    torch.set_num_threads(1)
    from twist import TwistTS
    t = time_index(times, freq)
    m = TwistTS(periods=FREQS[freq]["periods"], seed=seeds()[0])
    tic = time.process_time()
    m.fit(t, y)
    fc, fitted, level = m.predict(t[-1] + np.arange(1, o["H"] + 1)), m.predict(t), m.level_
    L = level["values"]
    e = y[1:] - (L[:-1] + level["slope"] + fitted[1:] - L[1:])      # times are 1 apart
    path = fit_path(freq, s, o["label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, fc=fc, e=e, smoothed=y - fitted, alpha=level["alpha"], cpu=time.process_time() - tic)
    tmp.rename(path)


def run_fits(data, workers):
    jobs = []
    for freq in FREQS:
        for s in included(data):
            times, y = data[freq][s]
            jobs += [(freq, s, o, *window(times, y, freq, o["origin"])) for o in origins(times, freq)
                     if not fit_path(freq, s, o["label"]).exists()]
    print(f"{len(jobs)} TwistTS fits, {workers} workers", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for _ in pool.imap_unordered(fit_one, jobs):
            pass


def run_tbats(data, workers):
    """TBATS exactly as in run_experiment.py (methods.R), at the origins above."""
    tasks = []
    for freq, every, chunk in (("hourly", TBATS_EVERY, 1), ("daily", 1, 10)):
        for s in included(data):
            o = origins(data[freq][s][0], freq)[::every]
            tasks += [{"kind": "r", "method": "tbats", "series": s, "freq": freq, "scheme": "weekly",
                       "seed": 0, "origins": o[i:i + chunk]} for i in range(0, len(o), chunk)]
    with rx.lock(CACHE):
        return rx.compute(tasks, data, CACHE, workers)


# ------------------------------------------------------------------------------- AR correction
def ar_fit(e, lags, start=None):
    """Least squares without a constant on the errors from `start` on: (coefficients, AIC)."""
    start = max(lags) if start is None else start
    X = np.column_stack([e[start - k:len(e) - k] for k in lags])
    z = e[start:]
    b = np.linalg.lstsq(X, z, rcond=None)[0]
    return b, len(z) * np.log(np.mean((z - X @ b) ** 2)) + 2 * len(lags)


def ar_forecast(e, lags, b, H):
    x = list(e[-max(lags):])
    for _ in range(H):
        x.append(sum(c * x[-k] for c, k in zip(b, lags)))
    return np.array(x[-H:])


def ar_models(e, freq):
    """{name: (lags, coefficients)}"""
    orders = [tuple(range(1, p + 1)) for p in (1, 2, 3)]
    best = min(orders, key=lambda lags: ar_fit(e, lags, start=3)[1])
    return {a: (lags, ar_fit(e, lags)[0]) for a, lags in
            (("ar1", (1,)), ("ar1s", (1, SEASON[freq])), ("arp", best))}


def explosive(lags, b):
    poly = np.zeros(max(lags) + 1)
    poly[0], poly[list(lags)] = 1.0, -b
    return bool(np.max(np.abs(np.roots(poly))) >= 1)


def acf(x, lags):
    x = x - x.mean()
    return [float(x[k:] @ x[:-k] / (x @ x)) for k in lags]


# ------------------------------------------------------------------------------- evaluation
def collect(data, freq):
    """One row per series and origin (RMSSE, autocorrelations) and the scaled errors by step."""
    rows, errors = [], {}
    for s in included(data):
        times, y = data[freq][s]
        for o in origins(times, freq):
            f = np.load(fit_path(freq, s, o["label"]))
            H, n, e, alpha = o["H"], o["origin"], f["e"], float(f["alpha"])
            actual, sc = y[n:n + H], scale(window(times, y, freq, n)[1])
            assert len(actual) == H and np.all(np.isfinite(f["fc"]))
            models, fc = ar_models(e, freq), {"plain": f["fc"]}
            for a, (lags, b) in models.items():
                eh = ar_forecast(e, lags, b, H)
                fc[f"{a}_added"] = f["fc"] + eh
                fc[f"{a}_level"] = f["fc"] + eh + alpha * (np.cumsum(eh) - eh)
            rec = rx.read_record(rx.out_path(CACHE, "tbats", s, freq, "weekly", o["label"], 0))
            if rec and not rec["failed"]:
                fc["tbats"] = np.asarray(rec["forecast"], float)
            row = {"freq": freq, "series": s, "origin": o["label"], "time": str(o["time"]), "alpha": alpha,
                   "phi": float(models["ar1"][1][0]), "p": len(models["arp"][0]),
                   "explosive": sum(explosive(*m) for m in models.values()), "cpu_twistts": float(f["cpu"]),
                   "cpu_tbats": rec["cpu_seconds"] if rec else None, "tbats_failed": bool(rec and rec["failed"])}
            row.update({f"acf{k}": v for k, v in zip(LAGS[freq], acf(e, LAGS[freq]))})
            row.update({f"smoothed_acf{k}": v for k, v in zip(LAGS[freq], acf(f["smoothed"], LAGS[freq]))})
            for m, v in fc.items():
                err = (actual - v) / sc
                row[m] = float(np.sqrt(np.mean(err ** 2)))
                errors[m, s, o["label"]] = err
            rows.append(row)
    return pd.DataFrame(rows), errors


def table(df, digits=3):
    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    body = [[str(i)] + [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r]
            for i, r in zip(df.index, df.itertuples(index=False))]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head)] + body)


def summary(d, methods, ref="plain"):
    """Mean, median, and the paired difference from ref: the mean over the series per origin first,
    then the mean and its standard error over the origins (the series are strongly dependent)."""
    out = {}
    for m in methods:
        diff = (d[m] - d[ref]).groupby(d["origin"]).mean()
        out[m] = {"mean": float(d[m].mean()), "median": float(d[m].median()),
                  "mean difference from plain": float(diff.mean()),
                  "s.e.": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                  "share better than plain": float((d[m] < d[ref]).mean())}
    return pd.DataFrame(out).T


def evaluate(data):
    out, text, frames = {"included": included(data)}, [], []
    for freq in FREQS:
        d, errors = collect(data, freq)
        frames.append(d)
        order, H = included(data), FREQS[freq]["h_weekly"]
        unit = "hours" if freq == "hourly" else "days"
        text.append(f"## {freq.capitalize()} data, {H} {unit} ahead\n\n### Autocorrelation of the one-step errors\n\n"
                    "Mean over the origins of each series; `phi` is the AR(1) coefficient, `alpha` the smoothing parameter.")
        cols = [f"acf{k}" for k in LAGS[freq]] + ["phi", "alpha"]
        a = d.groupby("series")[cols].mean().loc[order]
        a.loc["mean"], a.loc["median"] = a.loc[order].mean(), a.loc[order].median()
        text.append(table(a.rename(columns=lambda c: c.replace("acf", "lag "))))
        sm = d[[f"smoothed_acf{k}" for k in LAGS[freq]]].mean()
        info = {"alpha_min": float(d.alpha.min()), "alpha_max": float(d.alpha.max()),
                "p_counts": {str(k): int(v) for k, v in d.p.value_counts().sort_index().items()},
                "explosive": int(d.explosive.sum()), "cpu_twistts_mean": float(d.cpu_twistts.mean()),
                "cpu_tbats_mean": float(d.cpu_tbats.astype(float).mean()), "tbats_failed": int(d.tbats_failed.sum())}
        text.append(f"alpha from {info['alpha_min']:.4f} to {info['alpha_max']:.4f}. Orders chosen by AIC (order: fits): "
                    f"{info['p_counts']}. Explosive AR models: {info['explosive']}. For comparison, y less the in-sample "
                    "fit (not used) has mean autocorrelations " + ", ".join(f"{v:.3f}" for v in sm) + " at the same lags.")
        s_all = summary(d, METHODS)
        text += [f"### RMSSE, {len(d)} series x origins", table(s_all)]
        per = d.groupby("series")[list(METHODS)].mean().loc[order]
        text += ["Mean RMSSE per series:", table(per)]
        med = d.groupby("series")[list(METHODS)].median().loc[order]
        text += ["Median RMSSE per series:", table(med)]
        prof = {m: np.sqrt(np.mean([errors[m, s, o] ** 2 for s, o in zip(d.series, d.origin)], axis=0)) for m in METHODS}
        steps = [1, 2, 3, 4, 6, 9, 12, 18, 24, 30, 36, 48] if freq == "hourly" else list(range(1, 15))
        text += ["### Scaled RMSE by step (root mean square over series and origins)",
                 table(pd.DataFrame({m: [float(prof[m][h - 1]) for h in steps] for m in METHODS},
                                    index=pd.Index(steps, name="step")))]
        res = {"info": info, "acf": a.to_dict("index"), "smoothed_acf_mean": sm.to_dict(), "rmsse": s_all.to_dict("index"),
               "rmsse_mean_per_series": per.to_dict("index"), "rmsse_median_per_series": med.to_dict("index"),
               "profile": {m: v.tolist() for m, v in prof.items()}}
        if "tbats" in d:
            g = d[d.tbats.notna()]
            both = summary(g, (*METHODS, "tbats"))
            gap = float((g.plain - g.tbats).mean())
            both["share of gap closed"] = [float((g.plain - g[m]).mean() / gap) for m in both.index]
            text += [f"### Gap to TBATS, {len(g)} series x origins ({g.origin.nunique()} origins)", table(both),
                     "Mean RMSSE per series on these origins:",
                     table(g.groupby("series")[[*METHODS, "tbats"]].mean().loc[order])]
            tp = {m: np.sqrt(np.mean([errors[m, s, o] ** 2 for s, o in zip(g.series, g.origin)], axis=0))
                  for m in (*METHODS, "tbats")}
            text += ["Scaled RMSE by step on these origins:",
                     table(pd.DataFrame({m: [float(v[h - 1]) for h in steps] for m, v in tp.items()},
                                        index=pd.Index(steps, name="step")))]
            res["gap"] = {"n": len(g), "origins": sorted(g.origin.unique()), "gap": gap,
                          "rmsse": both.to_dict("index"), "profile": {m: v.tolist() for m, v in tp.items()}}
        out[freq] = res
    RESULTS.joinpath("ar_diagnostic.json").write_text(json.dumps(out, indent=1))
    pd.concat(frames).to_csv(RESULTS / "ar_diagnostic.csv", index=False, float_format="%.6g")
    path = RESULTS / "ar_diagnostic.md"
    top = path.read_text().split(MARK)[0] if path.exists() else ""          # the text above the mark is by hand
    path.write_text(top + MARK + "\n\n" + "\n\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "tbats", "evaluate"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = read_data()
    for s in SERIES:
        if s not in included(data):
            print(f"{s} left out: {len(data['daily'][s][1])} days, {730 + 7 * (N_ORIGINS - 1) + LAST_GAP} needed")
    if args.stage == "evaluate":
        return evaluate(data)
    return (run_fits if args.stage == "fit" else run_tbats)(data, args.workers)


if __name__ == "__main__":
    sys.exit(main())
