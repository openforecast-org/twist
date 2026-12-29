# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Where do the forecast errors of TwistTS and TBATS differ, and what kind of errors are they?

An analysis of the forecasts that ar_diagnostic.py cached (the same series, origins and windows;
exploration data only), with hourly TBATS at more origins: ar_diagnostic.py ran it at every 7th
of the 50 origins from e01 (8 origins); stage `tbats` adds every 7th from e03 and from e06 (14
origins), 22 in all. Stage `terms` refits TwistTS to record the harmonics it chose.

All errors are actual less forecast over the RMSSE scale of the series and origin. The gap is the
difference of the mean squared errors, TwistTS less TBATS; it adds up over cells, RMSSE does not.
Level: the mean of the errors of a day (daily data: of a week); shape: the error less its level.

Recent residuals: what the fitted model would have got wrong had it forecast from an earlier
midnight with the parameters of the whole window: from the one-step errors e after that midnight,
r_h = e_h + alpha (e_1 + ... + e_{h-1}). They are in-sample and known at the origin.

Usage: python error_analysis.py tbats|terms|evaluate [--workers N]   (resumable, cached)
"""
import argparse
import json
import multiprocessing
import sys

import ar_diagnostic as ad            # first: it pins the numerical libraries to one thread
import run_experiment as rx
import numpy as np
import pandas as pd

from common import FREQS, HERE, scale, seeds, time_index, window

CACHE = HERE / "output" / "error_analysis"
MARK = "<!-- tables below are written by error_analysis.py evaluate -->"
BLOCK = {"hourly": 24, "daily": 7}    # the steps that share a level: a day, a week
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
STARTS = (1, 3, 6)                    # every 7th origin from e01 (ar_diagnostic.py), e03 and e06


def tbats_origins(times):
    """The origins with hourly TBATS forecasts: every 7th from each of STARTS."""
    o = ad.origins(times, "hourly")
    return [x for i, x in enumerate(o) if (i + 1) % ad.TBATS_EVERY in STARTS]


def run_tbats(data, workers):
    """Hourly TBATS as in ar_diagnostic.py at the origins it did not run, in a cache of its own."""
    tasks = [{"kind": "r", "method": "tbats", "series": s, "freq": "hourly", "scheme": "weekly", "seed": 0, "origins": [o]}
             for s in ad.included(data) for o in tbats_origins(data["hourly"][s][0])
             if not rx.is_stored(rx.out_path(ad.CACHE, "tbats", s, "hourly", "weekly", o["label"], 0))]
    print(len(tasks), "fits", flush=True)
    with rx.lock(CACHE):
        return rx.compute(tasks, data, CACHE, workers)


def terms_path(s, label):
    return CACHE / "terms" / f"{s}_{label}.json"


def terms_one(job):
    """Refit TwistTS (it repeats the cached forecasts exactly, which is asserted) for its terms."""
    s, o, times, y = job
    import torch
    torch.set_num_threads(1)
    from twist import TwistTS
    t = time_index(times, "hourly")
    m = TwistTS(periods=FREQS["hourly"]["periods"], seed=seeds()[0]).fit(t, y)
    fc = m.predict(t[-1] + np.arange(1, 49))
    assert np.allclose(fc, np.load(ad.fit_path("hourly", s, o["label"]))["fc"], rtol=1e-8)
    path = terms_path(s, o["label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"terms": np.asarray(m.multipliers).tolist()}))
    tmp.rename(path)


def run_terms(data, workers):
    jobs = [(s, o, *window(*data["hourly"][s], "hourly", o["origin"])) for s in ad.included(data)
            for o in ad.origins(data["hourly"][s][0], "hourly") if not terms_path(s, o["label"]).exists()]
    print(len(jobs), "refits", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for _ in pool.imap_unordered(terms_one, jobs):
            pass


# ------------------------------------------------------------------------------- evaluation
def collect(data, freq):
    """Arrays over series x origin x step, scaled: the actual values, the forecasts of both methods
    (NaN without TBATS), past residual paths and past actual values (series x origin x weeks back x
    step), and the one-step errors of the last week."""
    H, week = FREQS[freq]["h_weekly"], 7 * FREQS[freq]["per_day"]
    first = -(-H // week)                                  # the last path that ends before the origin
    out = {k: [] for k in ("y", "twistts", "tbats", "paths", "past", "last", "month")}
    info = []
    for s in ad.included(data):
        times, y = data[freq][s]
        for o in ad.origins(times, freq):
            n, label = o["origin"], o["label"]
            yw = window(times, y, freq, n)[1]
            f, sc = np.load(ad.fit_path(freq, s, label)), scale(yw)
            rec = next((r for c in (ad.CACHE, CACHE) if
                        (r := rx.read_record(rx.out_path(c, "tbats", s, freq, "weekly", label, 0)))), None)
            e = np.r_[np.nan, f["e"]] / sc
            back = [len(yw) - week * k for k in range(first, len(yw) // week)]
            e_paths = np.array([e[i:i + H] for i in back])
            before = np.cumsum(e_paths, axis=1) - e_paths
            out["y"].append(y[n:n + H] / sc)
            out["twistts"].append(f["fc"] / sc)
            out["tbats"].append(np.array(rec["forecast"], float) / sc if rec and not rec["failed"] else np.full(H, np.nan))
            out["paths"].append(e_paths + float(f["alpha"]) * before)
            out["past"].append(np.array([yw[i:i + H] for i in back]) / sc)
            out["last"].append(e[-week:])
            out["month"].append(e[-4 * week:])
            info.append({"freq": freq, "series": s, "origin": label, "date": o["time"], "season": SEASONS[o["time"].month]})
    shape = len(ad.included(data)), ad.N_ORIGINS
    return {k: np.array(v).reshape(shape + np.shape(v)[1:]) for k, v in out.items()}, pd.DataFrame(info)


def level(x, block):
    """The mean over each block of steps, repeated over its steps."""
    return np.repeat(x.reshape(*x.shape[:-1], -1, block).mean(-1), block, axis=-1)


def shape(x, block):
    return x - level(x, block)


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def boot(num, den, n=2000):
    """90% interval of sum(num) / sum(den), resampling origins (axis 1) for all series together."""
    pick = np.random.default_rng(1).integers(num.shape[1], size=(n, num.shape[1]))
    a, b = num.sum(axis=(0, *range(2, num.ndim))), den.sum(axis=(0, *range(2, den.ndim)))
    return [float(v) for v in np.quantile(a[pick].sum(1) / b[pick].sum(1), [0.05, 0.95])]


def where(t2, b2, names):
    """MSE of both methods and their gap by the labels `names` of the cells (broadcast to them)."""
    d = pd.DataFrame({"name": np.broadcast_to(names, t2.shape).ravel(), "TwistTS": t2.ravel(), "TBATS": b2.ravel()})
    g = d.groupby("name", sort=False)
    out = g.mean()
    out["gap"] = out.TwistTS - out.TBATS
    out["share of cells"] = g.size() / len(d)
    out["share of gap"] = out.gap * g.size() / (d.TwistTS - d.TBATS).sum()
    return out.rename_axis("")


def se(d):
    """Standard error of the mean of d over the origins (axis 1), after averaging over the rest."""
    m = d.mean(axis=(0, 2))
    return float(m.std(ddof=1) / np.sqrt(len(m)))


def bias_variance(e):
    """Mean over series and steps of the squared mean error over the origins and of the variance;
    the squared mean is corrected for the part that chance alone gives (variance / n)."""
    var = e.var(axis=1, ddof=1)
    bias2 = e.mean(axis=1) ** 2 - var / e.shape[1]
    return {"bias^2": float(bias2.mean()), "variance": float(var.mean())}


def seasonal_bias(e, season):
    """Share of the MSE that is a constant error per series, season and step (corrected as above)."""
    parts = [(season == q).sum() * (e[:, season == q].mean(1) ** 2 - e[:, season == q].var(1, ddof=1) / (season == q).sum())
             for q in np.unique(season)]
    return float(sum(p.mean() for p in parts) / len(season) / (e ** 2).mean())


def predict_table(paths, e, block, weeks=(1, 2, 4, 8, 13, None)):
    """The mean residual path of the last weeks against the forecast error."""
    out = {}
    for n in weeks:
        m = np.nanmean(paths[:, :, :n], axis=2)
        sm, se = shape(m, block), shape(e, block)
        out["whole window" if n is None else f"last {n}"] = {
            "corr": corr(m, e), "corr shape": corr(sm, se), "corr level": corr(level(m, block), level(e, block)),
            "slope shape": float((sm * se).sum() / (sm ** 2).sum()),
            "MSE of the residual path mean": float((m ** 2).mean()),
            "MSE left, all": float(((e - m) ** 2).mean() / (e ** 2).mean()),
            "MSE left, shape": float(((se - sm) ** 2).mean() / (se ** 2).mean())}
    return pd.DataFrame(out).T.rename_axis("weeks")


def by_age(paths, e, block):
    """Correlation of the shape of the error with that of the residuals, in blocks of 4 weeks back."""
    se = shape(e, block)
    return {f"{j + 1}-{j + 4}": corr(shape(paths[:, :, j:j + 4].mean(2), block), se)
            for j in range(0, paths.shape[2] - 4, 4)}


def moved(x, hours):
    """Daily profiles (... x 24) moved later by `hours`, linear between hours, around the day."""
    k = int(np.floor(hours))
    w = hours - k
    return (1 - w) * np.roll(x, k, axis=-1) + w * np.roll(x, k + 1, axis=-1)


def profile_faults(y, f):
    """MSE of the within-day shape left after the best amplitude, the best shift in time (within
    3 hours, steps of 0.25) and both, chosen per series, origin and day with hindsight."""
    y, f = (shape(x, 24).reshape(-1, 24) for x in (y, f))
    shifts = np.arange(-3, 3.01, 0.25)
    m = np.stack([moved(f, d) for d in shifts])
    amp = lambda g: (g * y).sum(-1, keepdims=True) / (g * g).sum(-1, keepdims=True)
    only, both = ((y - m) ** 2).mean(-1), ((y - amp(m) * m) ** 2).mean(-1)
    a = amp(f)[:, 0]
    return {"as forecast": float(((y - f) ** 2).mean()), "best amplitude": float(((y - amp(f) * f) ** 2).mean()),
            "best shift": float(only.min(0).mean()), "both": float(both.min(0).mean()),
            "amplitude 10%": float(np.quantile(a, 0.1)), "amplitude 90%": float(np.quantile(a, 0.9)),
            "mean |shift|, hours": float(np.abs(shifts[only.argmin(0)]).mean())}


def harmonics(e):
    """MSE of the within-day shape by daily harmonic 1..12."""
    p = np.abs(np.fft.rfft(e.reshape(-1, 24), axis=-1)) ** 2 / 24 ** 2
    p = p.mean(0)[1:] * 2
    p[-1] /= 2                                             # the 12th has no sine
    return p


def evaluate_freq(data, freq):
    c, info = collect(data, freq)
    order, block, H = ad.included(data), BLOCK[freq], FREQS[freq]["h_weekly"]
    text, res = [], {}

    def add(title, df, note="", digits=3):
        text.extend([f"### {title}"] + ([note] if note else []) + [ad.table(df, digits)])
        res[title] = json.loads(df.to_json(orient="index"))

    has = np.isfinite(c["tbats"]).all(axis=(0, 2))
    assert np.array_equal(np.isfinite(c["tbats"]).any(axis=(0, 2)), has)
    e_all = c["y"] - c["twistts"]
    et, eb = e_all[:, has], (c["y"] - c["tbats"])[:, has]
    t2, b2 = et ** 2, eb ** 2
    gap = t2 - b2
    labels = np.array([f"e{j + 1:02d}" for j in range(ad.N_ORIGINS)])[has]
    old = np.array([(int(x[1:]) - 1) % ad.TBATS_EVERY == 0 for x in labels])
    names = np.array(order)[:, None, None]
    dates = info.date.to_numpy().reshape(len(order), -1)
    season = info.season.to_numpy().reshape(len(order), -1)
    assert (season[1:] == season[1]).all()
    ne = slice(1, None)                                    # the New England series: same dates
    text.append(f"## {freq.capitalize()} data, {H} steps ahead: {len(order)} series x {has.sum()} origins with TBATS, "
                f"{ad.N_ORIGINS} for TwistTS alone")

    # 1. where
    groups = {"all": (slice(None), slice(None)), "GEF14": (slice(0, 1), slice(None)), "New England (10)": (ne, slice(None))}
    if freq == "hourly":
        groups |= {"8 origins of ar_diagnostic": (slice(None), old), "14 new origins": (slice(None), ~old),
                   "GEF14, new": (slice(0, 1), ~old), "New England, new": (ne, ~old)}
    rows = {}
    for g, (i, j) in groups.items():
        a, b = et[i][:, j], eb[i][:, j]
        d, sd = a ** 2 - b ** 2, shape(a, block) ** 2 - shape(b, block) ** 2
        bt, bb = bias_variance(a), bias_variance(b)
        rows[g] = {"RMSSE TwistTS": float(np.sqrt((a ** 2).mean(-1)).mean()), "RMSSE TBATS": float(np.sqrt((b ** 2).mean(-1)).mean()),
                   "MSE TwistTS": float((a ** 2).mean()), "MSE TBATS": float((b ** 2).mean()), "gap": float(d.mean()), "gap, s.e.": se(d),
                   "shape TwistTS": float((shape(a, block) ** 2).mean()), "shape TBATS": float((shape(b, block) ** 2).mean()),
                   "gap in shape": float(sd.mean()), "gap in shape, s.e.": se(sd), "gap in level": float((d - sd).mean()),
                   "gap in level, s.e.": se(d - sd), "share of gap: shape": float(sd.sum() / d.sum()),
                   "bias^2 TwistTS": bt["bias^2"], "bias^2 TBATS": bb["bias^2"],
                   "share of gap: bias^2": (bt["bias^2"] - bb["bias^2"]) / float(d.mean())}
    add("Summary: size of the gap, level against shape, bias against variance", pd.DataFrame(rows))
    add("By series", where(t2, b2, names))
    steps = np.arange(H)
    if freq == "hourly":
        day = np.array(["Sunday", "Monday"])
        assert all(pd.Timestamp(d).dayofweek == 6 for d in dates.ravel())
        add("By day (the forecast day and the day of the week are the same thing here)", where(t2, b2, day[steps // 24]))
        part = np.array([f"{day[h // 24]} {h % 24 // 4 * 4:02d}-{h % 24 // 4 * 4 + 3:02d} h" for h in steps])
        add("By day and part of the day", where(t2, b2, part))
        hour = pd.DataFrame({"all": where(t2, b2, steps % 24)["share of gap"],
                             "GEF14": where(t2[:1], b2[:1], steps % 24)["share of gap"],
                             "New England": where(t2[ne], b2[ne], steps % 24)["share of gap"]}).rename_axis("hour")
        add("Share of the gap by hour of the day", hour)
        add("By forecast step", where(t2, b2, steps + 1).rename_axis("step"))
    else:
        add("By forecast step (the first is a Sunday)", where(t2, b2, steps + 1).rename_axis("step"))
        add("By day of the week", where(t2, b2, np.array(["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])[steps % 7]))
    add("By season of the origin", where(t2, b2, season[:, has][..., None]))
    add("By season, New England", where(t2[ne], b2[ne], season[ne][:, has][..., None]))
    add("By season, GEF14", where(t2[:1], b2[:1], season[:1][:, has][..., None]))
    by_o = where(t2, b2, labels[:, None])
    by_o.insert(0, "New England date", [str(pd.Timestamp(d))[:10] for d in dates[1, has]])
    by_o.insert(1, "GEF14 date", [str(pd.Timestamp(d))[:10] for d in dates[0, has]])
    by_o["gap, New England"] = gap[ne].mean((0, 2))
    by_o["gap, GEF14"] = gap[0].mean(-1)
    if freq == "hourly":
        add("By origin", by_o)
    else:
        res["By origin"] = json.loads(by_o.to_json(orient="index"))
    cell = np.sort(gap.mean(-1).ravel())[::-1]
    res["concentration"] = {"cells": len(cell), "share TwistTS worse": float((cell > 0).mean()),
                            "top 10% of cells": float(cell[:len(cell) // 10].sum() / cell.sum()),
                            "top 25% of cells": float(cell[:len(cell) // 4].sum() / cell.sum()),
                            "origins where the mean gap is positive": int((gap.mean((0, 2)) > 0).sum())}
    text.append(f"Of the {len(cell)} series x origin cells TwistTS is worse in {res['concentration']['share TwistTS worse']:.0%}; "
                f"the 10% with the largest gap hold {res['concentration']['top 10% of cells']:.0%} of the net gap, the top 25% "
                f"{res['concentration']['top 25% of cells']:.0%} (the rest includes negative gaps). The mean gap is positive at "
                f"{res['concentration']['origins where the mean gap is positive']} of {has.sum()} origins.")
    res["seasonal bias share of MSE, all origins"] = {
        g: {"all": seasonal_bias(e_all[i], season[1]), "shape": seasonal_bias(shape(e_all[i], block), season[1])}
        for g, i in (("New England", ne),)} | {
        "GEF14": {"all": seasonal_bias(e_all[:1], season[0]), "shape": seasonal_bias(shape(e_all[:1], block), season[0])}}
    text.append("Share of the MSE of TwistTS that is a constant error per series, season and step (all 50 origins, corrected "
                "for chance): " + "; ".join(f"{g} {v['all']:.0%} (shape part {v['shape']:.0%})" for g, v in
                                            res["seasonal bias share of MSE, all origins"].items()) + ".")

    # 3. recent residuals
    for g, i in (("all series", slice(None)), ("GEF14", slice(0, 1)), ("New England", ne)):
        add(f"Mean residual path of the last weeks (same weekdays) against the forecast error, {g}, 50 origins",
            predict_table(c["paths"][i], e_all[i], block))
    add("Correlation of the shape of the forecast error with that of the residuals, by their age in weeks, 50 origins",
        pd.DataFrame({g: by_age(c["paths"][i], e_all[i], block) for g, i in (("GEF14", slice(0, 1)), ("New England", ne))})
        .rename_axis("weeks back"))
    recent = c["paths"][:, :, :4].mean(2)
    if freq == "hourly":
        one, sun = c["last"], e_all[..., :24]
        lag = {"one-step residual": {"1 day": corr(one[..., -24:], sun), "1 week": corr(one[..., :24], sun)}}
        cum = one.reshape(*one.shape[:2], 7, 24).cumsum(-1)
        lag["residual since midnight"] = {"1 day": corr(cum[:, :, -1], sun), "1 week": corr(cum[:, :, 0], sun)}
        lag["its shape"] = {"1 day": corr(shape(cum[:, :, -1], 24), shape(sun, 24)), "1 week": corr(shape(cum[:, :, 0], 24), shape(sun, 24))}
        add("Correlation of the error at an hour of the first day with the residual at that hour before the origin, 50 origins",
            pd.DataFrame(lag).T)
        cum = shape(c["month"].reshape(*one.shape[:2], 4, 7, 24).cumsum(-1), 24).mean(2)       # origins are Sundays
        rows = {g: (cum[i] ** 2).mean((0, 1, 3)) for g, i in (("GEF14", slice(0, 1)), ("New England", ne))}
        add("Is it only Sunday and Monday? Mean square of the mean residual shape of the last 4 weeks before the origin, by weekday, 50 origins",
            pd.DataFrame(rows, index=pd.Index(["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], name="day")))
    adj = et - recent[:, has]
    diff = (c["tbats"] - c["twistts"])[:, has]
    rows = {}
    for g, i in (("all", slice(None)), ("GEF14", slice(0, 1)), ("New England", ne)):
        rows[g] = {"corr(TBATS - TwistTS, recent residual), shape": corr(shape(diff[i], block), shape(recent[i][:, has], block)),
                   "MSE TwistTS": float(t2[i].mean()), "less recent residual, shape only": float(((et - shape(recent[:, has], block))[i] ** 2).mean()),
                   "less recent residual": float((adj[i] ** 2).mean()), "MSE TBATS": float(b2[i].mean())}
    add("Does TBATS depart from TwistTS where the recent residuals say so? (last 4 weeks; origins with TBATS)", pd.DataFrame(rows).T,
        "The adjusted columns measure how much of the gap the recent residuals account for; they are not a proposed method.")

    # 4. profile
    if freq == "hourly":
        S = lambda x: shape(x, 24)
        past = c["past"][:, :, :4].mean(2)[:, has]
        prof = {"TwistTS": c["twistts"][:, has], "TBATS": c["tbats"][:, has], "last 4 weeks": past, "actual": c["y"][:, has]}
        rows = {f"{a} - {b}": {g: float(np.sqrt(np.mean((S(prof[a]) - S(prof[b]))[i] ** 2))) for g, i in (("GEF14", slice(0, 1)), ("New England", ne))}
                for a, b in (("TwistTS", "last 4 weeks"), ("TBATS", "last 4 weeks"), ("actual", "last 4 weeks"), ("TwistTS", "actual"), ("TBATS", "actual"))}
        add("Root mean square distance between within-day profiles", pd.DataFrame(rows).T)
        for g, i in (("GEF14", slice(0, 1)), ("New England", ne)):
            rows = {}
            for q in ("winter", "spring", "summer", "autumn"):
                j = season[1 if g != "GEF14" else 0][has] == q
                for name, hs in (("03-06 h", range(3, 7)), ("07-10 h", range(7, 11)), ("13-19 h", range(13, 20))):
                    hh = [24 + h for h in hs]
                    rows[f"{q} ({j.sum()}), {name}"] = {k: float(S(v)[i][:, j][..., hh].mean()) for k, v in prof.items()}
            add(f"Monday profile less its daily mean, {g}, by season of the origin (origins)", pd.DataFrame(rows).T)
        add("Kind of fault: MSE of the within-day shape left after the best amplitude or shift, with hindsight",
            pd.DataFrame({f"{m}, {g}": profile_faults(c["y"][i][:, has], prof[m][i]) for g, i in (("GEF14", slice(0, 1)), ("New England", ne))
                          for m in ("TwistTS", "TBATS")}).T)
        add("MSE of the within-day shape by daily harmonic", pd.DataFrame(
            {f"{m}, {g}": harmonics(e[i]) for g, i in (("GEF14", slice(0, 1)), ("New England", ne)) for m, e in (("TwistTS", et), ("TBATS", eb))},
            index=pd.RangeIndex(1, 13, name="harmonic")))
        terms = {}
        for s in order:
            k = np.array([(sum(b == 0 for a, b in T), sum(a == 0 for a, b in T), sum(a != 0 and b != 0 for a, b in T)) for T in
                          (json.loads(terms_path(s, f"e{j + 1:02d}").read_text())["terms"] for j in range(ad.N_ORIGINS))])
            terms[s] = {"daily, mean": float(k[:, 0].mean()), "daily, range": f"{k[:, 0].min()}-{k[:, 0].max()}",
                        "weekly, mean": float(k[:, 1].mean()), "cross, mean": float(k[:, 2].mean())}
        add("Harmonics chosen by TwistTS, 50 origins", pd.DataFrame(terms).T)
    res["shares with 90% intervals"] = {"GEF14": [float(gap[0].sum() / gap.sum()), *boot(gap[:1], gap)]}
    sgap = shape(et, block) ** 2 - shape(eb, block) ** 2
    res["shares with 90% intervals"]["shape"] = [float(sgap.sum() / gap.sum()), *boot(sgap, gap)]
    if freq == "daily":
        summer = np.where((season[:, has] == "summer")[..., None], gap, 0)
        res["shares with 90% intervals"]["summer origins"] = [float(summer.sum() / gap.sum()), *boot(summer, gap)]
    if freq == "hourly":
        for name, hs in (("steps 13-19 and 36-43", [*range(12, 19), *range(35, 43)]), ("hours 13-19 of both days", [*range(13, 20), *range(37, 44)]),
                         ("Monday", [*range(24, 48)])):
            res["shares with 90% intervals"][name] = [float(gap[..., hs].sum() / gap.sum()), *boot(gap[..., hs], gap)]
            res["shares with 90% intervals"][name + ", new origins"] = [float(gap[:, ~old][..., hs].sum() / gap[:, ~old].sum())]
    text.append("Shares of the gap with 90% intervals (origins resampled): " + "; ".join(
        f"{k} {v[0]:.0%}" + (f" ({v[1]:.0%} to {v[2]:.0%})" if len(v) > 1 else "") for k, v in res["shares with 90% intervals"].items()) + ".")
    info["mse_twistts"], info["shape_twistts"] = (e_all ** 2).mean(-1).ravel(), (shape(e_all, block) ** 2).mean(-1).ravel()
    eb_all = c["y"] - c["tbats"]
    info["mse_tbats"], info["shape_tbats"] = (eb_all ** 2).mean(-1).ravel(), (shape(eb_all, block) ** 2).mean(-1).ravel()
    info["mse_recent_residual"] = (recent ** 2).mean(-1).ravel()
    return text, res, info


def evaluate(data):
    text, out, frames = [], {}, []
    for freq in FREQS:
        t, out[freq], info = evaluate_freq(data, freq)
        text += t
        frames.append(info)
    ad.RESULTS.joinpath("error_analysis.json").write_text(json.dumps(out, indent=1))
    pd.concat(frames).to_csv(ad.RESULTS / "error_analysis.csv", index=False, float_format="%.6g")
    path = ad.RESULTS / "error_analysis.md"
    top = path.read_text().split(MARK)[0] if path.exists() else ""          # the text above the mark is by hand
    path.write_text(top + MARK + "\n\n" + "\n\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tbats", "terms", "evaluate"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = ad.read_data()
    if args.stage == "evaluate":
        return evaluate(data)
    return (run_tbats if args.stage == "tbats" else run_terms)(data, args.workers)


if __name__ == "__main__":
    sys.exit(main())
