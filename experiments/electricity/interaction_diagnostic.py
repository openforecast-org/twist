# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Diagnostic: does a log transform, or do forced day-by-year cross terms, let TwistTS follow the
yearly change of the daily profile and close its gap to TBATS? Exploration data only; the package
is not changed.

The specification below was fixed (and committed) before any forecast error of arms B, C, C0 or D
was computed. Same series, windows, seed and origins as ar_diagnostic.py and error_analysis.py:
hourly the 22 origins with TBATS, daily all 50.

A   TwistTS with the defaults, from the cache of ar_diagnostic.py (hourly: its terms from the cache of
    error_analysis.py). Daily A is refitted for its terms and must repeat the cached forecasts;
    so must hourly A at the first origin of every series.
B   A fitted to log(y); the forecasts are exp() of its forecasts, without a bias correction.
    TwistTS has no argument `transform` (only TwistGlobal has); this is what TwistGlobal does.
C   A with a clock of one year added (8766 hours; 365.25 days), which the defaults lack, and
      hourly: cross terms of daily harmonics 1, 2, 3, 4 with yearly harmonics 1, 2, both signs: 16 terms;
      daily:  cross terms of weekly harmonics 1, 2, 3 with yearly harmonics 1, 2, both signs: 12 terms.
    Both signs give all four products of sines and cosines. The yearly clock also gets its own
    harmonics 1 and 2: the first smoothing of the package takes yearly harmonics out of the level
    as soon as there is a yearly clock, and the cross terms should not have to imitate them. The
    other clocks stay "auto" (the search runs again with the forced terms in every fit). Ridge
    and all other settings: the defaults. Through the public API: periods, harmonics, cross_terms.
D   C fitted to log(y), forecasts as in B.
C0  control: C without the cross terms. It separates the interaction from the yearly clock itself.

Hourly origins (reduced for cost, before any forecast error was computed: with a yearly clock no two
hours share their places in all cycles, and a fit takes minutes): B at all 22; C and D at every
second of the 22 from the first, 11 origins, and for GEF14, where fits are cheaper, at all 22; C0
at every fourth, 6 origins. The main tables use the 11 origins common to A, B, C, D and TBATS.

Why these orders: daily harmonics 1 to 4 can draw a rise limited to hours 13-19, and 4 is the highest
that the default fits use often; 3 is the highest a weekly cycle of daily data has; 2 yearly
harmonics allow different summer and winter effects, and two years of data support few more.
A fit counts as extreme when a warp shape k is outside [0.1, 10].

Usage: python interaction_diagnostic.py fit|evaluate [--workers N]   (resumable, cached per fit)
"""
import argparse
import json
import multiprocessing
import sys
import time

import ar_diagnostic as ad            # first: it pins the numerical libraries to one thread
import error_analysis as ea
import numpy as np
import pandas as pd

from common import FREQS, HERE, scale, seeds, time_index, window

CACHE = HERE / "output" / "interaction_diagnostic"
MARK = "<!-- tables below are written by interaction_diagnostic.py evaluate -->"
YEAR = {"hourly": 8766.0, "daily": 365.25}
SHORT = {"hourly": (1, 2, 3, 4), "daily": (1, 2, 3)}      # harmonics of the first clock in the cross terms
YEARLY = (1, 2)
ARMS = ("A", "B", "C", "D", "C0")
AFTERNOON = {"hourly": [*range(13, 20), *range(37, 44)]}  # hours 13-19 of both days; origins are midnights


def forced(freq):
    """The cross terms of arms C and D as {clock: multiplier}; the yearly clock is the last."""
    year = len(FREQS[freq]["periods"])
    return [{0: d, year: sign * k} for d in SHORT[freq] for k in YEARLY for sign in (1, -1)]


def model(freq, arm):
    from twist import TwistTS
    periods, seed = FREQS[freq]["periods"], seeds()[0]
    if arm in "AB":
        return TwistTS(periods=periods, seed=seed)
    return TwistTS(periods=(*periods, YEAR[freq]), harmonics=["auto"] * len(periods) + [len(YEARLY)],
                   cross_terms=() if arm == "C0" else forced(freq), seed=seed)


def origins(data, freq, s):
    return ea.tbats_origins(data["hourly"][s][0]) if freq == "hourly" else ad.origins(data[freq][s][0], freq)


def arm_origins(data, freq, arm, s):
    """The origins at which an arm is fitted (hourly: see above; daily: all)."""
    o = origins(data, freq, s)
    if freq == "daily" or arm == "B":
        return o
    if arm == "A":
        return o[:1]                                   # the check of the cache
    return o[::4] if arm == "C0" else o if s == "GEF14" else o[::2]


def fit_path(freq, arm, s, label):
    return CACHE / freq / arm / f"{s}_{label}.json"


def fit_one(job):
    freq, arm, s, o, times, y = job
    import torch
    torch.set_num_threads(1)
    t, logs, out = time_index(times, freq), arm in "BD", {}
    tic = time.process_time()
    try:
        m = model(freq, arm).fit(t, np.log(y) if logs else y)
        fc = m.predict(t[-1] + np.arange(1, o["H"] + 1))
        p = m.get_params()
        out = {"fc": (np.exp(fc) if logs else fc).tolist(), "alpha": float(m.level_["alpha"]),
               **{k: np.asarray(p[k]).tolist() for k in ("m", "k", "t0", "N", "a", "e")}}
    except Exception as error:                         # a failure is a result: recorded and reported
        out = {"failed": repr(error)}
    out["cpu"] = time.process_time() - tic
    if arm == "A" and "fc" in out:
        same = np.allclose(out["fc"], np.load(ad.fit_path(freq, s, o["label"]))["fc"], rtol=1e-8)
        assert same, f"arm A does not repeat the cache: {freq} {s} {o['label']}"
    path = fit_path(freq, arm, s, o["label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)


def run_fits(data, workers):
    jobs = []
    for freq in FREQS:
        for arm in ("B", "A", "C", "D", "C0"):
            for s in ad.included(data):
                jobs += [(freq, arm, s, o, *window(*data[freq][s], freq, o["origin"])) for o in arm_origins(data, freq, arm, s)
                         if not fit_path(freq, arm, s, o["label"]).exists()]
    print(f"{len(jobs)} fits, {workers} workers", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            if i % 100 == 0:
                print(i, flush=True)
    (CACHE / "fit.done").write_text("done\n")


# ------------------------------------------------------------------------------- forecasts
def read_fits(data, freq):
    """{(arm, series, origin label): record}"""
    out = {}
    for arm in ARMS:
        for s in ad.included(data):
            for o in arm_origins(data, freq, arm, s):
                path = fit_path(freq, arm, s, o["label"])
                if path.exists():
                    out[arm, s, o["label"]] = json.loads(path.read_text())
    return out


def errors(data, freq, fits):
    """({method: errors over the RMSSE scale, series x origin x step}, seasons of the origins, failed fits).
    A failed fit has the errors of arm A (as if the user fell back on the defaults); it is counted."""
    c, info = ea.collect(data, freq)
    names = ad.included(data)
    every = [o["label"] for o in ad.origins(data[freq][names[0]][0], freq)]
    used = [o["label"] for o in origins(data, freq, names[0])]
    pick = [every.index(x) for x in used]
    e = {"A": (c["y"] - c["twistts"])[:, pick], "TBATS": (c["y"] - c["tbats"])[:, pick]}
    assert all(np.isfinite(v).all() for v in e.values())
    failed = []
    for arm in ("B", "C", "D", "C0"):
        e[arm] = e["A"].copy()
        for i, s in enumerate(names):
            times, y = data[freq][s]
            for j, o in enumerate(origins(data, freq, s)):
                rec, n = fits.get((arm, s, o["label"])), o["origin"]
                if rec is None:                        # not fitted at this origin (arm_origins)
                    e[arm][i, j] = np.nan
                    continue
                if "failed" in rec or not np.all(np.isfinite(rec["fc"])):
                    failed.append((arm, s, o["label"], rec.get("failed", "not finite")))
                    continue
                e[arm][i, j] = (y[n:n + o["H"]] - rec["fc"]) / scale(window(times, y, freq, n)[1])
    season = np.array([ea.SEASONS[d.month] for d in info.date[:len(every)]])[pick]
    return {m: e[m] for m in (*ARMS, "TBATS")}, season, failed


def rmsse(e):
    return np.sqrt((e ** 2).mean(axis=-1))


def compare(e):
    """Per method: mean and median RMSSE, the paired difference from A with its standard error over the
    origins (series averaged first), and the share of the gap to TBATS closed, in RMSSE and in MSE,
    with 90% intervals from resampling the origins."""
    r, q, out = {m: rmsse(v) for m, v in e.items()}, {m: (v ** 2).mean(-1) for m, v in e.items()}, {}
    for m in e:
        d = (r[m] - r["A"]).mean(0)
        row = {"mean RMSSE": r[m].mean(), "median RMSSE": np.median(r[m]), "less A": d.mean(),
               "s.e.": d.std(ddof=1) / np.sqrt(len(d)), "share better than A": (r[m] < r["A"]).mean(), "MSE": q[m].mean()}
        for name, x in (("RMSSE", r), ("MSE", q)):
            num, den = x["A"] - x[m], x["A"] - x["TBATS"]
            lo, hi = ea.boot(num, den)
            row[f"gap closed, {name}"] = num.sum() / den.sum()
            row[f"90% interval, {name}"] = f"{lo:.2f} to {hi:.2f}"
        out[m] = {k: v if isinstance(v, str) else float(v) for k, v in row.items()}
    return pd.DataFrame(out).T.rename_axis("")


# ------------------------------------------------------------------------------- amplitude and level
def day_profiles(times, y):
    """Working days (Monday to Friday) as rows: (values by hour, 'year-month', season)."""
    Y, first = y.reshape(-1, 24), times[::24]
    on = first.dayofweek < 5
    return Y[on], first[on].strftime("%Y-%m").to_numpy(), np.array([ea.SEASONS[m] for m in first[on].month])


def by_month(x, months):
    return pd.DataFrame(x).groupby(months).mean().to_numpy()


def line(x, z):
    """Slope and R^2 of z on x, and the R^2 with the slope held at 1."""
    b = np.polyfit(x, z, 1)[0]
    return b, np.corrcoef(x, z)[0, 1] ** 2, 1 - np.var(z - x) / np.var(z)


def interaction_of(P):
    """Profiles P (times x hours, or weekdays), the mean of every row removed: how the profile varies.
    'varying': share of the sum of squares that is not the mean profile. 'first': share of the first
    component of that. 'mean profile': share of it that a changing size of the mean profile explains.
    'total first': share of the first component of P itself, 1 if P is one curve times one amplitude."""
    P = P - P.mean(1, keepdims=True)
    mean, I = P.mean(0), P - P.mean(0)
    U, s, V = np.linalg.svd(I, full_matrices=False)
    curve = V[0]
    out = {"varying": (I ** 2).sum() / (P ** 2).sum(), "first": s[0] ** 2 / (s ** 2).sum(),
           "second": s[1] ** 2 / (s ** 2).sum(),
           "total first": np.linalg.svd(P, compute_uv=False)[0] ** 2 / (P ** 2).sum(),
           "mean profile": ((I @ mean) ** 2).sum() / (mean @ mean) / (I ** 2).sum(),
           "curve ~ mean profile": abs(np.corrcoef(curve, mean)[0, 1])}
    if P.shape[1] == 24:
        out["curve at 13-19"] = (curve[13:20] ** 2).sum()
    return {k: float(v) for k, v in out.items()}


def amplitude(data):
    """The size of the daily profile (standard deviation of the 24 hours of a working day) against the
    daily mean, over days and over the means of the logs by calendar month."""
    rows, rise, rank = {}, {}, {}
    for s in ad.included(data):
        Y, months, season = day_profiles(*data["hourly"][s])
        L, A = np.log(Y.mean(1)), np.log(Y.std(1))
        l, a, g = (by_month(v, months)[:, 0] for v in (L, A, np.log(np.log(Y).std(1))))
        slope, r2, r2_1 = line(l, a)
        d_slope, d_r2, _ = line(L, A)
        rows[s] = {"slope, months": slope, "R2": r2, "R2 with slope 1": r2_1, "slope, days": d_slope, "R2, days": d_r2,
                   "s.d. of log amplitude": a.std(), "the same of log y": g.std(), "months": len(l)}
        rel = Y[:, 13:20].mean(1) / Y.mean(1) - 1
        rise[s] = {q: rel[season == q].mean() for q in ("winter", "spring", "summer", "autumn")}
        for name, Z in (("y", Y), ("log y", np.log(Y))):
            rank[f"{s}, {name}"] = interaction_of(by_month(Z, months))
    return tuple(pd.DataFrame(x).T.rename_axis("") for x in (rows, rise, rank))


# ------------------------------------------------------------------------------- rank of the interaction
def coefficient_matrix(rec, freq):
    """Coefficients of the forced cross terms on products of waves: rows sin d, cos d of the first clock
    (d in SHORT), columns sin k, cos k of the yearly clock. With g = d a + k b: sin g and cos g of
    both signs of k give the four products."""
    N, a, e, year = [tuple(r) for r in rec["N"]], rec["a"], rec["e"], len(FREQS[freq]["periods"])
    M = np.zeros((2 * len(SHORT[freq]), 2 * len(YEARLY)))
    for i, d in enumerate(SHORT[freq]):
        for j, k in enumerate(YEARLY):
            row = lambda sign: tuple(d if c == 0 else sign * k if c == year else 0 for c in range(year + 1))
            p, m = N.index(row(1)), N.index(row(-1))
            M[2 * i, 2 * j + 1] = a[p] + a[m]           # sin d cos k
            M[2 * i + 1, 2 * j] = a[p] - a[m]           # cos d sin k
            M[2 * i + 1, 2 * j + 1] = e[p] + e[m]       # cos d cos k
            M[2 * i, 2 * j] = e[m] - e[p]               # sin d sin k
    return M


def waves_of(rec, clock, orders, u):
    """sin, cos of the orders (interleaved) of the warped clock at the times u."""
    k, x = rec["k"][clock], np.remainder((np.asarray(u, float) + rec["t0"][clock]) / rec["m"][clock], 1.0)
    w = 0.5 + np.arctan2(-k * np.cos(np.pi * x), np.sin(np.pi * x)) / np.pi
    return np.column_stack([f(2 * np.pi * n * w) for n in orders for f in (np.sin, np.cos)])


def rank_of_fit(rec, freq):
    """Singular values of the coefficients, and interaction_of the fitted profiles: days of a year x
    hours (weekdays), of the terms of the first clock alone and the forced cross terms. The profile is in
    clock time: all clocks count from 2000-01-01, midnight (a Saturday)."""
    M, year = coefficient_matrix(rec, freq), len(FREQS[freq]["periods"])
    s = np.linalg.svd(M, compute_uv=False)
    n = 24 if freq == "hourly" else 7
    own = [(r[0], a, e) for r, a, e in zip(rec["N"], rec["a"], rec["e"]) if r[0] and not any(r[1:])]
    D, Y = waves_of(rec, 0, SHORT[freq], np.arange(n)), waves_of(rec, year, YEARLY, np.linspace(0, YEAR[freq], 366)[:-1])
    main = waves_of(rec, 0, [r[0] for r in own], np.arange(n)) @ np.array([v for r in own for v in r[1:]])
    out = {f"s{i + 1}": float(v) for i, v in enumerate(s)}
    out["coefficients, first"] = float(s[0] ** 2 / (s ** 2).sum())
    out["coefficients, second"] = float(s[1] ** 2 / (s ** 2).sum())
    return {**out, **interaction_of(main + Y @ M.T @ D.T)}


def check_matrix(rec, freq):
    """The products must equal the cross terms computed from their phases, at arbitrary times."""
    u, year = np.linspace(0, 3 * YEAR[freq], 1001), len(FREQS[freq]["periods"])
    direct = np.zeros(len(u))
    w = {}
    for c in (0, year):
        W = waves_of(rec, c, (1,), u)
        w[c] = np.arctan2(W[:, 0], W[:, 1])
    for r, a, e in zip(rec["N"], rec["a"], rec["e"]):
        if r[0] and r[year]:
            g = r[0] * w[0] + r[year] * w[year]
            direct += a * np.sin(g) + e * np.cos(g)
    D, Y = waves_of(rec, 0, SHORT[freq], u), waves_of(rec, year, YEARLY, u)
    assert np.allclose(((D @ coefficient_matrix(rec, freq)) * Y).sum(1), direct)


# ------------------------------------------------------------------------------- report
def term_table(data, freq, fits):
    """What arm A contains per series: the share of the fits with each kind of term."""
    rows = {}
    for s in ad.included(data):
        if freq == "hourly":
            N = [json.loads(ea.terms_path(s, o["label"]).read_text())["terms"] for o in origins(data, freq, s)]
        else:
            N = [fits["A", s, o["label"]]["N"] for o in origins(data, freq, s)]
        alone = [[r[0] for r in x if r[0] and not any(r[1:])] for x in N]
        rows[s] = {"fits": len(N), **{f"h{n}": float(np.mean([n in x for x in alone])) for n in range(1, 9 if freq == "hourly" else 4)}}
        if freq == "hourly":
            rows[s]["weekly harmonics"] = float(np.mean([sum(r[0] == 0 for r in x) for x in N]))
            rows[s]["day-by-week terms"] = float(np.mean([sum(r[0] != 0 and r[1] != 0 for r in x) for x in N]))
        rows[s]["terms with the year"] = 0 if all(len(r) == len(FREQS[freq]["periods"]) for x in N for r in x) else 1
    return pd.DataFrame(rows).T.rename_axis("")


def pooled(d, order):
    d = d.copy()
    d.loc["mean"] = d.loc[order].mean()
    return d


def evaluate(data):
    names, out, text, frames = ad.included(data), {}, [], []
    ne = [s for s in names if s != "GEF14"]
    for freq in FREQS:
        fits = read_fits(data, freq)
        e, season, failed = errors(data, freq, fits)
        labels = [o["label"] for o in origins(data, freq, names[0])]
        S, _, H = e["A"].shape
        res = out[freq] = {"series": S, "failed": failed}
        full, seasons, full_labels = e, season, labels          # every origin with TBATS, C, D and C0 with gaps
        on, half = (np.isfinite(e[m][:, :, 0]).all(0) for m in ("C", "C0"))
        e, season, labels, O = {m: v[:, on] for m, v in e.items() if m != "C0"}, season[on], [x for x, k in zip(labels, on) if k], int(on.sum())
        res["origins used"] = labels
        text.append(f"## {freq.capitalize()} data, {H} {'hours' if freq == 'hourly' else 'days'} ahead: {S} series x {O} origins")

        def put(title, key, d, digits=3):
            res[key] = d.to_dict("index")
            text.extend([f"### {title}", ad.table(d, digits)])
        parts = {"all steps": range(H), **({"hours 13-19": AFTERNOON[freq]} if freq in AFTERNOON else {})}
        groups = {"all series": names, "GEF14": ["GEF14"], "New England (10)": ne}
        for part, steps in parts.items():
            for group, which in groups.items():
                i = [names.index(s) for s in which]
                put(f"{part}, {group} ({len(i) * O} series x origins)", f"{part}, {group}", compare({m: v[i][:, :, list(steps)] for m, v in e.items()}))
        for part, steps in parts.items():
            sub = {m: v[:, half][:, :, list(steps)] for m, v in full.items()}
            put(f"With the control C0, {part} ({S * half.sum()} series x origins)", f"control, {part}",
                compare(sub))
            if freq == "hourly":
                put(f"GEF14 at all {len(full_labels)} origins, {part}", f"GEF14, {len(full_labels)} origins, {part}",
                    compare({m: v[:1][:, :, list(steps)] for m, v in full.items() if m != "C0"}))
                put(f"A, B and TBATS at all {len(full_labels)} origins, {part} ({S * len(full_labels)} series x origins)", f"{len(full_labels)} origins, {part}",
                    compare({m: full[m][:, :, list(steps)] for m in ("A", "B", "TBATS")}))
        for part, steps in parts.items():
            put(f"Mean RMSSE per series, {part} ({O} origins each)", f"per series, {part}",
                pd.DataFrame({m: rmsse(v[:, :, list(steps)]).mean(1) for m, v in e.items()}, index=pd.Index(names, name="")))
            closed = {m: {s: float((rmsse(e["A"][i][:, list(steps)]) - rmsse(v[i][:, list(steps)])).mean()) for i, s in enumerate(names)}
                      for m, v in e.items() if m != "A"}
            se = {m: {s: float((rmsse(e["A"][i][:, list(steps)]) - rmsse(v[i][:, list(steps)])).std(ddof=1) / np.sqrt(O)) for i, s in enumerate(names)}
                  for m, v in e.items() if m != "A"}
            put(f"RMSSE of A less that of each method, per series, {part}: mean (s.e. over the origins)", f"gain per series, {part}",
                pd.DataFrame({m: {s: f"{closed[m][s]:.3f} ({se[m][s]:.3f})" for s in names} for m in closed}).rename_axis(""))
        r, pairs = {m: rmsse(v).mean(0) for m, v in e.items()}, {}
        for m, ref in (("C", "TBATS"), ("C", "B"), ("D", "C")):
            pairs[f"{m} less {ref}"] = {"mean": float((r[m] - r[ref]).mean()), "s.e.": float((r[m] - r[ref]).std(ddof=1) / np.sqrt(O))}
        put("Other paired differences of the RMSSE, all series", "pairs", pd.DataFrame(pairs).T.rename_axis(""))
        block = ea.BLOCK[freq]
        put(f"MSE: level and shape of a {'day' if freq == 'hourly' else 'week'}", "level and shape", pd.DataFrame(
            {m: {"level": float((ea.level(v, block) ** 2).mean()), "shape": float((ea.shape(v, block) ** 2).mean()),
                 "level, GEF14": float((ea.level(v, block)[0] ** 2).mean()), "shape, GEF14": float((ea.shape(v, block)[0] ** 2).mean()),
                 "level, New England": float((ea.level(v, block)[1:] ** 2).mean()), "shape, New England": float((ea.shape(v, block)[1:] ** 2).mean())}
             for m, v in e.items()}).T.rename_axis(""))
        put("MSE by season (origins)", "season", pd.DataFrame(
            {m: {f"{q} ({(season == q).sum()})": float((v[:, season == q] ** 2).mean()) for q in ("winter", "spring", "summer", "autumn")}
             for m, v in e.items()}).T.rename_axis(""))
        cut = [range(i, i + 6) for i in range(0, H, 6)] if freq == "hourly" else [[i] for i in range(H)]
        put("Scaled RMSE by step", "steps", pd.DataFrame(
            {m: [float(np.sqrt((v[:, :, list(c)] ** 2).mean())) for c in cut] for m, v in e.items()},
            index=pd.Index([f"{c[0] + 1}-{c[-1] + 1}" if len(c) > 1 else str(c[0] + 1) for c in cut], name="steps")))
        put("Bias: mean error by step (actual less forecast, scaled)", "bias", pd.DataFrame(
            {m: [float(v[:, :, list(c)].mean()) for c in cut] for m, v in e.items()},
            index=pd.Index([f"{c[0] + 1}-{c[-1] + 1}" if len(c) > 1 else str(c[0] + 1) for c in cut], name="steps")))
        put("Terms of arm A: share of fits with each harmonic h of the first clock, and mean numbers of the others", "terms of A", term_table(data, freq, fits), 2)
        info = {}
        for arm in ARMS:
            recs = [r for (a, _, label), r in fits.items() if a == arm and "fc" in r and (label in labels or arm == "A")]
            cpu = [r["cpu"] for r in recs] if (freq, arm) != ("hourly", "A") else \
                [float(np.load(ad.fit_path(freq, s, o["label"]))["cpu"]) for s in names for o in origins(data, freq, s) if o["label"] in labels]
            k = np.array([r["k"] for r in recs])
            extreme = ((k < 0.1) | (k > 10)).any(1)
            info[arm] = {"fits": len(recs), "failed": sum(f[0] == arm for f in failed), "CPU s, mean": float(np.mean(cpu)),
                         "CPU s, median": float(np.median(cpu)), "CPU s, max": float(np.max(cpu)),
                         "terms, mean": float(np.mean([len(r["N"]) for r in recs])), "share with an extreme warp": float(extreme.mean()),
                         "of the first clock": float(((k[:, 0] < 0.1) | (k[:, 0] > 10)).mean()),
                         "smallest alpha": min(r["alpha"] for r in recs)}
        put("Cost and warps (hourly A: the check refits; its CPU time from the cache)", "fits", pd.DataFrame(info).T.rename_axis(""))
        for arm in ("C", "D"):
            rows = []
            for (a, s, label), r in fits.items():
                if a == arm and "fc" in r and label in labels:
                    check_matrix(r, freq)
                    rows.append({"series": s, "origin": label, **rank_of_fit(r, freq)})
            g = pd.DataFrame(rows)
            med = g.drop(columns="origin").groupby("series").median().loc[names].rename_axis("")
            med.loc["median of all"] = g.drop(columns=["origin", "series"]).median()
            med.loc["10% of all"], med.loc["90% of all"] = (g.drop(columns=["origin", "series"]).quantile(q) for q in (0.1, 0.9))
            put(f"Arm {arm}: singular values s and shares of the interaction, medians over the {O} origins", f"rank {arm}", med)
        for i, s in enumerate(names):
            for j, label in enumerate(full_labels):
                row = {"freq": freq, "series": s, "origin": label, "season": seasons[j]}
                row.update({f"rmsse_{m}": float(rmsse(v[i, j])) for m, v in full.items()})
                if freq in AFTERNOON:
                    row.update({f"rmsse_13_19_{m}": float(rmsse(v[i, j, AFTERNOON[freq]])) for m, v in full.items()})
                row.update({f"cpu_{a}": fits[a, s, label]["cpu"] for a in ARMS if (a, s, label) in fits and (freq, a) != ("hourly", "A")})
                frames.append(row)
    a, rise, rank = amplitude(data)
    text.append("## Amplitude and level in the data (hourly, Monday to Friday, all exploration data, no model)")
    for title, key, d in (("Log amplitude on log daily mean", "amplitude", pooled(a, names)),
                          ("Mean of hours 13-19 over the mean of the day, less 1", "afternoon rise", pooled(rise, names)),
                          ("How the mean profile of a month varies", "rank in the data", rank)):
        out[key] = d.to_dict("index")
        text.extend([f"### {title}", ad.table(d)])
    ad.RESULTS.joinpath("interaction_diagnostic.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(frames).to_csv(ad.RESULTS / "interaction_diagnostic.csv", index=False, float_format="%.6g")
    path = ad.RESULTS / "interaction_diagnostic.md"
    top = path.read_text().split(MARK)[0] if path.exists() else ""          # the text above the mark is by hand
    path.write_text(top + MARK + "\n\n" + "\n\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "evaluate"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = ad.read_data()
    if args.stage == "fit":
        run_fits(data, args.workers)
    else:
        evaluate(data)


if __name__ == "__main__":
    sys.exit(main())
