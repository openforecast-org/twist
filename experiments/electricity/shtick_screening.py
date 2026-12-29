# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Can shtick() of greybox tell where TwistTS needs cross terms? Exploration data only, no change to the package.

SPECIFICATION, fixed and committed before any strength was related to a forecast error.

Windows. The two-year training windows of rank_one_prototype.py, at which arms A, C and Fa are cached:
11 series, 11 hourly origins (Sundays, midnight) and 50 daily ones.

Strengths. greybox.shtick(x, LAGS, harmonics=3, interactions=True), the default number of harmonics; lags 24,
168, 8766 (hourly) and 7, 365.25 (daily). Sensitivity: harmonics 4, 3, 2 (daily 3, 2), near the orders of arm C.

Inputs x.
  raw      the training window as it is. PRIMARY: it needs no fit.
  onestep  y[t] - level[t-1] - drift of arm A: fitted waves plus one-step error. This is "the window with the
           level removed". Not y[t] - level[t]: with alpha at its bound (0.9999, all hourly fits) that is the
           fitted waves of A alone, and holds no interaction which A does not have. Not the level of the fit
           with cross terms at held clocks (Fa): it assumes the terms whose need is in question.
           An interaction X enters onestep as about X[t] - X[t-1], which is also how TwistTS estimates it.
  ma       y less its centred moving average over one day (daily data: a week). Needs no fit.
  level    y[t] - level[t] of arm A, only to show the point above.

Null references: main effects (seasonal and trend) as fitted, plus residuals without interaction.
  spectrum PRIMARY, for all blocks. Gaussian noise with the spectrum of the residuals of the whole model. The
           model takes power out at the frequencies of its terms; the spectrum there is filled in from the
           neighbours: S[j] = sum of the periodogram / sum of (1 - leverage) over the 2 w + 1 Fourier
           frequencies around j, w = 12 (sensitivity: 6 and 24). In a two-year window the yearly
           sidebands of a line are at every second Fourier frequency, so its neighbours are changes of the
           profile which are as slow but not yearly. Plain phase randomisation of the residuals from the main
           effects is not used: it keeps the periodogram, hence the interaction itself.
  weeks    residuals from the main effects, whole weeks in random order. Keeps their distribution and all
           dependence within a week, day-by-week included: a null for the blocks with year and trend only. It
           spreads slow changes of the profile over all frequencies, so it is the more lenient null.
  Whole years cannot be resampled: there are two.
499 surrogates per window; p = (1 + number of surrogates at least as strong) / 500.
Check of the size: a surrogate of each window is treated as data (its own spectrum, 199 surrogates).

Relation to the forecasts. Gain = RMSSE of A less RMSSE of Fa (primary; the cheap arm a rule would use) or C.
Hourly block: day-by-year; daily block: week-by-year. Reported: correlations over all fits, within GEF14, within
New England, over the means of the series; intervals from resampling the origins for all series together. One rule is
stated in advance: include the block when its strength exceeds the 95% point of the spectrum null. The mean
RMSSE is also shown for a grid of fixed thresholds, as a description; no threshold is chosen by it.

Cross-check. stick(x, (24, 168), interactions=True) against shtick() for day-by-week, at three origins per series.

Usage: python shtick_screening.py levels|screen|stick|evaluate [--workers N]
"""
import argparse
import json
import multiprocessing
import resource
import sys
import time
import warnings

import ar_diagnostic as ad          # first: it pins the numerical libraries to one thread
import numpy as np
import pandas as pd
import rank_one_prototype as r1
from scipy import linalg, stats

from common import FREQS, HERE, time_index, window

CACHE = HERE / "output" / "shtick_screening"
MARK = "<!-- tables below are written by shtick_screening.py evaluate -->"
LAGS = {"hourly": (24, 168, 8766), "daily": (7, 365.25)}
NAMES = {"hourly": ("day", "week", "year", "trend"), "daily": ("week", "year", "trend")}
HARMONICS = 3
ORDERS_C = {"hourly": (4, 3, 2), "daily": (3, 2)}
WEEK = {"hourly": 168, "daily": 7}
INPUTS = ("raw", "onestep", "ma")
WIDTH, WIDTHS, DRAWS, INNER = 12, (6, 24), 499, 199
TARGET = {"hourly": "day:year", "daily": "week:year"}


def observed(x, freq, harmonics=HARMONICS):
    """The ANOVA table and the adjusted strength of shtick(), with readable names."""
    from greybox import shtick
    r = shtick(x, LAGS[freq], harmonics=harmonics, interactions=True)
    names = {f"seasonal{lag:.15g}": n for lag, n in zip(LAGS[freq], NAMES[freq])}
    label = lambda s: ":".join(names.get(p, p) for p in s.split(":"))
    return r.anova.rename(index=label), r.strength_adjusted.rename(index=label)


class Design:
    """The model of shtick() as orthonormal columns per term, for many series of one length at once.
    screen_one checks it against shtick() itself on every window."""

    def __init__(self, n, freq):
        t, names = np.arange(n), NAMES[freq]
        lags = LAGS[freq]
        cols = {name: np.column_stack([f(2 * np.pi * k * t / lag) for k in range(1, HARMONICS + 1) for f in (np.sin, np.cos)])
                for name, lag in zip(names, lags)}
        cycle = np.floor(t / lags[-1] + 1e-10)
        cols["trend"] = (cycle[:, None] == np.unique(cycle)[1:]).astype(float)
        pairs = [(a, b) for i, a in enumerate(names[:-1]) for b in names[i + 1:-1]] + [(a, "trend") for a in names[:-1]]
        blocks = {**cols, **{f"{a}:{b}": (cols[a][:, :, None] * cols[b][:, None, :]).reshape(n, -1) for a, b in pairs}}
        Q, self.where, self.n = np.full((n, 1), n ** -0.5), {}, n
        for name, X in blocks.items():
            size = np.linalg.norm(X, axis=0).max()
            for _ in range(2):
                X = X - Q @ (Q.T @ X)
            q, r, _ = linalg.qr(X, mode="economic", pivoting=True)
            q = q[:, np.abs(np.diag(r)) > 1e-7 * size]
            self.where[name] = slice(Q.shape[1], Q.shape[1] + q.shape[1])
            Q = np.column_stack([Q, q])
        self.Q, self.rest = Q, n - Q.shape[1]
        self.main = slice(0, self.where["trend"].stop)
        self.blocks = [b for b in blocks if ":" in b]
        self.leverage = (np.abs(np.fft.rfft(Q, axis=0)) ** 2).sum(1) / n

    def terms(self, X, blocks):
        """Adjusted strength and p-value of the F-test, columns of X x blocks."""
        X = X - X.mean(0)
        C = (self.Q.T @ X) ** 2
        total = (X ** 2).sum(0)
        noise = (total - C.sum(0)) / self.rest
        df = np.array([self.where[b].stop - self.where[b].start for b in blocks])
        ss = np.array([C[self.where[b]].sum(0) for b in blocks]).T
        return np.maximum((ss - df * noise[:, None]) / total[:, None], 0), stats.f.sf(ss / df / noise[:, None], df, self.rest)

    def parts(self, x):
        """Fitted main effects, residuals from them, residuals from the whole model."""
        c = self.Q.T @ x
        main = self.Q[:, self.main] @ c[self.main]
        return main, x - main, x - self.Q @ c

    def spectrum(self, residuals, w):
        """Periodogram without the interactions, see the specification."""
        kernel = np.ones(2 * w + 1)
        power = np.convolve(np.abs(np.fft.rfft(residuals)) ** 2, kernel, "same")
        return np.maximum(power, 0) / np.convolve(np.maximum(1 - self.leverage, 0), kernel, "same")

    def noise(self, S, draws, rng):
        Z = rng.standard_normal((len(S), draws)) + 1j * rng.standard_normal((len(S), draws))
        return np.fft.irfft(Z * np.sqrt(S / 2)[:, None], n=self.n, axis=0)


DESIGNS = {}


def design(n, freq):
    if (n, freq) not in DESIGNS:
        DESIGNS[n, freq] = Design(n, freq)
    return DESIGNS[n, freq]


def by_weeks(res, week, draws, rng):
    """Whole weeks of the residuals in random order; the days after the last whole week stay."""
    m = len(res) // week
    R = res[:m * week].reshape(m, week)
    return np.column_stack([np.r_[R[rng.permutation(m)].ravel(), res[m * week:]] for _ in range(draws)])


# ------------------------------------------------------------------------------- the level of arm A
def path_of(kind, freq, s, label, ending):
    return CACHE / kind / freq / f"{s}_{label}{ending}"


def level_one(job):
    """Refit arm A for its fitted waves, which the caches do not hold; it must repeat the cached forecasts."""
    freq, s, o, times, y = job
    import torch
    torch.set_num_threads(1)
    t = time_index(times, freq)
    m = r1.idg.model(freq, "A").fit(t, y)
    old = np.load(ad.fit_path(freq, s, o["label"]))
    assert np.allclose(m.predict(t[-1] + np.arange(1, o["H"] + 1)), old["fc"], rtol=1e-8), (freq, s, o["label"])
    L = m.level_["values"]
    path = path_of("levels", freq, s, o["label"], ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, level=y - L, onestep=y[1:] - L[:-1] - m.level_["slope"], alpha=m.level_["alpha"])
    tmp.rename(path)


def inputs(freq, s, label, y):
    f = np.load(path_of("levels", freq, s, label, ".npz"))
    half = {"hourly": 12, "daily": 3}[freq]
    w = np.ones(2 * half + 1)
    if freq == "hourly":
        w[[0, -1]] = 0.5
    ma = np.convolve(y, w / w.sum(), "valid")
    return {"raw": y, "onestep": f["onestep"], "ma": y[half:-half] - ma, "level": f["level"]}


# ------------------------------------------------------------------------------- strengths and nulls
def screen_one(job):
    freq, s, o, times, y = job
    out, rng = {}, np.random.default_rng([ad.SERIES.index(s), int(o["label"][1:]), len(y)])
    for name, x in inputs(freq, s, o["label"], y).items():
        table, strength = observed(x, freq)
        rec = out[name] = {"strength": strength.to_dict(), "p F": table["Pr(>F)"].drop("Residuals").to_dict(),
                           "as arm C": observed(x, freq, ORDERS_C[freq])[1].to_dict()}
        if name == "level":
            continue
        d = design(len(x), freq)
        own = d.terms(x[:, None], d.blocks)[0][0]
        assert np.allclose(own, strength[d.blocks], atol=1e-9), (freq, s, o["label"], name)
        main, res, left = d.parts(x)
        rec["lag 1 of the residuals"] = ad.acf(left, [1])[0]

        def against(X, value, blocks):
            v, p = d.terms(X, blocks)
            draws = len(v)
            return {b: {"mean": float(v[:, i].mean()), "median": float(np.median(v[:, i])), "95%": float(np.quantile(v[:, i], 0.95)), "p": float((1 + (v[:, i] >= value[i]).sum()) / (1 + draws)),
                        "F rejects": float((p[:, i] < 0.05).mean())} for i, b in enumerate(blocks)}

        def spectral(w, resid, value, draws):
            return against(main[:, None] + d.noise(d.spectrum(resid, w), draws, rng), value, d.blocks)

        rec["spectrum"] = spectral(WIDTH, left, own, DRAWS)
        for w in WIDTHS:
            rec[f"spectrum {w}"] = spectral(w, left, own, DRAWS)
        rec["weeks"] = against(main[:, None] + by_weeks(res, WEEK[freq], DRAWS, rng), own, d.blocks)
        fake = main + d.noise(d.spectrum(left, WIDTH), 1, rng)[:, 0]
        rec["size"] = spectral(WIDTH, d.parts(fake)[2], d.terms(fake[:, None], d.blocks)[0][0], INNER)
    save(path_of("screen", freq, s, o["label"], ".json"), out)


def save(path, out):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)


# ------------------------------------------------------------------------------- stick(), hourly only
def stick_one(job):
    from greybox import shtick, stick
    freq, s, o, times, y = job
    out = {}
    for name in ("raw", "onestep"):
        x = inputs(freq, s, o["label"], y)[name]
        tic = time.perf_counter()
        d = stick(x, (24, 168), interactions=True)
        out[name] = {"seconds": time.perf_counter() - tic, "stick": d.strength_adjusted.to_dict()}
        for label, lags, k in (("shtick, 3 harmonics", (24, 168), 3), ("shtick, all harmonics", (24, 168), np.inf),
                               ("shtick with the year", LAGS[freq], 3)):
            tic = time.perf_counter()
            out[name][label] = shtick(x, lags, harmonics=k, interactions=True).strength_adjusted.to_dict()
            out[name]["seconds " + label] = time.perf_counter() - tic
    out["peak memory, GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    save(path_of("stick", freq, s, o["label"], ".json"), out)


def run(work, kind, ending, data, workers):
    jobs = []
    for freq in FREQS if kind != "stick" else ("hourly",):
        for s in ad.included(data):
            used = r1.used_origins(data, freq, s)
            for o in used if kind != "stick" else used[::5]:
                if not path_of(kind, freq, s, o["label"], ending).exists():
                    jobs.append((freq, s, o, *window(*data[freq][s], freq, o["origin"])))
    print(f"{kind}: {len(jobs)} windows, {workers} workers", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for _ in pool.imap_unordered(work, jobs):
            pass
    (CACHE / f"{kind}.done").write_text("done\n")


# ------------------------------------------------------------------------------- evaluation
def correlations(X, G):
    """Correlations of strength X and gain G (series x origins), GEF14 first; 90% intervals over the origins."""
    zones = lambda A: A[1:] - A[1:].mean(1, keepdims=True)
    how = {"all fits": lambda x, g: ad_corr(x, g), "all fits, ranks": lambda x, g: ad_corr(stats.rankdata(x), stats.rankdata(g)),
           "means of the 11 series": lambda x, g: ad_corr(x.mean(1), g.mean(1)),
           "means of the 10 New England series": lambda x, g: ad_corr(x[1:].mean(1), g[1:].mean(1)),
           "GEF14, over origins": lambda x, g: ad_corr(x[0], g[0]),
           "New England, all fits": lambda x, g: ad_corr(x[1:], g[1:]),
           "New England, within series": lambda x, g: ad_corr(zones(x), zones(g))}
    rng, O, out = np.random.default_rng(1), X.shape[1], {}
    picks = rng.integers(O, size=(1000, O))
    for name, f in how.items():
        b = [f(X[:, p], G[:, p]) for p in picks]
        out[name] = {"correlation": f(X, G), "5%": float(np.nanquantile(b, 0.05)), "95%": float(np.nanquantile(b, 0.95))}
    return out


def ad_corr(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def se_over_origins(D):
    d = D.mean(0)
    return float(d.std(ddof=1) / np.sqrt(len(d)))


def evaluate(data):
    names, out, text, frames = ad.included(data), {}, [], []
    gains = pd.read_csv(ad.RESULTS / "rank_one_prototype.csv")
    for freq in FREQS:
        labels = [o["label"] for o in r1.used_origins(data, freq, names[0])]
        rec = {(s, x): json.loads(path_of("screen", freq, s, x, ".json").read_text()) for s in names for x in labels}
        blocks, target = list(rec[names[0], labels[0]]["raw"]["spectrum"]), TARGET[freq]
        res = out[freq] = {"series": names, "origins": labels}

        def grid(f):
            return np.array([[f(rec[s, x]) for x in labels] for s in names])

        def put(title, key, rows, digits=4):
            d = pd.DataFrame(rows).T.rename_axis("")
            res[key] = d.to_dict("index")
            text.extend([f"### {title}", ad.table(d.astype({c: float for c in d.columns if not isinstance(d[c].iloc[0], str)}), digits)])

        text.append(f"## {freq.capitalize()} data: {len(names)} series x {len(labels)} windows")
        S = {(i, b): grid(lambda r: r[i]["strength"].get(b, 0.0)) for i in (*INPUTS, "level") for b in blocks}
        for i in INPUTS:
            put(f"Adjusted strength, {i}: mean over origins (standard deviation)", f"strength, {i}",
                {s: {b: f"{S[i, b][k].mean():.5f} ({S[i, b][k].std(ddof=1):.5f})" for b in blocks} for k, s in enumerate(names)})
        for i in INPUTS:
            for null in ("spectrum", "weeks", *(f"spectrum {w}" for w in WIDTHS)):
                rows = {}
                for where, on in (("GEF14", slice(0, 1)), ("New England", slice(1, None))):
                    for b in blocks:
                        if null == "weeks" and b == "day:week":
                            continue
                        q = {k: grid(lambda r: r[i][null][b][k])[on] for k in ("median", "95%", "p", "F rejects")}
                        p = grid(lambda r: r[i]["p F"][b])[on]
                        rows[f"{where}, {b}"] = {"observed": S[i, b][on].mean(), "null median": q["median"].mean(), "null 95%": q["95%"].mean(),
                                                 "above null 95%": (q["p"] <= 0.05).mean(), "median p": np.median(q["p"]),
                                                 "F-test p < 0.05": (p < 0.05).mean(), "F-test p < 0.05 under the null": q["F rejects"].mean()}
                put(f"Against the null '{null}', {i}", f"null {null}, {i}", rows)
        put("Size of the test with the spectrum null at 5%: share of surrogates found significant", "size",
            {i: {b: float((grid(lambda r: r[i]["size"][b]["p"]) <= 0.05).mean()) for b in blocks} for i in INPUTS})
        put(f"{target} by input and orders: mean strength, and lag 1 autocorrelation of the residuals", "inputs",
            {f"{i}, {w}": {"3 harmonics": S[i, target][on].mean(), "orders of arm C": grid(lambda r: r[i]["as arm C"].get(target, 0.0))[on].mean(),
                           "lag 1": grid(lambda r: r[i].get("lag 1 of the residuals", np.nan))[on].mean()}
             for i in (*INPUTS, "level") for w, on in (("GEF14", slice(0, 1)), ("New England", slice(1, None)))})

        # ------------------------------------------------------- relation to the forecast errors
        g = gains[gains.freq == freq].set_index(["series", "origin"])
        R = {a: np.array([[g.loc[(s, x), f"rmsse_{a}"] for x in labels] for s in names]) for a in ("A", "C", "Fa")}
        for i in INPUTS:
            for a in ("Fa", "C"):
                put(f"Correlation of the {target} strength ({i}) with the gain of {a} over A", f"correlation, {i}, {a}",
                    correlations(S[i, target], R["A"] - R[a]), 3)
        put(f"{target} strength and gain per series", "per series",
            {s: {**{f"strength, {i}": S[i, target][k].mean() for i in INPUTS}, "gain of Fa": (R["A"] - R["Fa"])[k].mean(),
                 "s.e.": se_over_origins((R["A"] - R["Fa"])[k:k + 1]), "gain of C": (R["A"] - R["C"])[k].mean(),
                 "Fa better": (R["Fa"] < R["A"])[k].mean()} for k, s in enumerate(names)})
        for i in INPUTS:
            x, D = S[i, target], R["A"] - R["Fa"]
            cut = np.quantile(x, [0, 0.25, 0.5, 0.75, 1])
            q = np.clip(np.searchsorted(cut, x, side="right") - 1, 0, 3)
            put(f"Gain of Fa by quarter of the strength, {i}", f"quarters, {i}",
                {f"{cut[k]:.5f} to {cut[k + 1]:.5f}": {"fits": str(int((q == k).sum())), "of which GEF14": str(int((q[0] == k).sum())), "mean gain": D[q == k].mean(),
                                                       "median gain": np.median(D[q == k]), "Fa better": (D[q == k] > 0).mean()} for k in range(4) if (q == k).any()}, 3)
            keep = {"never (A)": np.zeros_like(x, bool), "always (Fa)": np.ones_like(x, bool),
                    "above null 95%, spectrum": grid(lambda r: r[i]["spectrum"][target]["p"]) <= 0.05,
                    "above null 95%, weeks": grid(lambda r: r[i]["weeks"][target]["p"]) <= 0.05,
                    "F-test p < 0.05": grid(lambda r: r[i]["p F"][target]) < 0.05,
                    **{f"strength > {c:.5f}": x > c for c in np.quantile(x, np.arange(0.1, 0.95, 0.1))}}
            put(f"Rules on the strength, {i} (thresholds at the deciles; a description, not a choice)", f"rules, {i}",
                {k: {"included": m.mean(), "included, GEF14": m[0].mean(), "included, New England": m[1:].mean(), "mean RMSSE": np.where(m, R["Fa"], R["A"]).mean(),
                     "less always": np.where(m, 0, D).mean(), "s.e.": se_over_origins(np.where(m, 0, D)),
                     "mean gain where included": D[m].mean() if m.any() else np.nan, "mean gain where left out": D[~m].mean() if (~m).any() else np.nan} for k, m in keep.items()}, 3)
        for k, s in enumerate(names):
            for j, x in enumerate(labels):
                frames.append({"freq": freq, "series": s, "origin": x, **{f"{i} {b}": S[i, b][k, j] for i in INPUTS for b in blocks},
                               **{f"{i} {b} {what}": rec[s, x][i]["spectrum"][b][what] for i in INPUTS for b in blocks for what in ("95%", "p")},
                               **{f"gain {a}": (R["A"] - R[a])[k, j] for a in ("Fa", "C")}})
    checks = [((s, o["label"]), json.loads(path_of("stick", "hourly", s, o["label"], ".json").read_text()))
              for s in names for o in r1.used_origins(data, "hourly", s)[::5]]
    rows, kinds = {}, ("stick", "shtick, 3 harmonics", "shtick, all harmonics", "shtick with the year")
    short = lambda key: key.replace("seasonal168", "week").replace("seasonal24", "day")
    for i in ("raw", "onestep"):
        for s in names:
            r = [c[i] for (z, _), c in checks if z == s]
            rows[f"{i}, {s}"] = {f"{b}, {k}": float(np.mean([{short(q): v for q, v in c[k].items()}.get(b, 0.0) for c in r]))
                                 for b, kk in (("day:week", kinds), ("day:trend", kinds[:3])) for k in kk}
    d = pd.DataFrame(rows).T.rename_axis("")
    out["stick"] = d.to_dict("index")
    out["cost, seconds in parallel"] = {k: float(np.median([c[i][q] for _, c in checks for i in ("raw", "onestep")]))
                                        for k, q in (("stick (24, 168)", "seconds"), ("shtick (24, 168, 8766)", "seconds shtick with the year"))}
    text += ["## Cross-check with stick(), lags 24 and 168, hourly, three origins per series (adjusted strength)", ad.table(d, 4)]
    ad.RESULTS.joinpath("shtick_screening.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame(frames).to_csv(ad.RESULTS / "shtick_screening.csv", index=False, float_format="%.6g")
    path = ad.RESULTS / "shtick_screening.md"
    top = path.read_text().split(MARK)[0] if path.exists() else ""          # the text above the mark is by hand
    path.write_text(top + MARK + "\n\n" + "\n\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["levels", "screen", "stick", "evaluate"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = ad.read_data()
    if args.stage == "levels":
        run(level_one, "levels", ".npz", data, args.workers)
    elif args.stage == "screen":
        run(screen_one, "screen", ".json", data, args.workers)
    elif args.stage == "stick":
        run(stick_one, "stick", ".json", data, args.workers)
    else:
        evaluate(data)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="The following interactions leave")
    sys.exit(main())
