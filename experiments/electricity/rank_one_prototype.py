# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Prototype outside the package: TwistTS with one product A(year) P(day) in place of the forced
day-by-year cross terms of arm C (interaction_diagnostic.py). Exploration data only.

The specification below was fixed and committed before any forecast error of arm R or its variants.

    y_t = level_t + additive part (harmonics as now) + A(year_t) P(day_t)          (daily data: P(week_t))

P = D_t b: harmonics 1-4 of the day (daily data: 1-3 of the week), sines and centred cosines of the
warped clock, with weights of its own. A = Y_t a: harmonics 1-2 of the year in the same form, so A
has mean zero over a year. The orders are those of arm C. D_t' (b a') Y_t: the coefficient matrix
M = b a' has rank one, 8 + 4 - 1 = 11 free numbers (daily 6 + 4 - 1 = 9) against 32 (24) in arm C.

CLOCKS. R: an ordinary TwistTS fit with the yearly clock added and harmonics 1-2 of the year, no cross
    terms (arm C0 there), gives the additive terms and the warps and shifts of all clocks, then held.
    The warp of the year in these fits (read from the caches, before any error) is mild and only partly
    identified: k is 0.65-0.85 or its mirror image 1.2-1.6 in New England, and about 1 in GEF14,
    where its shift is then arbitrary; only the average yearly curve of two years informs it. It is
    held as fitted in R, and set to none (k = 1) in the variant Ra below.
LEVEL. Its smoother and alpha are those of the ordinary fit, but its VALUES cannot be kept. alpha is
    0.9999 in every hourly fit: the level is y less the waves of the fit one step before, so y less
    this level contains the fitted waves and next to nothing of an interaction. The package itself
    gets the coefficients of arm C from the regression of the one-step errors of y on those of the
    waves at the same alpha (ses_fit). R does the same: y, the additive waves and the products of the
    waves are passed through the one-step filter of the level at the alpha of the ordinary fit
    (start and drift projected out), the coefficients are estimated there, and the level is
    y less the new seasonal part, smoothed with that alpha. Variant L keeps the values as they are.
ESTIMATION. Minimise mean(e^2) + 1e-6 [sum_j v_j c_j^2 + sum_ij v_ij (b_i a_j)^2]; e: the filtered y less
    the filtered seasonal part; c: the additive weights; v: the mean square of the filtered columns per
    pair of sine and cosine, as the package has it for differences (layers.wave_power), so that the
    ridge (the package's default 1e-6) acts on what a term adds. The objective depends on a and b only
    through M, so their scale and sign cannot affect forecasts. Alternating least squares: given a,
    (c, b) is one ridge solve; given b, (c, a) is one. c is eliminated from both beforehand (Schur
    complement), which gives the same steps and needs the rows only once.
START. The first singular pair of the M of the unrestricted solve at the same held clocks (one linear
    solve; arm C is not used), and 10 random starts a ~ N(0, I). The lowest objective is
    taken; agreement of the starts is reported.
STOP. A sweep lowers the objective by less than 1e-12 of the objective without a product, or 5000 sweeps.
NORMALISATION, for reporting only: A has root mean square 1 over a year and is positive on average in
    July and August.

Variants, declared in advance; R is the primary arm:
  F   the unrestricted M (32 or 24 coefficients) at the clocks of R: separates the rank from holding
      the clocks. With held clocks this too is one linear solve.
  Ra  R on the fit of arm A (no yearly clock); the yearly clock of the product is not warped. Cheaper.
  Fa  F at the clocks of Ra.
  L   R with the values of the level kept, coefficients from y less the level (ridge as in the head).
Rank two is fitted in the same way at the clocks of R and Ra and judged by the training one-step MSE
only; no forecast error of it is computed. A failed fit gets the errors of arm A and is counted.

COMPARISON. Series, origins, scale, intervals: interaction_diagnostic.py. Hourly the 11 origins of arm C,
daily 50. A, C and TBATS from the caches. TIMING: CPU seconds with one thread each, all arms in one
pool in random order: A and the yearly fit at every origin, C refitted at the first and the sixth of
the 11 hourly origins (daily: at all); cost is compared on these common fits.

Usage: python rank_one_prototype.py check|fit|evaluate [--workers N]   (resumable, cached per fit)
"""
import argparse
import json
import multiprocessing
import sys
import time

import ar_diagnostic as ad            # first: it pins the numerical libraries to one thread
import interaction_diagnostic as idg
import numpy as np
import pandas as pd

from common import FREQS, HERE, scale, time_index, window

CACHE = HERE / "output" / "rank_one_prototype"
MARK = "<!-- tables below are written by rank_one_prototype.py evaluate -->"
RIDGE, STARTS, TOL, SWEEPS = 1e-6, 10, 1e-12, 5000
VARIANTS = ("R", "F", "Ra", "Fa", "L")
BASE = {"C0": ("R", "F"), "A": ("Ra", "Fa")}         # ordinary fit -> (rank one, unrestricted)


# ------------------------------------------------------------------------------- the product
def clock_waves(period, k, t0, orders, t):
    """Sines, then centred cosines, of one warped clock, by the package's own layer."""
    import torch
    from twist.layers import design
    from twist.ts import SeasonalNet
    net = SeasonalNet([period], [[n] for n in orders], warp="tan")
    net.set_t0([t0])
    with torch.no_grad():
        net.delta.fill_(float(np.log(k)))
        return design(net({"t": torch.tensor(t)}), cos_means=net.cos_means()).numpy()[:, 1:]


def base_waves(m, t):
    """The additive columns of a fitted TwistTS: sines, then centred cosines, of its terms."""
    import torch
    from twist.layers import design
    return design(torch.tensor(m.phases(t)), cos_means=m.net_.cos_means().detach()).numpy()[:, 1:]


def products(D, Y):
    """All products of the columns, in the order of M.ravel(), M: columns of D x columns of Y."""
    return (D[:, :, None] * Y[:, None, :]).reshape(len(D), -1)


def one_step(alpha, Z):
    """One-step errors of the columns of Z at alpha, the start of the level and its drift projected out."""
    from twist.level import _ses_parts
    P, g = _ses_parts(alpha, np.column_stack([np.arange(len(Z)), Z]))
    E = np.column_stack([np.arange(len(Z)), Z]) - P
    Q = np.linalg.qr(np.column_stack([g, E[:, 0]]))[0]
    E = E[:, 1:]
    return E - Q @ (Q.T @ E)


class Problem:
    """The quadratic objective in M after the additive weights c are eliminated. E: y, the K sines and K
    cosines of the additive part, the products; power: weigh the ridge by the size of the columns."""

    def __init__(self, E, K, shape, power=True):
        self.shape, n, x = shape, len(E), slice(1, 1 + 2 * K)
        G = E.T @ E / n
        size = np.diag(G)
        if power:
            v = size[1:1 + K] + size[1 + K:1 + 2 * K]
            I, J = shape[0] // 2, shape[1] // 2
            w = size[1 + 2 * K:].reshape(2, I, 2, J).sum((0, 2)) / 2           # per pair of harmonics
            v, w = np.tile(v, 2), np.tile(w, (2, 2)).ravel()
        else:
            v, w = np.ones(2 * K), np.ones(shape[0] * shape[1])
        m = slice(1 + 2 * K, None)
        A = G[x, x] + RIDGE * np.diag(v)
        self.cy, self.cM = np.linalg.solve(A, G[x, 0]), np.linalg.solve(A, G[x, m])
        self.Q = G[m, m] - G[m, x] @ self.cM + RIDGE * np.diag(w)
        self.q, self.f0 = G[m, 0] - G[m, x] @ self.cy, G[0, 0] - G[0, x] @ self.cy
        self.G = G

    def objective(self, M):
        z = M.ravel()
        return float(self.f0 - 2 * self.q @ z + z @ self.Q @ z)

    def additive(self, M):
        return self.cy - self.cM @ M.ravel()

    def mse(self, M):
        """Training mean squared one-step error, without the penalty."""
        z = np.r_[1.0, -self.additive(M), -M.ravel()]
        return float(z @ self.G @ z)

    def full(self):
        return np.linalg.solve(self.Q, self.q).reshape(self.shape)

    def alternate(self, a):
        """From a (columns of Y x rank): (M, objective, sweeps, converged)."""
        I, J = self.shape
        r, old = a.shape[1], np.inf
        for sweep in range(1, SWEEPS + 1):
            a = np.linalg.qr(a)[0]                              # the scale is free: keep it at one
            T = np.kron(np.eye(I), a)                           # M.ravel() = T b.ravel()
            b = np.linalg.solve(T.T @ self.Q @ T, T.T @ self.q).reshape(I, r)
            b = np.linalg.qr(b)[0]
            T = np.kron(b, np.eye(J))                           # M.ravel() = T a'.ravel()
            a = np.linalg.solve(T.T @ self.Q @ T, T.T @ self.q).reshape(r, J).T
            M = b @ a.T
            new = self.objective(M)
            if old - new < TOL * self.f0:
                return M, new, sweep, True
            old = new
        return M, new, sweep, False

    def low_rank(self, r):
        """The best of the start from the unrestricted solve and the random starts, with its record."""
        rng = np.random.default_rng(1)
        starts = [np.linalg.svd(self.full())[2][:r].T] + [rng.standard_normal((self.shape[1], r)) for _ in range(STARTS)]
        runs = [self.alternate(a) for a in starts]
        f = np.array([x[1] for x in runs])
        best = int(np.argmin(f))
        gain = self.f0 - f[best]
        far = [float(np.abs(x[0] - runs[best][0]).max() / np.abs(runs[best][0]).max()) for x in runs]
        return runs[best][0], {"sweeps": [x[2] for x in runs], "converged": [x[3] for x in runs], "best start": best,
                               "loss of gain": ((f - f[best]) / gain).tolist(), "distance of M": far}


def forecast(alpha, t, y, ahead, W, W_ahead, coef):
    """Level of y less the seasonal part W coef at the given alpha, extended, plus the seasonal part."""
    from twist.level import extend, ses_smoother
    level, rest = ses_smoother(t, alpha, "theta"), y - W @ coef
    return extend(ahead, t, level(rest), float(level.slope(rest))) + W_ahead @ coef


def prototype(m, freq, t, y, ahead):
    """Everything estimated on one ordinary fit m: forecasts and records per variant."""
    p, year = m.get_params(), len(FREQS[freq]["periods"])
    own = len(p["m"]) > year                                # the fit has a yearly clock
    clocks = [(p["m"][0], p["k"][0], p["t0"][0], idg.SHORT[freq]),
              (idg.YEAR[freq], *((p["k"][year], p["t0"][year]) if own else (1.0, 0.0)), idg.YEARLY)]
    def columns(u):
        D, Y = (clock_waves(*c, u) for c in clocks)
        return np.column_stack([base_waves(m, u), products(D, Y)])
    tic = time.process_time()
    W, Wa = columns(t), columns(ahead)
    alpha, K, shape = float(m.level_["alpha"]), len(p["N"]), (2 * len(idg.SHORT[freq]), 2 * len(idg.YEARLY))
    names = BASE["C0" if own else "A"]
    prob = Problem(one_step(alpha, np.column_stack([y, W])), K, shape)
    M1, rec1 = prob.low_rank(1)
    fc = forecast(alpha, t, y, ahead, W, Wa, np.r_[prob.additive(M1), M1.ravel()])
    cpu = time.process_time() - tic
    MF, (M2, rec2), M0 = prob.full(), prob.low_rank(2), np.zeros(shape)
    base = {"clocks": [[float(v) for v in c[:3]] for c in clocks], "alpha": alpha, "terms": K,
            "mse by rank": [prob.mse(M) for M in (M0, M1, M2, MF)], "n": len(t),
            "own c": p["a"].tolist() + p["e"].tolist(),
            "repeat": float(np.abs(forecast(alpha, t, y, ahead, W, Wa, np.r_[prob.additive(M0), M0.ravel()]) - m.predict(ahead)).max() / scale(y))}
    out = {names[0]: {"fc": fc.tolist(), "M": M1.tolist(), "c": prob.additive(M1).tolist(), "cpu product": cpu, **base, **rec1,
                      "rank two": rec2},
           names[1]: {"fc": forecast(alpha, t, y, ahead, W, Wa, np.r_[prob.additive(MF), MF.ravel()]).tolist(), "M": MF.tolist(), **base}}
    if own:                                                 # variant L: the values of the level as they are
        from twist.level import extend
        v = m.level_
        E = np.column_stack([y - np.interp(t, v["t"], v["values"]), W])
        mean = E.mean(0)
        lit = Problem(E - mean, K, shape, power=False)
        ML, recL = lit.low_rank(1)
        coef = np.r_[lit.additive(ML), ML.ravel()]
        out["L"] = {"fc": (extend(ahead, v["t"], v["values"], v["slope"]) + mean[0] + (Wa - mean[1:]) @ coef).tolist(), "M": ML.tolist(), **base, **recL}
    return out


# ------------------------------------------------------------------------------- computing
def used_origins(data, freq, s):
    """The origins of the main tables of interaction_diagnostic.py: 11 hourly, 50 daily."""
    o = idg.origins(data, freq, s)
    return o[::2] if freq == "hourly" else o


def fit_path(freq, arm, s, label):
    return CACHE / freq / arm / f"{s}_{label}.json"


def fit_one(job):
    freq, arm, s, o, times, y = job
    import torch
    torch.set_num_threads(1)
    t, out = time_index(times, freq), {}
    ahead = t[-1] + np.arange(1, o["H"] + 1)
    tic = time.process_time()
    try:
        m = idg.model(freq, arm).fit(t, y)
        fc = m.predict(ahead)
        out["cpu"] = time.process_time() - tic
        cache = np.load(ad.fit_path(freq, s, o["label"]))["fc"] if arm == "A" else None
        if arm != "A" and (path := idg.fit_path(freq, arm, s, o["label"])).exists():
            cache = json.loads(path.read_text()).get("fc")
        out["differs from the cache"] = None if cache is None else float(np.abs(fc - cache).max() / scale(y))
        if arm in BASE:
            out.update(prototype(m, freq, t, y, ahead))
    except Exception as error:                              # a failure is a result: recorded and reported
        out["failed"] = repr(error)
    path = fit_path(freq, arm, s, o["label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(path)


def run_fits(data, workers):
    jobs = []
    for freq in FREQS:
        for s in ad.included(data):
            for i, o in enumerate(used_origins(data, freq, s)):
                for arm in ("A", "C0", "C"):
                    if (arm != "C" or freq == "daily" or i in (0, 5)) and not fit_path(freq, arm, s, o["label"]).exists():
                        jobs.append((freq, arm, s, o, *window(*data[freq][s], freq, o["origin"])))
    jobs = [jobs[i] for i in np.random.default_rng(1).permutation(len(jobs))]
    print(f"{len(jobs)} fits, {workers} workers", flush=True)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            if i % 100 == 0:
                print(i, flush=True)
    (CACHE / "fit.done").write_text("done\n")


# ------------------------------------------------------------------------------- checks without any forecast error
def check(data):
    """No actual value after an origin is used. (1) Alternating least squares recovers a known product.
    (2) With all terms of arm C at its cached clocks, the pipeline repeats the cached forecasts of C."""
    import torch
    from twist import TwistTS
    from twist.level import ses_smoother
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    X, D, Y = rng.standard_normal((4000, 4)), rng.standard_normal((4000, 8)), rng.standard_normal((4000, 4))
    M = np.outer(rng.standard_normal(8), rng.standard_normal(4))
    E = np.column_stack([X @ [1, 2, 3, 4] + products(D, Y) @ M.ravel(), X, products(D, Y)])
    prob = Problem(E, 2, (8, 4))
    est, rec = prob.low_rank(1)
    print("known product recovered to", np.abs(est - M).max(), "sweeps", rec["sweeps"])
    for freq in FREQS:
        for s in ("GEF14", "CT", "VT"):
            o = used_origins(data, freq, s)[0]
            times, y = window(*data[freq][s], freq, o["origin"])
            t = time_index(times, freq)
            ahead, r = t[-1] + np.arange(1, o["H"] + 1), json.loads(idg.fit_path(freq, "C", s, o["label"]).read_text())
            values = {**{k: np.array(r[k]) for k in ("m", "k", "t0", "N", "a", "e")}, "c0": 0.0, "warp": "tan"}
            m = TwistTS(periods=r["m"], harmonics=1).set_params(values)
            W, Wa, K = base_waves(m, t), base_waves(m, ahead), len(r["N"])
            E = one_step(r["alpha"], np.column_stack([y, W, np.zeros((len(t), 4))]))
            c = np.linalg.lstsq(E[:, 1:1 + 2 * K], E[:, 0], rcond=None)[0]
            v = np.tile((E[:, 1:1 + 2 * K] ** 2).mean(0).reshape(2, K).sum(0), 2)
            G = E[:, 1:1 + 2 * K].T @ E[:, 1:1 + 2 * K] / len(t)
            cr = np.linalg.solve(G + RIDGE * np.diag(v), E[:, 1:1 + 2 * K].T @ E[:, 0] / len(t))
            for name, coef in (("no ridge", c), ("ridge", cr), ("cached coefficients", np.r_[r["a"], r["e"]])):
                fc = forecast(r["alpha"], t, y, ahead, W, Wa, coef)
                print(freq, s, name, "largest difference from the cached forecasts of C over the RMSSE scale:",
                      f"{np.abs(fc - r['fc']).max() / scale(y):.2g}")


# ------------------------------------------------------------------------------- report
METHODS = ("A", "C", "R", "TBATS", "Ra", "F", "Fa", "L")
PAIRS = (("R", "C"), ("R", "TBATS"), ("R", "A"), ("Ra", "C"), ("Ra", "R"), ("Ra", "TBATS"), ("F", "C"), ("R", "F"),
         ("Fa", "C"), ("Ra", "Fa"), ("L", "A"))


def errors(data, freq):
    """Errors over the RMSSE scale, series x origin x step, at the common origins; seasons; labels; records; failures."""
    e, season, failed = idg.errors(data, freq, idg.read_fits(data, freq))
    names, all_labels = ad.included(data), [o["label"] for o in idg.origins(data, freq, ad.included(data)[0])]
    labels = [o["label"] for o in used_origins(data, freq, names[0])]
    on = [all_labels.index(x) for x in labels]
    e = {m: e[m][:, on] for m in ("A", "C", "TBATS")}
    assert all(np.isfinite(v).all() for v in e.values())
    recs = {}
    for arm in ("A", "C0", "C"):
        for s in names:
            for x in labels:
                if (path := fit_path(freq, arm, s, x)).exists():
                    recs[arm, s, x] = json.loads(path.read_text())
    failed = [("cached C", *f) for f in failed if f[0] == "C"] + [(*k, r["failed"]) for k, r in recs.items() if "failed" in r]
    for v in VARIANTS:
        arm, e[v] = "A" if v in BASE["A"] else "C0", e["A"].copy()
        for i, s in enumerate(names):
            times, y = data[freq][s]
            for j, o in enumerate(used_origins(data, freq, s)):
                r = recs[arm, s, o["label"]]
                if "failed" not in r and np.isfinite(r[v]["fc"]).all():
                    n = o["origin"]
                    e[v][i, j] = (y[n:n + o["H"]] - r[v]["fc"]) / scale(window(times, y, freq, n)[1])
    return {m: e[m] for m in METHODS}, season[on], labels, recs, failed


def paired(e):
    r, out = {m: idg.rmsse(v).mean(0) for m, v in e.items()}, {}
    for a, b in PAIRS:
        d = r[a] - r[b]
        out[f"{a} less {b}"] = {"mean": float(d.mean()), "s.e.": float(d.std(ddof=1) / np.sqrt(len(d))),
                                "share of fits better": float((idg.rmsse(e[a]) < idg.rmsse(e[b])).mean()),
                                "worst single fit": float((idg.rmsse(e[a]) - idg.rmsse(e[b])).max())}
    return pd.DataFrame(out).T.rename_axis("")


def curves(rec, freq):
    """(A over the days of a year, P over the 24 hours or 7 days), normalised as in the docstring."""
    day, year = rec["clocks"]
    n, u = (24 if freq == "hourly" else 7), np.linspace(0, idg.YEAR[freq], 366)[:-1]
    P0, A0 = clock_waves(*day, idg.SHORT[freq], np.arange(float(n))), clock_waves(*year, idg.YEARLY, u)
    b, d, a = np.linalg.svd(np.array(rec["M"]))
    A, P = A0 @ a[0], P0 @ b[:, 0] * d[0]
    size = np.sqrt((A ** 2).mean()) * (1 if A[182:244].mean() > 0 else -1)
    return A / size, P * size


def like_c(rec, c, freq):
    """The product of a variant against the first component of the interaction of the cached arm C, as curves:
    cosines between the yearly and between the daily curves, and size of the product over that of the component."""
    n, u = (24 if freq == "hourly" else 7), np.linspace(0, idg.YEAR[freq], 366)[:-1]
    A, P = curves(rec, freq)
    S = idg.waves_of(c, len(FREQS[freq]["periods"]), idg.YEARLY, u) @ idg.coefficient_matrix(c, freq).T @ idg.waves_of(c, 0, idg.SHORT[freq], np.arange(n)).T
    S = S - S.mean(0) - S.mean(1, keepdims=True) + S.mean()
    U, d, V = np.linalg.svd(S, full_matrices=False)
    A, P = A - A.mean(), P - P.mean()
    size = np.linalg.norm(A) * np.linalg.norm(P)
    return {"yearly curve": float(abs(A @ U[:, 0]) / np.linalg.norm(A)), "daily curve": float(abs(P @ V[0]) / np.linalg.norm(P)),
            "surface": float((A @ U[:, 0]) * (P @ V[0]) / size), "size ratio": float(size / d[0])}


def fit_row(r, v, freq, c):
    """Convergence, rank and likeness of one fit."""
    x = r[v]
    m0, m1, m2, m4 = x["mse by rank"]
    n, I, J = x["n"], *np.array(x["M"]).shape
    bic = [n * np.log(q) + k * np.log(n) for q, k in zip((m0, m1, m2, m4), (0, I + J - 1, 2 * (I + J - 2), I * J))]
    return {"not converged": 1 - np.mean(x["converged"]), "sweeps, first start": x["sweeps"][0], "sweeps, most": max(x["sweeps"]),
            "starts at the best objective": np.mean(np.array(x["loss of gain"]) < 1e-6), "first start is not the best": x["loss of gain"][0] > 1e-6,
            "largest distance of M": max(d for d, g in zip(x["distance of M"], x["loss of gain"]) if g < 1e-6),
            "MSE, rank 1 / rank 0": m1 / m0, "gain of rank 1 / full": (m0 - m1) / (m0 - m4), "gain of rank 2 / full": (m0 - m2) / (m0 - m4),
            "BIC prefers rank 2 to 1": bic[2] < bic[1], "BIC prefers full to 2": bic[3] < bic[2],
            "rank 2: starts at the best": np.mean(np.array(x["rank two"]["loss of gain"]) < 1e-6), "rank 0 repeats the package to": x["repeat"], **like_c(x, c, freq)}


def evaluate(data):
    names, out, text, frames = ad.included(data), {}, [], []
    for freq in FREQS:
        e, season, labels, recs, failed = errors(data, freq)
        S, O, H = e["A"].shape
        cached = idg.read_fits(data, freq)
        res = out[freq] = {"series": S, "origins": labels, "failed": failed,
                           "largest difference of a refit from the cache": {a: max(r.get("differs from the cache") or 0.0 for (b, *_), r in recs.items() if b == a) for a in ("A", "C0", "C")}}
        text.append(f"## {freq.capitalize()} data, {H} {'hours' if freq == 'hourly' else 'days'} ahead: {S} series x {O} origins")

        def put(title, key, d, digits=3):
            res[key] = d.to_dict("index")
            text.extend([f"### {title}", ad.table(d.astype({c: float for c in d.columns if d[c].dtype != object}), digits)])
        parts = {"all steps": list(range(H)), **({"hours 13-19": idg.AFTERNOON[freq]} if freq == "hourly" else {})}
        groups = {"all series": slice(None), "GEF14": slice(0, 1), "New England (10)": slice(1, None)}
        for part, steps in parts.items():
            for group, i in groups.items():
                sub = {m: v[i][:, :, steps] for m, v in e.items()}
                put(f"{part}, {group} ({sub['A'].shape[0] * O} series x origins)", f"{part}, {group}", idg.compare(sub))
                put(f"Paired differences of the RMSSE, {part}, {group}", f"pairs, {part}, {group}", paired(sub))
            put(f"Mean RMSSE per series, {part}", f"per series, {part}", pd.DataFrame({m: idg.rmsse(v[:, :, steps]).mean(1) for m, v in e.items()}, index=pd.Index(names, name="")))
        q = {m: (v ** 2) for m, v in e.items()}
        put("MSE by season (origins)", "season", pd.DataFrame({m: {f"{k} ({(season == k).sum()})": float(v[:, season == k].mean()) for k in ("winter", "spring", "summer", "autumn")} for m, v in q.items()}).T.rename_axis(""))
        width = 6 if freq == "hourly" else 1
        put("Scaled RMSE by step", "steps", pd.DataFrame({m: {f"{i + 1}-{i + width}" if width > 1 else str(i + 1): float(np.sqrt(v[:, :, i:i + width].mean())) for i in range(0, H, width)} for m, v in q.items()}).rename_axis("steps"))
        # cost on the fits that all arms share
        both = [(s, x) for s in names for x in labels if all((a, s, x) in recs and "failed" not in recs[a, s, x] for a in ("A", "C0", "C"))]
        A, B, C = ([recs[a, *k] for k in both] for a in ("A", "C0", "C"))
        cpu = {"A": [r["cpu"] for r in A], "C": [r["cpu"] for r in C], "R": [r["cpu"] + r["R"]["cpu product"] for r in B],
               "Ra": [r["cpu"] + r["Ra"]["cpu product"] for r in A], "product step of R alone": [r["R"]["cpu product"] for r in B]}
        put(f"CPU seconds per fit, one thread, the {len(both)} fits that all arms share", "cpu", pd.DataFrame(
            {k: {"mean": np.mean(v), "median": np.median(v), "max": np.max(v), "median ratio to A": np.median(np.array(v) / cpu["A"]), "median ratio to C": np.median(np.array(v) / cpu["C"])} for k, v in cpu.items()}).T.rename_axis(""))
        # numbers of parameters: head weights and two warp parameters per clock (constant and level apart)
        I, J, nc = 2 * len(idg.SHORT[freq]), 2 * len(idg.YEARLY), len(FREQS[freq]["periods"])
        KA, KB, KC = (
            np.mean([r["Ra"]["terms"] for (a, *_), r in recs.items() if a == "A" and "failed" not in r]),
            np.mean([r["R"]["terms"] for (a, *_), r in recs.items() if a == "C0" and "failed" not in r]),
            np.mean([len(cached["C", s, x]["N"]) for s in names for x in labels]))
        put("Mean number of parameters: weights and warps (the level apart)", "parameters", pd.DataFrame(
            {"A": {"weights": 2 * KA, "of these, interaction with the year": 0, "warps": 2 * nc}, "C": {"weights": 2 * KC, "of these, interaction with the year": I * J, "warps": 2 * nc + 2},
             "R": {"weights": 2 * KB + I + J - 1, "of these, interaction with the year": I + J - 1, "warps": 2 * nc + 2},
             "Ra": {"weights": 2 * KA + I + J - 1, "of these, interaction with the year": I + J - 1, "warps": 2 * nc}}).T.rename_axis("").assign(total=lambda d: d["weights"] + d["warps"]), 1)
        for v, arm in (("R", "C0"), ("Ra", "A")):
            g = pd.DataFrame([{"series": s, **fit_row(recs[arm, s, x], v, freq, cached["C", s, x])} for s in names for x in labels if "failed" not in recs[arm, s, x]])
            g = g.astype({c: float for c in g.columns if c != "series"})
            med = g.groupby("series").median().loc[names].rename_axis("")
            put(f"{v}: convergence, rank and likeness to the first component of arm C, medians per series", f"fits per series, {v}", med)
            h = g.drop(columns="series")
            put(f"{v}: the same over all fits", f"fits, {v}", pd.DataFrame({"mean": h.mean(), "10%": h.quantile(0.1), "median": h.median(), "90%": h.quantile(0.9), "min": h.min(), "max": h.max()}).rename_axis(""), 6)
        res["size of the product, L over R (median, max)"] = [float(f([np.linalg.norm(r["L"]["M"]) / np.linalg.norm(r["R"]["M"]) for (a, *_), r in recs.items() if a == "C0" and "failed" not in r])) for f in (np.median, np.max)]
        k = np.array([r["R"]["clocks"][1][1] for (a, *_), r in recs.items() if a == "C0" and "failed" not in r])
        res["warp k of the year, max(k, 1/k): quartiles"] = np.quantile(np.maximum(k, 1 / k), [0, 0.25, 0.5, 0.75, 1]).tolist()
        for i, s in enumerate(names):
            for j, x in enumerate(labels):
                row = {"freq": freq, "series": s, "origin": x, "season": season[j], **{f"rmsse_{m}": float(idg.rmsse(v[i, j])) for m, v in e.items()}}
                if freq == "hourly":
                    row.update({f"rmsse_13_19_{m}": float(idg.rmsse(v[i, j, idg.AFTERNOON[freq]])) for m, v in e.items()})
                frames.append({**row, **{f"cpu_{a}": recs[a, s, x]["cpu"] for a in ("A", "C0", "C") if (a, s, x) in recs and "cpu" in recs[a, s, x]}})
    ad.RESULTS.joinpath("rank_one_prototype.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame(frames).to_csv(ad.RESULTS / "rank_one_prototype.csv", index=False, float_format="%.6g")
    path = ad.RESULTS / "rank_one_prototype.md"
    top = path.read_text().split(MARK)[0] if path.exists() else ""          # the text above the mark is by hand
    path.write_text(top + MARK + "\n\n" + "\n\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "fit", "evaluate"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    data = ad.read_data()
    if args.stage == "check":
        check(data)
    elif args.stage == "fit":
        run_fits(data, args.workers)
    else:
        evaluate(data)


if __name__ == "__main__":
    sys.exit(main())
