# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Can TwistTS choose its harmonics and cross terms?

Search: start with one harmonic per clock; add the term that lowers the in-sample MSE most at the
current warps; train the warps again from where they are; repeat. Candidates: harmonics of a clock
up to two above its highest one and below half its observations per cycle, and cross terms of two
clocks with multipliers 1 and 2. The level (lowess) is held fixed in the search.
  rolling  the number of terms with the lowest MSE over 4 rolling origins, which forecast one
           longest cycle each and train on at least two; the search stops after 4 additions
           without an improvement. Then a search on the whole sample up to that number.
  limit    one search on the whole sample, while the MSE falls by more than 2 log(n / 0.1) / n
  1, 2, 3, 6  harmonics per clock, no cross terms
  auto     harmonics="auto" of the package (from 0.14.0, the default from 0.15.0): as rolling, with a faster search that is
           done both with the warps trained as it goes and without warps, see twist/search.py
The structure found is fitted as usual, with lowess and restarts.
Fixed in advance. "rolling" passes if its holdout RMSE relative to the best fixed number on each
series (with hindsight) is at most 1.05 in geometric mean and 1.10 on each series, and it beats 3
harmonics on average. "limit" is used instead if, relative to "rolling", it is at most 1.01 in
geometric mean and 1.05 on each. "auto": relative to "rolling" at most 1.01 and 1.05, and the limits
of "rolling" against the fixed numbers. "auto" was developed after the first run, so it is also
compared with the fixed numbers on 20 new draws of each simulated series ("fresh").

Since 0.26.0 the fits of every arm use the default smoother of TwistTS ("theta"), not lowess; the
search of "rolling" and "limit" still holds a lowess level fixed.

Usage:  nice -n 19 python verification/harmonics.py run WORKERS | summary | all WORKERS   (run resumes)
        nice -n 19 python verification/harmonics.py confirm WORKERS [--master-seed S] [--reuse FILE]
The confirmatory mode fits 1, 2, 3, 6 harmonics and "auto" on 20 draws of each of the eight simulated
series (not taylor) and reports the regret (verification/regret.py) of auto, 3 harmonics and the best
fixed count of each design in hindsight (the one of 1, 2, 3, 6 with the lowest mean holdout RMSE over
the design's draws), each design a cell, the loss the holdout RMSE in sds of y. Without
--master-seed the draws are the "fresh" ones (10 to 29); with it, draws 0 to 19 seeded by
SeedSequence([S, draw, *map(ord, case)]). --reuse FILE copies the results of a harmonics.json made on
the same draws instead of refitting them.
Under `claimset lab run` (CLAIMSET_RUN_DIR set) the results file goes to that fresh folder instead
of verification/results/, and "all" writes the headline numbers to $CLAIMSET_RESULTS.
"""
import itertools
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import network_size as N  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from twist import TwistTS  # noqa: E402
from twist.level import smooth, stl_window  # noqa: E402

FILE = os.path.join(os.environ.get("CLAIMSET_RUN_DIR") or os.path.join(HERE, "results"), "harmonics.json")
FIXED = ["1", "2", "3", "6"]
FIRST = FIXED + ["rolling", "limit"]
ARMS = FIRST + ["auto"]
FRESH = range(10, 30)
MASTER = None       # master seed of the confirmatory mode; None: the original draws
CASES = {"plain": 10, "warped": 10, "sharp": 10, "cross": 10, "warped-ar": 10, "sharp-ar": 10,
         "warped-walk": 10, "monthly": 10, "taylor": 5}
MOST, PATIENCE, ORIGINS = 20, 4, 4
D1, D2, W1 = [[0, 1]], [[0, 2]], [[1, 1]]
TRUE = {"plain": [D1, W1], "warped": [D1, D2, W1], "monthly": [D1, D2], "cross": [D1, D2, W1, [[0, 1], [1, 1]], [[0, 2], [1, -1]]],
        "sharp": [D1, D2, [[0, 3]], [[0, 4]], [[0, 5]], W1, [[1, 2]]]}


def data(case, o):
    """Training y, holdout y, periods."""
    if case == "taylor":
        X, y, h = N.data("time-y")
        n, a = len(y) - 5 * h, o * h
        return y[a:a + n], y[a + n:a + n + h], (48, 336)
    rng = np.random.default_rng(np.random.SeedSequence([o, *map(ord, case)] if MASTER is None
                                                         else [MASTER, o, *map(ord, case)]))
    if case == "monthly":
        n, h = 120, 12
        t = np.arange(float(n + h))
        g = 2 * np.pi * (((t + 3) % 12) / 12) ** 1.5
        y = np.sin(g) + 0.5 * np.cos(2 * g) + 0.1 * np.cumsum(rng.normal(size=n + h)) + 0.3 * rng.normal(size=n + h)
        return y[:n], y[n:], (12,)
    n, h = 1000, 168
    t = np.arange(float(n + h))
    name, _, noise = case.partition("-")
    d = 1.8 if name == "warped" else 1.0
    day, week = 2 * np.pi * (((t + 5) % 24) / 24) ** d, 2 * np.pi * ((t + 30) % 168) / 168
    y = np.sin(day) + 0.5 * np.sin(week)
    if name != "plain":
        y = y + 0.5 * np.cos(2 * day)
    if name == "sharp":
        y = y + 0.4 * np.sin(3 * day) + 0.3 * np.cos(4 * day) + 0.3 * np.sin(5 * day) + 0.4 * np.cos(2 * week)
    if name == "cross":
        y = y + 0.5 * np.sin(day + week) + 0.3 * np.cos(2 * day - week)
    e = rng.normal(size=n + h)
    if noise == "ar":
        for i in range(1, n + h):
            e[i] = 0.8 * e[i - 1] + 0.6 * e[i]
    y = y + 0.5 * e
    if noise == "walk":
        y = y + 0.1 * np.cumsum(rng.normal(size=n + h))
    return y[:n], y[n:], (24, 168)


def split(terms, C):
    """Arguments harmonics and cross_terms from a list of terms {clock: multiplier}."""
    return ([[k[c] for k in terms if list(k) == [c]] for c in range(C)], [k for k in terms if len(k) > 1])


class Search:
    """One path of growing models on (t, y)."""

    def __init__(self, t, y, periods, start=None):
        self.t, self.y, self.periods = t, y, list(map(float, periods))
        self.span = stl_window(max(periods), len(t))
        self.rest = y - np.interp(t, *smooth("lowess", t, y, self.span))
        self.terms = [{c: 1} for c in range(len(periods))]
        self.fit(start)

    def fit(self, start):
        h, x = split(self.terms, len(self.periods))
        kw = dict(n_restarts=10) if start is None else dict(n_restarts=1, n_steps=0, screen_steps=None)
        self.m = TwistTS(periods=self.periods, warp="power", harmonics=h, cross_terms=x, smoother=None, **kw)
        if start is not None:       # the multipliers of the new model, the warps of the last one
            start = dict(start, N=np.array(self.m.multipliers))
        self.m.fit(self.t, self.rest, start=start)
        self.mse = self.m.diagnostics_["mse"]

    def candidates(self):
        C = len(self.periods)
        for c, m in enumerate(self.periods):
            have = {k[c] for k in self.terms if list(k) == [c]}
            yield from ({c: n} for n in range(1, max(have) + 3) if n not in have and 2 * n < m)
        for i, j in itertools.combinations(range(C), 2):
            for a, b in itertools.product((1, 2), (1, -1, 2, -2)):
                if {i: a, j: b} not in self.terms:
                    yield {i: a, j: b}

    def grow(self):
        """Adds the best term. False if there is none."""
        clocks, g = self.m.hidden_values()
        X = np.column_stack([np.ones(len(g)), np.sin(g), np.cos(g)])
        Q = np.linalg.qr(X)[0]
        r = self.rest - Q @ (Q.T @ self.rest)
        best = (0.0, None)
        for k in self.candidates():
            f = 2 * np.pi * sum(n * clocks[:, c] for c, n in k.items())
            Z = np.column_stack([np.sin(f), np.cos(f)])
            Z = Z - Q @ (Q.T @ Z)
            U, s, _ = np.linalg.svd(Z, full_matrices=False)
            U = U[:, s > 1e-3 * math.sqrt(len(Z))]           # not what is in the model already
            best = max(best, (float(np.sum((U.T @ r) ** 2)), k), key=lambda b: b[0])
        if best[1] is None:
            return False
        self.gain = best[0]                      # of the sum of squares, at the old warps
        self.terms = self.terms + [best[1]]
        self.fit(self.m.get_params())
        return True

    def forecast(self, t):
        """As level="lowess" does: smooth y less the network, solve the head again."""
        times, level = smooth("lowess", self.t, self.y - self.m.predict(self.t), self.span)
        self.m.refit_head(self.t, self.y - np.interp(self.t, times, level))
        out = level[-1] + self.m.predict(t)
        self.m.refit_head(self.t, self.rest)
        return out


def rolling(t, y, periods):
    n, m = len(y), int(math.ceil(max(periods)))
    step = min(m, (n - 3 * m) // (ORIGINS - 1))
    ends = [n - m - k * step for k in range(ORIGINS)]
    paths = [Search(t[:e], y[:e], periods) for e in ends]
    errors = []
    while True:
        errors.append(np.mean([np.mean((p.forecast(t[e:e + m]) - y[e:e + m]) ** 2) for p, e in zip(paths, ends)]))
        if len(errors) - 1 - int(np.argmin(errors)) >= PATIENCE or len(errors) > MOST:
            break
        if not all([p.grow() for p in paths]):
            break
    whole = Search(t, y, periods)
    for _ in range(int(np.argmin(errors))):
        whole.grow()
    return whole.terms


def limit(t, y, periods):
    s, n = Search(t, y, periods), len(y)
    for _ in range(MOST):
        mse, terms = s.mse, s.terms
        if not s.grow():
            break
        if s.mse > mse * (1 - 2 * math.log(n / 0.1) / n):
            return terms
    return s.terms


def job(spec):
    torch.set_num_threads(1)
    case, o, arm = spec
    y, yh, periods = data(case, o)
    t = np.arange(float(len(y)))
    tic = time.time()
    if arm == "auto":
        m = TwistTS(periods=periods, warp="power", harmonics="auto").fit(t, y)
        return result(spec, y, yh, m, time.time() - tic, 0.0)
    if arm in FIXED:
        terms = [{c: k} for c, m in enumerate(periods) for k in range(1, int(arm) + 1) if 2 * k <= m]
    else:
        terms = {"rolling": rolling, "limit": limit}[arm](t, y, periods)
    search = time.time() - tic
    h, x = split(terms, len(periods))
    m = TwistTS(periods=periods, warp="power", harmonics=h, cross_terms=x, n_restarts=10).fit(t, y)
    return result(spec, y, yh, m, search, time.time() - tic - search)


def result(spec, y, yh, m, search, fit):
    case, o, arm = spec
    e = (m.predict(np.arange(len(y), len(y) + len(yh))) - yh) / np.std(y)
    return {"case": case, "o": o, "arm": arm, "holdout": float(np.sqrt(np.mean(e ** 2))), "search": search,
            "fit": fit, "terms": [[[c, n] for c, n in k.items()] for k in m.term_labels],
            "d": m.report()["exponents"].tolist()}


def all_jobs():
    return ([(c, o, a) for c, k in CASES.items() for o in range(k) for a in ARMS]
            + [(c, o, a) for c in CASES if c != "taylor" for o in FRESH for a in FIXED + ["auto"]])


def set_master(master):
    """Sets the master seed in a worker (the workers are started by forkserver and do not inherit it)."""
    global MASTER
    MASTER = master


def confirm_jobs():
    draws = FRESH if MASTER is None else range(20)
    return [(c, o, a) for c in CASES if c != "taylor" for o in draws for a in FIXED + ["auto"]]


def run(workers, jobs=all_jobs):
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["o"], q["arm"]) for q in res}
    with Pool(workers, initializer=set_master, initargs=(MASTER,)) as pool:
        for x in pool.imap_unordered(job, [j for j in jobs() if j not in done], chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary():
    q = {(r["case"], r["o"], r["arm"]): r for r in json.load(open(FILE))}
    print("holdout RMSE in sds of y, geometric mean\n| series | " + " | ".join(FIRST)
          + " | rolling to best fixed | limit to rolling | terms: rolling | limit | search, s: rolling | limit | fit, s |\n" + "|---" * (8 + len(FIRST)) + "|")
    best, third, lim = [], [], []
    for c, k in CASES.items():
        v = {a: N.gm([q[c, o, a]["holdout"] for o in range(k)]) for a in FIRST}
        best.append(v["rolling"] / min(v[a] for a in FIXED))
        third.append(v["rolling"] / v["3"])
        lim.append(v["limit"] / v["rolling"])
        mean = lambda a, f: np.mean([f(q[c, o, a]) for o in range(k)])  # noqa: E731
        print(f"| {c} | " + " | ".join(f"{v[a]:.3f}" for a in FIRST) + f" | {best[-1]:.3f} | {lim[-1]:.3f} | "
              + " | ".join(f"{mean(a, lambda r: len(r['terms'])):.1f}" for a in ("rolling", "limit")) + " | "
              + " | ".join(f"{mean(a, lambda r: r['search']):.0f}" for a in ("rolling", "limit"))
              + f" | {mean('3', lambda r: r['fit']):.0f} |")
    print(f"rolling to the best fixed: mean {N.gm(best):.3f}, worst {max(best):.3f}; to 3: {N.gm(third):.3f}")
    print(f"limit to rolling: mean {N.gm(lim):.3f}, worst {max(lim):.3f}")
    res = []
    for name, arms, draws in (("same draws", ARMS, lambda c: range(CASES[c])), ("fresh", FIXED + ["auto"], lambda c: FRESH)):
        rel = {"best fixed": [], "3": [], "rolling": []}
        print(f"\nauto, {name}\n| series | " + " | ".join(arms) + " | auto to best fixed | terms | seconds (3 harmonics) | structure found |\n" + "|---" * (5 + len(arms)) + "|")
        for c in CASES:
            O = draws(c)
            if (c, O[0], "auto") not in q:
                continue
            v = {a: N.gm([q[c, o, a]["holdout"] for o in O]) for a in arms}
            rel["best fixed"].append(v["auto"] / min(v[a] for a in FIXED))
            rel["3"].append(v["auto"] / v["3"])
            if "rolling" in v:
                rel["rolling"].append(v["auto"] / v["rolling"])
            r = [q[c, o, "auto"] for o in O]
            true = TRUE.get(c.split("-")[0])
            found = "" if true is None else f"{sum(sorted(map(sorted, x['terms'])) == sorted(true) for x in r)}/{len(O)}"
            print(f"| {c} | " + " | ".join(f"{v[a]:.3f}" for a in arms) + f" | {rel['best fixed'][-1]:.3f} | "
                  f"{np.mean([len(x['terms']) for x in r]):.1f} | {np.mean([x['search'] for x in r]):.1f} "
                  f"({np.mean([q[c, o, '3']['fit'] for o in O]):.1f}) | {found} |")
        print("; ".join(f"to {k}: mean {N.gm(x):.3f}, worst {max(x):.3f}" for k, x in rel.items() if x))
        for a in arms:
            res.append({"variable": "holdout RMSE in sds of y, geometric mean over the series of all cases",
                        "value": N.gm([v for c in CASES if (c, draws(c)[0], "auto") in q
                                       for v in [q[c, o, a]["holdout"] for o in draws(c)]]),
                        "conditions": {"draws": name, "harmonics": a}})
        for k, x in rel.items():
            if x:
                res += [{"variable": f"holdout RMSE of auto relative to {k}, {s} over cases", "value": float(f(x)),
                         "conditions": {"draws": name}} for s, f in (("geometric mean", N.gm), ("worst", max))]
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        json.dump(res, open(path, "w"))


def confirm():
    """Geometric means of each arm, and the regret of auto, 3 and the best fixed count over the designs."""
    import regret
    q = {(r["case"], r["o"], r["arm"]): r for r in json.load(open(FILE))}
    cases = sorted({c for c, _, _ in confirm_jobs()}, key=list(CASES).index)
    draws = sorted({o for _, o, _ in confirm_jobs()})
    lg = {(c, o, a): math.log(q[c, o, a]["holdout"]) for c, o, a in confirm_jobs()}
    loss = {(c, a): [q[c, o, a]["holdout"] for o in draws] for c in cases for a in FIXED + ["auto"]}
    best = {c: min(FIXED, key=lambda a: np.mean(loss[c, a])) for c in cases}
    losses = {(c,): {"auto": loss[c, "auto"], "3": loss[c, "3"], "best fixed": loss[c, best[c]]} for c in cases}
    res = [{"variable": "holdout RMSE in sds of y, geometric mean over the series of all cases", "value":
            float(np.exp(np.mean([lg[c, o, a] for c in cases for o in draws]))), "conditions": {"harmonics": a}}
           for a in FIXED + ["auto"]]
    res += [{"variable": "best fixed harmonic count in hindsight", "value": int(best[c]), "conditions": {"case": c}}
            for c in cases]
    res += regret.rows(losses, "holdout RMSE in sds of y", key="harmonics", cell_names=("case",))
    print(json.dumps(res, indent=1))
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        json.dump(res, open(path, "w"))


if __name__ == "__main__":
    if sys.argv[1] == "confirm":
        args = sys.argv[3:]
        if "--master-seed" in args:
            MASTER = int(args[args.index("--master-seed") + 1])
        if "--reuse" in args:
            src = json.load(open(args[args.index("--reuse") + 1]))
            want = set(confirm_jobs())
            json.dump([r for r in src if (r["case"], r["o"], r["arm"]) in want], open(FILE, "w"))
        run(int(sys.argv[2]), confirm_jobs)
        confirm()
    if sys.argv[1] in ("run", "all"):
        run(int(sys.argv[2]))
    if sys.argv[1] in ("summary", "all"):
        summary()
