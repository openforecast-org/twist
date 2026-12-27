# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""warp="tan" against warp="power" (the default up to 0.35.1) in TwistTS, all else default, on simulated series.

34 cells, those of A, B and C from earlier studies, with new series:
  A  the 18 cells of level_trends.py (level design x n; period 24), 50 series a cell; the
     cycle is made with a power warp (d = 2); harmonics=1 n = 48, where "auto" raises;
  B  the 4 cells of level_lambda.py (two years of hours; level constant or a random walk, errors
     white or AR(1)), periods 24, 168, 8766, harmonics ["auto", "auto", 3], 20 series a cell,
     horizon 168; no warp in the cycles;
  C  the 8 simulated designs of harmonics.py, 50 series a cell. The cycles of warped, warped-ar,
     warped-walk and monthly are made with a power warp, those of the others with none;
  D  these four designs of C with a tan warp in place of the power warp, of the same largest
     distortion max |w(u) - u|: k = tan_k(d) for the d of the design (1.8, monthly 1.5).
Loss: holdout RMSE over that of the in-sample one-step naive forecasts (RMSSE). The regret of an
arm in a cell is its mean loss over the lower of the two (verification/regret.py).
Rule, fixed before the run: "tan" is the better default only if both its maximum and its mean
regret over the 34 cells are lower.
Also reported, not deciding: CPU seconds of a fit and, in C and D, how often the terms chosen change and
how far the forecasts move (in sds of the training y) when y is changed by normal noise of sd 1e-10.

Usage: nice -n 19 .venv/bin/python verification/warp.py WORKERS --master-seed S [--reps A B C D]
Results: warp.md, warp_runs.jsonl in $CLAIMSET_RUN_DIR or verification/results/."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import harmonics  # noqa: E402
import level_lambda  # noqa: E402
import level_methods  # noqa: E402
import level_trends  # noqa: E402
import regret  # noqa: E402

OUT = os.environ.get("CLAIMSET_RUN_DIR") or os.path.join(HERE, "results")
ARMS = ("power", "tan")
WARPED = {"warped": 1.8, "warped-ar": 1.8, "warped-walk": 1.8, "monthly": 1.5}      # d of the designs of C
DESIGNS = [c for c in harmonics.CASES if c != "taylor"]
CELLS = ([("A", c) for c in range(len(level_trends.CELLS))] + [("B", c) for c in range(4)]
         + [("C", c) for c in range(len(DESIGNS))] + [("D", c) for c in range(len(WARPED))])


def tan_warp(u, k):
    return 0.5 + np.arctan2(-k * np.cos(np.pi * u), np.sin(np.pi * u)) / np.pi


def tan_k(d):
    """k < 1 of the tan warp that moves a point of the cycle at most as far as u^d does."""
    u = np.linspace(0, 1, 100001)
    most = np.abs(u ** d - u).max()
    return brentq(lambda k: np.abs(tan_warp(u, k) - u).max() - most, 1e-3, 1)


def tan_data(case, rep, master):
    """harmonics.data of a warped design with the tan warp of tan_k (seeds of its own)."""
    rng = np.random.default_rng(np.random.SeedSequence([master, rep, *map(ord, "tan-" + case)]))
    monthly = case == "monthly"
    n, h, m, shift = (120, 12, 12, 3) if monthly else (1000, 168, 24, 5)
    t = np.arange(float(n + h))
    g = 2 * np.pi * tan_warp(((t + shift) % m) / m, tan_k(WARPED[case]))
    y, e = np.sin(g) + 0.5 * np.cos(2 * g), rng.normal(size=n + h)
    if not monthly:
        y = y + 0.5 * np.sin(2 * np.pi * ((t + 30) % 168) / 168)
    if case.endswith("ar"):
        for i in range(1, n + h):
            e[i] = 0.8 * e[i - 1] + 0.6 * e[i]
    y = y + (0.3 if monthly else 0.5) * e
    if monthly or case.endswith("walk"):
        y = y + 0.1 * np.cumsum(rng.normal(size=n + h))
    return y[:n], y[n:], (12,) if monthly else (24, 168)


def name(study, c):
    if study == "D":
        return "tan " + list(WARPED)[c]
    if study == "A":
        return f"{level_trends.CELLS[c][0]}, n = {level_trends.CELLS[c][1]}"
    return "hourly, " + "/".join(map(str, level_lambda.CELLS[c])) if study == "B" else DESIGNS[c]


def series(study, c, rep, master):
    """(t, y, t ahead, y ahead, periods, harmonics)"""
    if study == "A":
        level_methods.MASTER = master
        t, y, _, th, yh = level_trends.series(c, rep)
        return t, y, th, yh, (24,), 1 if len(y) <= 48 else "auto"
    if study == "B":
        n = level_lambda.N
        t, y, *_ = level_lambda.simulate(c, rep, n + 168, master=master)
        return t[:n], y[:n], t[n:], y[n:], (24, 168, 8766), ["auto", "auto", 3]
    harmonics.MASTER = master
    y, yh, periods = harmonics.data(DESIGNS[c], rep) if study == "C" else tan_data(list(WARPED)[c], rep, master)
    t = np.arange(float(len(y) + len(yh)))
    return t[:len(y)], y, t[len(y):], yh, periods, "auto"


def job(task):
    import torch

    from twist import TwistTS
    torch.set_num_threads(1)
    study, c, rep, arm, master = task
    t, y, th, yh, periods, h = series(study, c, rep, master)

    def fit(z):
        return TwistTS(periods=periods, harmonics=h, warp=arm, seed=rep).fit(t, z)
    tic = time.process_time()
    m = fit(y)
    sec, f = time.process_time() - tic, m.predict(th)
    out = {"study": study, "cell": c, "rep": rep, "arm": arm, "sec": sec, "terms": len(m.term_labels),
           "rmsse": float(np.sqrt(np.mean((yh - f) ** 2) / np.mean(np.diff(y) ** 2)))}
    if study in "CD":
        noise = np.random.default_rng([master, rep, "ABCD".index(study), c, 1]).normal(size=len(y))
        other = fit(y + 1e-10 * noise)
        out["changed"] = bool(other.term_labels != m.term_labels)
        out["moved"] = float(np.abs(other.predict(th) - f).max() / y.std())
    return out


def main():
    args = sys.argv[1:]
    master = int(args[args.index("--master-seed") + 1])
    reps = dict(zip("ABCD", map(int, args[args.index("--reps") + 1:][:4]))) if "--reps" in args else {"A": 50, "B": 20, "C": 50, "D": 50}
    tasks = [(s, c, r, a, master) for s, c in CELLS for r in range(reps[s]) for a in ARMS]
    tasks.sort(key=lambda k: "BCDA".index(k[0]))                 # the long fits first
    runs = []
    with Pool(int(args[0])) as pool, open(os.path.join(OUT, "warp_runs.jsonl"), "w") as f:
        for r in pool.imap_unordered(job, tasks):
            runs.append(r)
            f.write(json.dumps(r) + "\n")
            if len(runs) % 200 == 0:
                print(len(runs), "of", len(tasks), flush=True)
    runs.sort(key=lambda r: r["rep"])

    def take(key, s, c, a):
        return np.array([r[key] for r in runs if (r["study"], r["cell"], r["arm"]) == (s, c, a)], dtype=float)
    losses = {(s, name(s, c)): {a: take("rmsse", s, c, a) for a in ARMS} for s, c in CELLS}
    rows = regret.rows(losses, "RMSSE", key="warp", cell_names=("study", "design"))
    for s in "ABCD":                                              # by study, not deciding
        part = regret.rows({k: v for k, v in losses.items() if k[0] == s}, "RMSSE", key="warp", cell_names=("study", "design"))
        rows += [dict(r, variable=r["variable"].replace("the cells", "the cells of the study"),
                      conditions=dict(r["conditions"], study=s)) for r in part if "over the cells" in r["variable"]]
    for a in ARMS:
        mine = [r for r in runs if r["arm"] == a]
        for s in "ABCD":
            rows.append({"variable": "mean CPU seconds of a fit", "value": float(np.mean([r["sec"] for r in mine if r["study"] == s])),
                         "conditions": {"warp": a, "study": s}})
        C = [r for r in mine if r["study"] in "CD"]
        rows += [{"variable": "share of series whose terms change with noise of sd 1e-10", "value": float(np.mean([r["changed"] for r in C])),
                  "conditions": {"warp": a, "study": "C and D"}},
                 {"variable": "median largest move of a forecast with noise of sd 1e-10, in sds of y",
                  "value": float(np.median([r["moved"] for r in C])), "conditions": {"warp": a, "study": "C and D"}}]

    def value(variable, **cond):
        return next(r["value"] for r in rows if r["variable"] == variable and r["conditions"] == cond)
    L = ["# warp='tan' against warp='power'", "", f"Generated by `verification/warp.py` (master seed {master}; series a cell: "
         f"A {reps['A']}, B {reps['B']}, C {reps['C']}, D {reps['D']}). Mean RMSSE (Monte Carlo standard error); ratio tan / power with the "
         "standard error of the mean paired difference over the mean of power.", "",
         "| study | design | power | tan | tan / power (SE) | terms power, tan |", "|---|---|---|---|---|---|"]
    for s, c in CELLS:
        p, q = (losses[(s, name(s, c))][a] for a in ARMS)
        k = np.sqrt(len(p))
        L.append(f"| {s} | {name(s, c)} | {p.mean():.3f} ({p.std(ddof=1) / k:.3f}) | {q.mean():.3f} ({q.std(ddof=1) / k:.3f}) | "
                 f"{q.mean() / p.mean():.3f} ({(q - p).std(ddof=1) / k / p.mean():.3f}) | "
                 f"{take('terms', s, c, 'power').mean():.1f}, {take('terms', s, c, 'tan').mean():.1f} |")
    L += ["", "| over | maximum regret power | tan | mean regret power | tan |", "|---|---|---|---|---|"]
    for s in ("all 34 cells", *"ABCD"):
        suffix, cond = ("", {}) if len(s) > 1 else (" of the study", {"study": s})
        L.append(f"| {s} | " + " | ".join(f"{value(f'{k} regret over the cells{suffix}', warp=a, **cond):.4f}"
                                           for k in ("maximum", "mean") for a in ARMS) + " |")
    L += ["", "| | power | tan |", "|---|---|---|"]
    for v, s in [("mean CPU seconds of a fit", s) for s in "ABCD"] + [(r["variable"], "C and D") for r in rows[-2:]]:
        L.append(f"| {v}, {s} | " + " | ".join(f"{value(v, warp=a, study=s):.3g}" for a in ARMS) + " |")
    with open(os.path.join(OUT, "warp.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    if os.environ.get("CLAIMSET_RESULTS"):
        with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    main()
