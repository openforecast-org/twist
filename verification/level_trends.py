# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Second experiment of verification/level_plan.md: the Whittaker level with a trend (drift,
theta, local linear trend) against lowess, the moving average, supsmu and the Whittaker level
without a trend, on simulated series with a known level. The data of settings 1 to 5 are those
of verification/level_methods.py (same seeds); setting 6 is a slope break.

Usage:
  .venv/bin/python verification/level_trends.py run WORKERS   -> verification/results/level_trends_runs.jsonl
  .venv/bin/python verification/level_trends.py summary       -> verification/results/level_trends.{json,md}
  .venv/bin/python verification/level_trends.py plot          -> verification/level_trends_worst_<method>_XX.png
  .venv/bin/python verification/level_trends.py all WORKERS   -> run and summary in one call
  .venv/bin/python verification/level_trends.py confirm WORKERS [--master-seed S] [--reuse FILE]
      -> run, summary and the regret of each smoother over the cells (verification/regret.py)
  .venv/bin/python verification/level_trends.py confirm-twist WORKERS --master-seed S
      -> smoother='twist' (trend clock) against whittaker+theta only: runs file
         level_trends_twist_runs.jsonl, level_trends_twist.md and the regret of the two arms
  .venv/bin/python verification/level_trends.py confirm-frozen WORKERS --master-seed S
      -> the frozen trend clock (0.30.0) with the full and the half slope (trend_slope) against
         whittaker+theta: runs file level_trends_frozen_runs.jsonl, level_trends_frozen.md and the
         regret of the three arms (each cell's regret relative to the best of the three)
  .venv/bin/python verification/level_trends.py confirm-ses WORKERS --master-seed S
      -> (0.31.0) the SSOE theta ("theta", SES with half the GLS drift) against "theta_msoe" (the
         Whittaker theta of 0.30.x) and "ses" (no drift): runs file level_trends_ses_runs.jsonl,
         level_trends_ses.md and the regret of the three arms (relative to the best of the three).
         At n = 48 one harmonic, as for whittaker+theta. Since 0.31.0 the method "whittaker+theta"
         of the other modes is fitted with smoother="theta_msoe", the "theta" it was run with.
--master-seed S draws new series: the seed of series rep of cell is SeedSequence([S, cell, rep])
instead of [cell, rep]. --reuse FILE copies fits already made on the same draws (a runs file, .gz
allowed) instead of refitting them.
The run appends one line per fit and skips fits already there, so it can be resumed. Under
`claimset lab run` (CLAIMSET_RUN_DIR set) the runs file and the summary go to that fresh folder
instead of verification/results/, and the overall numbers to $CLAIMSET_RESULTS."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import level_methods as first  # noqa: E402

OUT = os.environ.get("CLAIMSET_RUN_DIR") or os.path.join(HERE, "results")
RUNS = os.path.join(OUT, "level_trends_runs.jsonl")
M, SD, H, REPS, SEASONAL_MEAN = first.M, first.SD, first.H, first.REPS, first.SEASONAL_MEAN
REPS = int(os.environ.get("LEVEL_TRENDS_REPS", REPS))      # fewer only to rehearse the timing
DYNAMICS = first.DYNAMICS + ("slope_break",)
LENGTHS = first.LENGTHS
CELLS = [(d, n) for d in DYNAMICS for n in LENGTHS]           # the first 15 are those of the first experiment
METHODS = ("lowess", "ma", "supsmu", "whittaker", "whittaker+drift", "whittaker+theta", "whittaker+local")
NEW = METHODS[4:]
TWIST_ARMS = ("whittaker+theta", "twist")          # confirm-twist: the trend clock against the default
FROZEN_ARMS = ("whittaker+theta", "twist full", "twist half")    # confirm-frozen: "twist SLOPE", trend_slope
SES_ARMS = ("theta", "theta_msoe", "ses")          # confirm-ses: smoother names of 0.31.0
assert CELLS[:len(first.CELLS)] == first.CELLS


def series(cell, rep):
    """(t, y, true level over the sample, t ahead, y ahead) of series rep of cell."""
    if cell < len(first.CELLS):
        return first.series(cell, rep)
    _, n = CELLS[cell]
    rng = np.random.default_rng(first.seed_sequence(cell, rep))
    T = np.arange(n + H, dtype=float)
    level = 0.03 * np.maximum(T - rng.integers(n // 2, n), 0.0)
    y = level + first.shape((T % M) / M) + rng.normal(0, SD, n + H)
    return T[:n], y[:n], level[:n], T[n:], y[n:]


def split(method):
    level, _, trend = method.partition("+")
    return level, trend or None


def fit(method, t, y, seed):
    import torch

    from twist import TwistTS
    torch.set_num_threads(1)
    from twist.search import trend_clock
    slope = "full"
    if method.startswith("twist"):            # "twist", "twist full" or "twist half"
        smoother, slope = "twist", (method.split() + ["full"])[1]
    elif method in SES_ARMS:
        smoother = method
    else:
        level, trend = split(method)
        smoother = "theta_msoe" if trend == "theta" else trend or level   # the Whittaker theta of <= 0.30
    if t.max() + 1 - t.min() - 3 * M < 3:    # n = 48: 'auto' raises since 0.28.0; one harmonic per seasonal
        # clock, the fallback of 0.27 (RN1, RN14); the trend clock min(1, K_max) (K_max of the series, 2 at n = 48)
        harmonics = [1, min(1, int(trend_clock(t, [M])[2]))] if smoother == "twist" else 1
    else:
        harmonics = "auto"
    return TwistTS(periods=[M], warp="power", smoother=smoother, harmonics=harmonics, trend_slope=slope, seed=seed).fit(t, y)


def level_alone(method, t, y):
    from twist.level import fit_level, smooth
    from twist.ts import default_span
    level, trend = split(method)
    if level == "whittaker":
        return fit_level(t, y, trend, periods=[M])
    return smooth(level, t, y, default_span(level, [M], t))


def one(task):
    cell, rep, method = task
    t, y, level, th, yh = series(cell, rep)
    start = time.process_time()
    if not method.startswith("twist") and method not in SES_ARMS:      # no level alone (trend clock, SES)
        level_alone(method, t, y)
    sec_level = time.process_time() - start
    start = time.process_time()
    model = fit(method, t, y, rep)
    forecast = model.predict(th)
    sec_fit = time.process_time() - start
    fitted = first.level_estimate(model, t, np.arange(M, dtype=float)) if method.startswith("twist") \
        else first.fitted_level(model, t)
    err = (fitted - (level + SEASONAL_MEAN)) / SD
    scale = np.sqrt(np.mean(np.diff(y) ** 2))
    out = {"cell": cell, "rep": rep, "method": method, "level_rmse": float(np.sqrt(np.mean(err ** 2))),
           "rmsse": float(np.sqrt(np.mean((forecast - yh) ** 2)) / scale),
           "sec_level": sec_level, "sec_fit": sec_fit}
    lv = model.level_
    for k in ("lambda", "lambda2", "slope", "d", "alpha"):
        if k in lv:
            out[k] = None if np.isinf(lv[k]) else float(lv[k])   # lambda2 None: infinite (the drift model)
    return out


def warm_up(master=None):
    """Imports and one call of every level on a short series, so that no timing holds them. Sets the
    master seed in the worker (the workers are started by forkserver and do not inherit it)."""
    first.MASTER = master
    import torch
    torch.set_num_threads(1)
    t, y = series(0, 0)[:2]
    for method in METHODS:
        level_alone(method, t, y)
    fit("lowess", t, y, 0).predict(t[:2])


def run(workers, methods=METHODS):
    done = set()
    if os.path.exists(RUNS):
        with open(RUNS) as f:
            done = {(r["cell"], r["rep"], r["method"]) for r in map(json.loads, f)}
    tasks = [(c, r, m) for c in range(len(CELLS)) for r in range(REPS) for m in methods if (c, r, m) not in done]
    tasks.sort(key=lambda k: (-CELLS[k[0]][1], k[2] != "whittaker+local"))    # long series and local first
    print(f"{len(tasks)} fits to run on {workers} workers", flush=True)
    with Pool(workers, initializer=warm_up, initargs=(first.MASTER,), maxtasksperchild=20) as pool, open(RUNS, "a") as f:
        for k, out in enumerate(pool.imap_unordered(one, tasks), 1):
            f.write(json.dumps(out) + "\n")
            f.flush()
            if k % 200 == 0:
                print(k, flush=True)


def reuse(path):
    """Copies the fits of path (a runs file of the same draws) into RUNS."""
    import gzip
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f, open(RUNS, "a") as g:
        g.writelines(line for line in f if line.strip())


def tests(methods=METHODS):
    """Regret of each smoother in each of the 18 cells (mean RMSSE / the lowest of the smoothers) and
    its maximum and mean over the cells, with the Monte Carlo standard errors (verification/regret.py)."""
    import regret
    table = load()
    losses = {CELLS[c]: {m: [table[(c, r, m)]["rmsse"] for r in range(REPS)] for m in methods} for c in range(len(CELLS))}
    return regret.rows(losses, "RMSSE", key="smoother", cell_names=("dynamics", "n"))


def load():
    with open(RUNS) as f:
        return {(r["cell"], r["rep"], r["method"]): r for r in map(json.loads, f)}


def summary():
    table = load()
    rng = np.random.default_rng(0)
    cells, worst = [], {m: [] for m in NEW}
    for c, (dynamics, n) in enumerate(CELLS):
        cell = {"dynamics": dynamics, "n": n, "methods": {}}
        base = {b: np.array([table[(c, r, b)]["rmsse"] for r in range(REPS)]) for b in ("lowess", "whittaker")}
        for m in METHODS:
            rows = [table[(c, r, m)] for r in range(REPS)]
            v = np.array([row["rmsse"] for row in rows])
            d = {"rmsse": {"mean": float(v.mean()), "median": float(np.median(v))},
                 "sec_fit": float(np.mean([row["sec_fit"] for row in rows])),
                 "sec_level": float(np.mean([row["sec_level"] for row in rows]))}
            for b in ("lowess", "whittaker"):
                if m != b and not (b == "whittaker" and m in METHODS[:3]):
                    g, ci = first.bootstrap(v / base[b], rng)
                    d[f"ratio_to_{b}"] = {"geomean": g, "ci95": ci, "verdict": first.verdict(*ci)}
            if m.startswith("whittaker+"):
                d["slope_median"] = float(np.median([row["slope"] for row in rows]))
                if m == "whittaker+local":
                    d["share_lambda2_inf"] = float(np.mean([row["lambda2"] is None for row in rows]))
                worst[m] += [(float(v[r] / base["whittaker"][r]), c, r) for r in range(REPS)]
            cell["methods"][m] = d
        cells.append(cell)
    overall = {}
    for m in METHODS:
        overall[m] = {k: float(np.mean([c["methods"][m]["rmsse"][k] for c in cells])) for k in ("mean", "median")}
        overall[m]["sec_fit"] = float(np.mean([c["methods"][m]["sec_fit"] for c in cells]))
        overall[m]["sec_level"] = float(np.mean([c["methods"][m]["sec_level"] for c in cells]))
    out = {"plan": "verification/level_plan.md (second experiment)", "cells": cells, "overall": overall,
           "worst": {m: [{"cell": c, "dynamics": CELLS[c][0], "n": CELLS[c][1], "rep": r, "ratio_to_whittaker": w,
                          "slope": table[(c, r, m)]["slope"], "lambda": table[(c, r, m)]["lambda"],
                          "lambda2": table[(c, r, m)].get("lambda2")}
                         for w, c, r in sorted(worst[m], reverse=True)[:10]] for m in NEW}}
    with open(os.path.join(OUT, "level_trends.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_md(out)
    claimset_results(out)


def claimset_results(out):
    """The overall numbers of each method as claimset results, when run under claimset lab run."""
    path = os.environ.get("CLAIMSET_RESULTS")
    if not path:
        return
    names = {"mean": "RMSSE, mean over series, averaged over the 18 cells",
             "median": "RMSSE, median over series, averaged over the 18 cells",
             "sec_fit": "CPU seconds of a fit and forecast, averaged over the 18 cells"}
    res = [{"variable": names[k], "value": out["overall"][m][k], "conditions": {"smoother": m}}
           for m in METHODS for k in names]
    with open(path, "w") as f:
        json.dump(res, f)

def summary_twist(arms=TWIST_ARMS, name="level_trends_twist.md"):
    """confirm-twist (confirm-frozen): per cell the mean RMSSE (with its MCSE) and the regret of the arms
    (relative to the best arm of the cell), the mean RMSE of the fitted level (in noise sds), and per arm
    the maximum and mean regret, to name; the regret rows (and the overall means) to $CLAIMSET_RESULTS."""
    table = load()
    rows = tests(arms)
    reg = {(r["conditions"].get("dynamics"), r["conditions"].get("n"), r["conditions"]["smoother"]): r["value"]
           for r in rows if r["variable"].startswith("regret")}
    mode = {TWIST_ARMS: "confirm-twist", FROZEN_ARMS: "confirm-frozen", SES_ARMS: "confirm-ses"}[arms]
    L = [f"# {', '.join(arms[1:])} against {arms[0]} on the 18 cells of level_trends.py", "",
         f"Generated by `verification/level_trends.py {mode}` (master seed {first.MASTER}). "
         f"{REPS} series per cell, period 24, noise sd 0.5, horizon 24. RMSSE mean over the cell's series "
         "(MCSE); regret = mean RMSSE / the lowest of the arms; level RMSE: fitted level against the true one "
         "in noise sds (mean).", "",
         "| level | n | " + " | ".join(f"{m} RMSSE (MCSE)" for m in arms) + " | "
         + " | ".join(f"regret {m}" for m in arms) + " | " + " | ".join(f"level RMSE {m}" for m in arms) + " |",
         "|---|---|" + "---|" * (3 * len(arms))]
    for c, (d, n) in enumerate(CELLS):
        v = {m: np.array([table[(c, r, m)]["rmsse"] for r in range(REPS)]) for m in arms}
        lv = {m: np.mean([table[(c, r, m)]["level_rmse"] for r in range(REPS)]) for m in arms}
        se = {m: v[m].std(ddof=1) / np.sqrt(REPS) for m in arms}
        L.append(f"| {d} | {n} | " + " | ".join(f"{v[m].mean():.3f} ({se[m]:.3f})" for m in arms) + " | "
                 + " | ".join(f"{reg[(d, n, m)]:.3f}" for m in arms) + " | "
                 + " | ".join(f"{lv[m]:.3f}" for m in arms) + " |")
    L += ["", "| smoother | maximum regret | mean regret | mean CPU s of a fit |", "|---|---|---|---|"]
    for m in arms:
        mx = next(r["value"] for r in rows if r["variable"] == "maximum regret over the cells" and r["conditions"]["smoother"] == m)
        mn = next(r["value"] for r in rows if r["variable"] == "mean regret over the cells" and r["conditions"]["smoother"] == m)
        sec = np.mean([table[(c, r, m)]["sec_fit"] for c in range(len(CELLS)) for r in range(REPS)])
        L.append(f"| {m} | {mx:.3f} | {mn:.3f} | {sec:.2f} |")
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    for m in arms:
        rows.append({"variable": "fitted level RMSE in noise sds, mean over series, averaged over the 18 cells",
                     "value": float(np.mean([table[(c, r, m)]["level_rmse"] for c in range(len(CELLS)) for r in range(REPS)])),
                     "conditions": {"smoother": m}})
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(rows, f)


def true_slope(cell, rep):
    """The slope of the true level over the horizon, per step (0 for the random walks: no drift)."""
    dynamics = CELLS[cell][0]
    if dynamics == "trend":
        return 0.02
    if dynamics == "slope_break":
        return 0.03
    return 0.0


NOTES = {       # one line per method on its worst series, written after looking at the plots
    "whittaker+drift": "Nine of ten at n = 48 (two cycles, one harmonic in the network): a spurious drift of "
                       "0.05-0.08 per step, mostly from a step up (shift) or a walk taken for a slope, carried "
                       "over the horizon; with the drift column REML also picks a smaller lambda than without "
                       "(a wigglier level that ends high).",
    "whittaker+theta": "The same series as drift at half the slope: shifts and walks at n = 48 and constant levels "
                       "whose lambda fell from 1e8 (flat, whittaker) to 1-10 once the drift column was added, so "
                       "the level ends on the last noise.",
    "whittaker+local": "All ten are shifts, eight at n = 48: the step is fitted as a slope (lambda2 80-700, often "
                       "lambda 1e8, the smooth trend), and the last slope (0.07-0.28 per step) is carried over the "
                       "horizon, missing by up to five times whittaker's error.",
}


def write_md(out):
    short = {m: m.replace("whittaker+", "w+") for m in METHODS}
    L = ["# Level methods with trends in TwistTS (verification/level_plan.md, second experiment)", "",
         "Generated by `verification/level_trends.py summary`. 50 series per cell, period 24, noise sd 0.5,",
         "horizon 24; settings 1-5 are the data of the first experiment. RMSSE over the horizon; CPU seconds",
         "of the whole fit and forecast and of one call of the level on y (means). Ratios: geometric mean of",
         "the ratio of RMSSE with a 95% bootstrap interval over series; verdict: better if the whole interval",
         "is below 1, worse if above, otherwise no difference (\"=\").", "",
         "w = whittaker, w+drift / w+theta / w+local = whittaker with trend drift / theta / local.", ""]
    mark = {"better": "better", "worse": "worse", "no difference": "="}
    L += ["## RMSSE mean / median", "", "| level | n | " + " | ".join(short[m] for m in METHODS) + " |",
          "|---|---|" + "---|" * len(METHODS)]
    for c in out["cells"]:
        md = c["methods"]
        L.append(f"| {c['dynamics']} | {c['n']} | " + " | ".join(
            f"{md[m]['rmsse']['mean']:.3f} / {md[m]['rmsse']['median']:.3f}" for m in METHODS) + " |")
    for b, ms in (("lowess", METHODS[1:]), ("whittaker", NEW)):
        L += ["", f"## RMSSE ratio to {b}: geometric mean [95%] verdict", "",
              "| level | n | " + " | ".join(short[m] for m in ms) + " |", "|---|---|" + "---|" * len(ms)]
        for c in out["cells"]:
            md = c["methods"]
            row = []
            for m in ms:
                r = md[m][f"ratio_to_{b}"]
                row.append(f"{r['geomean']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] {mark[r['verdict']]}")
            L.append(f"| {c['dynamics']} | {c['n']} | " + " | ".join(row) + " |")
    L += ["", "## Mean seconds: whole fit and forecast / level alone", "",
          "| level | n | " + " | ".join(short[m] for m in METHODS) + " | w+local: share lambda2 = inf |",
          "|---|---|" + "---|" * (len(METHODS) + 1)]
    for c in out["cells"]:
        md = c["methods"]
        L.append(f"| {c['dynamics']} | {c['n']} | " + " | ".join(
            f"{md[m]['sec_fit']:.2f} / {md[m]['sec_level']:.4f}" for m in METHODS)
            + f" | {md['whittaker+local']['share_lambda2_inf']:.2f} |")
    L += ["", "## Overall: averaged over the 18 cells", "",
          "| method | RMSSE mean | RMSSE median | seconds fit and forecast | seconds level alone |",
          "|---|---|---|---|---|"]
    for m in METHODS:
        o = out["overall"][m]
        L.append(f"| {m} | {o['mean']:.3f} | {o['median']:.3f} | {o['sec_fit']:.2f} | {o['sec_level']:.4f} |")
    L += ["", "## Ten worst series of each new method (RMSSE ratio to whittaker)", "",
          "Plots: `verification/level_trends_worst_<method>_XX.png` (`level_trends.py plot`, not committed).",
          "Slope: that of the forecasts, per step; true: the slope of the true level over the horizon.", ""]
    for m in NEW:
        L += [f"### {m}", ""]
        if m in NOTES:
            L += [NOTES[m], ""]
        for k, w in enumerate(out["worst"][m], 1):
            lam2 = "" if m != "whittaker+local" else (", lambda2 inf" if w["lambda2"] is None
                                                       else f", lambda2 {w['lambda2']:.3g}")
            L.append(f"{k}. {w['dynamics']}, n = {w['n']}, series {w['rep']}: ratio {w['ratio_to_whittaker']:.2f}, "
                     f"slope {w['slope']:+.4f} (true {true_slope(w['cell'], w['rep']):+.2f}), "
                     f"lambda {w['lambda']:.3g}{lam2}.")
        L.append("")
    with open(os.path.join(OUT, "level_trends.md"), "w") as f:
        f.write("\n".join(L))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(HERE, "results", "level_trends.json")) as f:
        worst = json.load(f)["worst"]
    for m in NEW:
        for k, w in enumerate(worst[m], 1):
            t, y, level, th, yh = series(w["cell"], w["rep"])
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(np.r_[t, th], np.r_[y, yh], color="0.6", lw=0.8, label="y")
            ax.plot(t, level + SEASONAL_MEAN, color="black", lw=1.5, label="true level")
            for method, colour in (("whittaker", "tab:blue"), (m, "tab:red")):
                model = fit(method, t, y, w["rep"])
                ax.plot(t, first.fitted_level(model, t), color=colour, lw=1.2, label=f"{method} level")
                ax.plot(th, model.predict(th), color=colour, lw=1.2, ls="--", label=f"{method} forecast")
            ax.set_title(f"{m}: {w['dynamics']}, n = {w['n']}, series {w['rep']}: RMSSE ratio to whittaker "
                         f"{w['ratio_to_whittaker']:.2f}, slope {w['slope']:+.4f}")
            ax.legend(fontsize=7, ncol=3)
            fig.tight_layout()
            fig.savefig(os.path.join(HERE, f"level_trends_worst_{m.split('+')[1]}_{k:02d}.png"), dpi=90)
            plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]))
    elif sys.argv[1] == "all":
        run(int(sys.argv[2]))
        summary()
    elif sys.argv[1] == "confirm":
        args = sys.argv[3:]
        if "--master-seed" in args:
            first.MASTER = int(args[args.index("--master-seed") + 1])
        if "--reuse" in args:
            reuse(args[args.index("--reuse") + 1])
        run(int(sys.argv[2]))
        summary()
        path = os.environ.get("CLAIMSET_RESULTS")
        if path:
            with open(path) as f:
                res = json.load(f)
            with open(path, "w") as f:
                json.dump(res + tests(), f)
        else:
            print(json.dumps(tests(), indent=1))
    elif sys.argv[1] == "confirm-twist":
        args = sys.argv[3:]
        first.MASTER = int(args[args.index("--master-seed") + 1])
        RUNS = os.path.join(OUT, "level_trends_twist_runs.jsonl")
        run(int(sys.argv[2]), TWIST_ARMS)
        summary_twist()
    elif sys.argv[1] == "confirm-frozen":
        args = sys.argv[3:]
        first.MASTER = int(args[args.index("--master-seed") + 1])
        RUNS = os.path.join(OUT, "level_trends_frozen_runs.jsonl")
        run(int(sys.argv[2]), FROZEN_ARMS)
        summary_twist(FROZEN_ARMS, "level_trends_frozen.md")
    elif sys.argv[1] == "confirm-ses":
        args = sys.argv[3:]
        first.MASTER = int(args[args.index("--master-seed") + 1])
        RUNS = os.path.join(OUT, "level_trends_ses_runs.jsonl")
        run(int(sys.argv[2]), SES_ARMS)
        summary_twist(SES_ARMS, "level_trends_ses.md")
    elif sys.argv[1] == "summary":
        summary()
    else:
        plot()
