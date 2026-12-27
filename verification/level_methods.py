# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Level methods in TwistTS: lowess, the centred moving average, supsmu and the Whittaker
smoother of the local level model, on simulated series with a known level
(verification/level_plan.md, written before the run, with its "Implementation decisions").

Usage:
  .venv/bin/python verification/level_methods.py run WORKERS   -> verification/results/level_methods_runs.jsonl
  .venv/bin/python verification/level_methods.py summary       -> verification/results/level_methods.{json,md}
  .venv/bin/python verification/level_methods.py plot          -> verification/level_methods_worst_XX.png
The run appends one line per fit and skips fits already there, so it can be resumed."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
RUNS = os.path.join(HERE, "results", "level_methods_runs.jsonl")
M, SD, H, REPS = 24, 0.5, 24, 50
DYNAMICS = ("constant", "slow_rw", "fast_rw", "trend", "shift")
LENGTHS = (48, 96, 240)
METHODS = ("lowess", "ma", "supsmu", "whittaker")
CELLS = [(d, n) for d in DYNAMICS for n in LENGTHS]


def shape(u):
    return np.sin(2 * np.pi * u ** 2) + 0.4 * np.cos(4 * np.pi * u ** 2)


SEASONAL_MEAN = float(shape(np.arange(M) / M).mean())
MASTER = None      # a master seed: None gives the original draws, an integer new ones (verification/level_trends.py --master-seed)


def seed_sequence(cell, rep):
    """The seed of series rep of cell: [cell, rep], or [MASTER, cell, rep] under a master seed."""
    return np.random.SeedSequence([cell, rep] if MASTER is None else [MASTER, cell, rep])


def series(cell, rep):
    """(t, y, true level over the sample, t ahead, y ahead) of series rep of cell."""
    dynamics, n = CELLS[cell]
    rng = np.random.default_rng(seed_sequence(cell, rep))
    T = np.arange(n + H, dtype=float)
    if dynamics == "constant":
        level = np.zeros(n + H)
    elif dynamics in ("slow_rw", "fast_rw"):
        level = np.r_[0.0, np.cumsum(rng.normal(0, 0.05 if dynamics == "slow_rw" else 0.3, n + H - 1))]
    elif dynamics == "trend":
        level = 0.02 * T
    else:
        level = np.where(T >= rng.integers(n // 2, n), 2.0, 0.0)
    y = level + shape((T % M) / M) + rng.normal(0, SD, n + H)
    return T[:n], y[:n], level[:n], T[n:], y[n:]


def fit(method, t, y, seed):
    import torch

    from twist import TwistTS
    torch.set_num_threads(1)
    return TwistTS(periods=[M], warp="power", smoother=method, seed=seed).fit(t, y)


def fitted_level(model, t):
    """The level plus the mean of the network over the 24 sampled positions of a cycle."""
    network = model._predict_prepared(model._prep(np.arange(M, dtype=float)))
    return np.interp(t, model.level_["t"], model.level_["values"]) + float(np.mean(network))


def seasonal_part(model, t):
    """The waves of the cycle clocks of a TwistTS fit (no cross terms) at t: the head without c0,
    without the trend clock's waves and without a + b t of smoother='twist'."""
    P = model.phases(t)
    K = P.shape[1]
    c = model.coef_.numpy()
    N = model.net_.N.numpy()
    keep = N[:, -1] == 0 if getattr(model, "_trend", None) is not None else np.ones(K, dtype=bool)
    return np.sin(P[:, keep]) @ c[1:K + 1][keep] + np.cos(P[:, keep]) @ c[K + 1:2 * K + 1][keep]


def level_estimate(model, t, t_ref):
    """The fitted level at t defined alike for every smoother: the forecast less the cycles, plus
    their mean over t_ref (with a smoother: its level + c0 + that mean; with smoother='twist':
    a + b t + the trend clock + that mean). With t_ref one cycle of M it is fitted_level."""
    return model.predict(t) - seasonal_part(model, t) + float(np.mean(seasonal_part(model, t_ref)))


def one(task):
    cell, rep, method = task
    from twist.level import smooth
    from twist.ts import default_span
    t, y, level, th, yh = series(cell, rep)
    start = time.process_time()
    smooth(method, t, y, default_span(method, [M], t), periods=[M] if method == "whittaker" else ())
    sec_level = time.process_time() - start
    start = time.process_time()
    model = fit(method, t, y, rep)
    forecast = model.predict(th)
    sec_fit = time.process_time() - start
    err = (fitted_level(model, t) - (level + SEASONAL_MEAN)) / SD
    scale = np.sqrt(np.mean(np.diff(y) ** 2))
    out = {"cell": cell, "rep": rep, "method": method, "level_rmse": float(np.sqrt(np.mean(err ** 2))),
           "origin_error": float(abs(err[-1])), "rmsse": float(np.sqrt(np.mean((forecast - yh) ** 2)) / scale),
           "sec_level": sec_level, "sec_fit": sec_fit}
    if method == "whittaker":
        out["lambda"] = model.level_["lambda"]
    return out


def warm_up():
    """Imports and one call of every level on a short series, so that no timing holds them."""
    import torch
    torch.set_num_threads(1)
    from twist.level import smooth
    t, y = series(0, 0)[:2]
    for method in METHODS:
        smooth(method, t, y, M, periods=[M] if method == "whittaker" else ())
    fit("lowess", t, y, 0).predict(t[:2])


def run(workers):
    done = set()
    if os.path.exists(RUNS):
        with open(RUNS) as f:
            done = {(r["cell"], r["rep"], r["method"]) for r in map(json.loads, f)}
    tasks = [(c, r, m) for c in range(len(CELLS)) for r in range(REPS) for m in METHODS if (c, r, m) not in done]
    tasks.sort(key=lambda k: -CELLS[k[0]][1])                 # long series first
    print(f"{len(tasks)} fits to run on {workers} workers", flush=True)
    with Pool(workers, initializer=warm_up, maxtasksperchild=20) as pool, open(RUNS, "a") as f:
        for k, out in enumerate(pool.imap_unordered(one, tasks), 1):
            f.write(json.dumps(out) + "\n")
            f.flush()
            if k % 100 == 0:
                print(k, flush=True)


def load():
    with open(RUNS) as f:
        rows = [json.loads(line) for line in f]
    table = {}
    for r in rows:
        table[(r["cell"], r["rep"], r["method"])] = r
    return table


def bootstrap(ratio, rng, B=2000):
    logs = np.log(ratio)
    means = logs[rng.integers(0, len(logs), (B, len(logs)))].mean(1)
    return float(np.exp(logs.mean())), [float(np.exp(np.quantile(means, 0.025))),
                                        float(np.exp(np.quantile(means, 0.975)))]


def verdict(lo, hi):
    return "better" if hi < 1 else "worse" if lo > 1 else "no difference"


def summary():
    table = load()
    rng = np.random.default_rng(0)
    cells, worst = [], []
    for c, (dynamics, n) in enumerate(CELLS):
        cell = {"dynamics": dynamics, "n": n, "methods": {}}
        base = {k: np.array([table[(c, r, "lowess")][k] for r in range(REPS)]) for k in ("rmsse", "level_rmse")}
        for m in METHODS:
            rows = [table[(c, r, m)] for r in range(REPS)]
            d = {}
            for k in ("level_rmse", "origin_error", "rmsse", "sec_level", "sec_fit"):
                v = np.array([row[k] for row in rows])
                d[k] = {"mean": float(v.mean()), "median": float(np.median(v))}
            if m == "whittaker":
                lam = np.array([row["lambda"] for row in rows])
                d["lambda"] = {"median": float(np.median(lam)), "q10": float(np.quantile(lam, 0.1)),
                               "q90": float(np.quantile(lam, 0.9))}
            if m != "lowess":
                for k in ("rmsse", "level_rmse"):
                    ratio = np.array([row[k] for row in rows]) / base[k]
                    g, ci = bootstrap(ratio, rng)
                    d[k]["ratio_to_lowess"] = {"geomean": g, "ci95": ci, "verdict": verdict(*ci)}
                if m == "whittaker":
                    worst += [(float(rows[r]["rmsse"] / base["rmsse"][r]), c, r) for r in range(REPS)]
            cell["methods"][m] = d
        cells.append(cell)
    worst = sorted(worst, reverse=True)[:10]
    out = {"plan": "verification/level_plan.md", "cells": cells,
           "worst_whittaker": [{"cell": c, "dynamics": CELLS[c][0], "n": CELLS[c][1], "rep": r, "rmsse_ratio": w}
                               for w, c, r in worst]}
    with open(os.path.join(HERE, "results", "level_methods.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_md(out)


def write_md(out):
    L = ["# Level methods in TwistTS (verification/level_plan.md)", "",
         "Generated by `verification/level_methods.py summary`. 50 series per cell, period 24, noise sd 0.5,",
         "horizon 24. Level RMSE and origin error in units of the noise sd; RMSSE over the horizon;",
         "CPU seconds of one call of the level on y and of the whole fit and forecast. Ratios: geometric",
         "mean of the ratio to lowess with a 95% bootstrap interval over series; verdict: better if the",
         "whole interval is below 1, worse if above.", ""]
    for k, title in (("rmsse", "RMSSE"), ("level_rmse", "Level RMSE")):
        L += [f"## {title}: ratio to lowess", "",
              "| level | n | lowess mean / median | " + " | ".join(f"{m}: mean / median, ratio [95%] verdict"
                                                         for m in METHODS[1:]) + " |",
              "|---|---|---|" + "---|" * (len(METHODS) - 1)]
        for c in out["cells"]:
            md = c["methods"]
            row = [c["dynamics"], str(c["n"]), f"{md['lowess'][k]['mean']:.3f} / {md['lowess'][k]['median']:.3f}"]
            for m in METHODS[1:]:
                r = md[m][k]["ratio_to_lowess"]
                row.append(f"{md[m][k]['mean']:.3f} / {md[m][k]['median']:.3f}, {r['geomean']:.3f} "
                           f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] {r['verdict']}")
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    L += ["## Origin error (mean / median) and seconds (median: level alone, fit and forecast)", "",
          "| level | n | " + " | ".join(METHODS) + " | whittaker lambda median [q10, q90] |",
          "|---|---|" + "---|" * len(METHODS) + "---|"]
    for c in out["cells"]:
        md = c["methods"]
        row = [c["dynamics"], str(c["n"])]
        for m in METHODS:
            d = md[m]
            row.append(f"{d['origin_error']['mean']:.3f} / {d['origin_error']['median']:.3f}; "
                       f"{d['sec_level']['median']:.4f} s, {d['sec_fit']['median']:.2f} s")
        lam = md["whittaker"]["lambda"]
        row.append(f"{lam['median']:.3g} [{lam['q10']:.3g}, {lam['q90']:.3g}]")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## Ten worst series of whittaker (RMSSE ratio to lowess)", "",
          "Plots: `verification/level_methods_worst_XX.png` (`level_methods.py plot`, not committed).", ""]
    for k, w in enumerate(out["worst_whittaker"], 1):
        L.append(f"{k}. {w['dynamics']}, n = {w['n']}, series {w['rep']}: ratio {w['rmsse_ratio']:.2f}.")
    with open(os.path.join(HERE, "results", "level_methods.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(HERE, "results", "level_methods.json")) as f:
        worst = json.load(f)["worst_whittaker"]
    for k, w in enumerate(worst, 1):
        t, y, level, th, yh = series(w["cell"], w["rep"])
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(np.r_[t, th], np.r_[y, yh], color="0.6", lw=0.8, label="y")
        ax.plot(t, level + SEASONAL_MEAN, color="black", lw=1.5, label="true level")
        for method, colour in (("lowess", "tab:blue"), ("whittaker", "tab:red")):
            model = fit(method, t, y, w["rep"])
            ax.plot(t, fitted_level(model, t), color=colour, lw=1.2, label=f"{method} level")
            ax.plot(th, model.predict(th), color=colour, lw=1.2, ls="--", label=f"{method} forecast")
        lam = model.level_["lambda"]
        ax.set_title(f"{w['dynamics']}, n = {w['n']}, series {w['rep']}: RMSSE ratio {w['rmsse_ratio']:.2f}, "
                     f"lambda {lam:.3g}")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, f"level_methods_worst_{k:02d}.png"), dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]))
    elif sys.argv[1] == "summary":
        summary()
    else:
        plot()
