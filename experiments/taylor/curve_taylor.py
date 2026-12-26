# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Accuracy against the number of estimated parameters on Taylor's series.

Fourier and TWIST along the matched cut-off: K daily harmonics and weekly harmonics up to
7K - 1 without multiples of 7, i.e. 7K terms (Fourier 14K + 1 parameters, TWIST + 4).
  Fourier: K = 1..12, holdout and rolling origin (cheap).
  TWIST:   K = 1..12 holdout; rolling origin for K = 1, 2, 3, 5, 7 (cost).
MLP: the six fits of mlp_taylor.py. Also the earlier TWIST/Fourier 'small' and 'informed'
designs and seasonal naive. Every model on y and on dy, default settings.

Usage:  python experiments/taylor/curve_taylor.py run     (24 worker processes)
        python experiments/taylor/curve_taylor.py plot
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import run_taylor as R  # noqa: E402

K_ALL = list(range(1, 13))
K_RO_TWIST = [1, 2, 3, 5, 7]


def harmonics(K):
    return [list(range(1, K + 1)), R.weekly_list(7 * K - 1)]


def origins(n):
    return [n - k * R.H for k in (4, 3, 2, 1)]


def twist_job(args):
    import torch
    torch.set_num_threads(1)
    from twist import TwistTS
    K, target, origin = args
    x, xx = R.load()
    data = x if origin == "full" else x[:origin]
    truth = xx if origin == "full" else x[origin:origin + R.H]

    def fit(t, y, tn):
        m = TwistTS(level=None, warp="power", periods=[R.DAY, R.WEEK], harmonics=harmonics(K)).fit(t, y)
        return m.predict(t), m.predict(tn)
    _, fc = R.forecast_on(target, fit, data)
    return {"K": K, "target": target, "origin": origin, "rmse": R.rmse(fc, truth)}


def fourier_scores(x, xx, target):
    out = {}
    for K in K_ALL:
        rows = R.multiplier_rows(harmonics(K), [])
        fit = lambda t, y, tn: R.fourier_fit(t, y, rows, tn)  # noqa: E731
        ro = np.mean([R.rmse(R.forecast_on(target, fit, x[:o])[1], x[o:o + R.H]) for o in origins(len(x))])
        out[K] = {"holdout": R.rmse(R.forecast_on(target, fit, x)[1], xx), "ro": float(ro)}
    return out


def run():
    from multiprocessing import Pool
    x, xx = R.load()
    jobs = [(K, g, "full") for K in K_ALL for g in ("y", "dy")]
    jobs += [(K, g, o) for K in K_RO_TWIST for g in ("y", "dy") for o in origins(len(x))]
    jobs.sort(key=lambda j: -j[0])                          # biggest first
    with Pool(24) as pool:
        res = pool.map(twist_job, jobs, chunksize=1)
    out = {"fourier": {g: fourier_scores(x, xx, g) for g in ("y", "dy")}, "twist": {}}
    for g in ("y", "dy"):
        out["twist"][g] = {}
        for K in K_ALL:
            r = [z for z in res if z["K"] == K and z["target"] == g]
            hold = [z["rmse"] for z in r if z["origin"] == "full"][0]
            ro = [z["rmse"] for z in r if z["origin"] != "full"]
            out["twist"][g][K] = {"holdout": hold, "ro": float(np.mean(ro)) if ro else None}
    snaive_ro = float(np.mean([R.rmse(x[o - R.WEEK:o], x[o:o + R.H]) for o in origins(len(x))]))
    out["snaive"] = {"holdout": R.rmse(x[-R.WEEK:], xx), "ro": snaive_ro}
    json.dump(out, open(os.path.join(R.OUT, "curve.json"), "w"), indent=1)
    print("done")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, GREY, INK, AQUA = "#257de0", "#f47230", "#8c8c8c", "#3d3d3d", "#00b894"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.edgecolor": "#b8b8b8", "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.titlesize": 10})
    c = json.load(open(os.path.join(R.OUT, "curve.json")))
    x, xx = R.load()
    mlp_sel = json.load(open(os.path.join(R.OUT, "mlp_selection.json")))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    for col, g in enumerate(("y", "dy")):
        for row, what in enumerate(("holdout", "ro")):
            ax = axes[row, col]
            Ks = [int(k) for k in c["fourier"][g]]
            ax.plot([14 * K + 1 for K in Ks], [c["fourier"][g][str(K)][what] for K in Ks], "-o",
                    color=GREY, lw=2, ms=4, label="Fourier, matched cut-off (K = 1..12)")
            tw = [(int(K), v[what]) for K, v in c["twist"][g].items() if v[what] is not None]
            ax.plot([14 * K + 5 for K, _ in tw], [v for _, v in tw], "-o", color=BLUE, lw=2, ms=4,
                    label="TWIST, matched cut-off")
            for K, v in tw:
                if K in (1, 3, 7, 12):
                    ax.annotate(f"K={K}", (14 * K + 5, v), textcoords="offset points", xytext=(4, 6),
                                color=INK, fontsize=8)
            mk = ["H4", "H8", "H16", "H32", "H64"]
            if what == "holdout":
                vals = [R.rmse(np.array(json.load(open(os.path.join(R.OUT, f"mlp_{m}_{g}.json")))["forecast"]), xx)
                        for m in mk]
            else:
                vals = [mlp_sel[g]["ro_rmse"][m] for m in mk]
            ax.plot([6 * int(m[1:]) + 1 for m in mk], vals, "-o", color=ORANGE, lw=2, ms=4,
                    label="MLP, one layer (H = 4..64)")
            if what == "holdout":
                for design, mark in (("small", "s"), ("informed", "D")):
                    r = json.load(open(os.path.join(R.OUT, f"fit_{design}_{g}.json")))
                    k = 2 * r["n_terms"] + 1
                    ax.scatter([k + 4], [R.rmse(np.array(r["twist"]["forecast"]), xx)], marker=mark,
                               color=AQUA, s=40, zorder=3, label=f"TWIST, {design} design")
                    ax.scatter([k], [R.rmse(np.array(r["fourier"]["forecast"]), xx)], marker=mark,
                               facecolor="white", edgecolor=GREY, s=40, zorder=3, label=f"Fourier, {design} design")
            ax.axhline(c["snaive"][what], color=INK, lw=1, ls=":")
            ax.text(390, c["snaive"][what], "seasonal naive", color=INK, va="bottom", ha="right", fontsize=8)
            ax.set_xscale("log")
            ax.set_ylim(0, 3000 if what == "holdout" else 3000)
            tgt = "y" if g == "y" else "first differences"
            ax.set(title=f"{'Holdout week' if what == 'holdout' else 'Rolling origin (4 weeks)'}, on {tgt}",
                   ylabel="RMSE (MW)")
            if row == 1:
                ax.set_xlabel("estimated parameters (log scale)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(h, lab, frameon=False, fontsize=8, loc="upper right")
    fig.savefig(os.path.join(R.FIG, "parameter_curve.png"), dpi=130)
    print("wrote", os.path.join(R.FIG, "parameter_curve.png"))


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else plot()
