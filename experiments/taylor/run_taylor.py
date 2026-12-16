# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""TWIST on Taylor's half-hourly electricity demand (fcompdata 0.1.4).

Training: the first 3696 observations; holdout: the last 336 (one week), one origin.
Models, each on y and on its first differences (forecasts summed back from the last value):
  SeasonalTwist (clocks 48 and 336) and Fourier regression with the same terms, for three
  designs: 'ro' (harmonics chosen by rolling origin for Fourier), 'informed' (chosen from how
  the model works), 'small' (one harmonic per clock). Plus seasonal naive with m = 336.

Usage:  python experiments/taylor/run_taylor.py select
        python experiments/taylor/run_taylor.py fit DESIGN TARGET     (TARGET: y | dy)
        python experiments/taylor/run_taylor.py report
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
DAY, WEEK, H = 48, 336, 336


def load():
    from fcompdata import taylor
    x = np.asarray(taylor.x, dtype=float)
    xx = np.asarray(taylor.xx, dtype=float)
    assert len(x) == 3696 and len(xx) == H
    return x, xx


# ---------------------------------------------------------------- designs
def weekly_list(k):
    """Weekly harmonics 1..k without multiples of 7 (those duplicate the daily ones)."""
    return [n for n in range(1, k + 1) if n % 7]


def design_terms(kind, sel=None):
    """(harmonics per clock, cross terms) for SeasonalTwist(periods=[48, 336])."""
    if kind == "small":
        return [[1], [1]], []
    if kind == "informed":
        return ([[1, 2, 3, 4], weekly_list(6)],
                [{0: n, 1: s} for n in (1, 2) for s in (1, -1)])
    if kind == "ro":
        return [list(range(1, sel["k_day"] + 1)), weekly_list(sel["k_week"])], []
    raise KeyError(kind)


def multiplier_rows(harmonics, cross):
    rows = [[n, 0] for n in harmonics[0]] + [[0, n] for n in harmonics[1]]
    rows += [[c.get(0, 0), c.get(1, 0)] for c in cross]
    return np.array(rows, dtype=float)


def fourier_X(t, rows):
    """[1, sin, cos] of 2 pi (n_day t / 48 + n_week t / 336): TWIST with every d = 1."""
    f = 2 * np.pi * np.outer(t, rows[:, 0] / DAY + rows[:, 1] / WEEK)
    return np.column_stack([np.ones_like(t), np.sin(f), np.cos(f)])


def fourier_fit(t, y, rows, t_new):
    X = fourier_X(t, rows)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return X @ coef, fourier_X(t_new, rows) @ coef


# ---------------------------------------------------------------- targets
def forecast_on(target, model_fit, x):
    """Fit on y or on dy; return (in-sample fitted y, forecast of y) for the next H steps.
    For dy the fitted values are one step ahead (y_{t-1} + fitted dy_t) and the forecast is
    y_T + cumulative sum of the forecast dy."""
    n = len(x)
    t = np.arange(n, dtype=float)
    t_new = np.arange(n, n + H, dtype=float)
    if target == "y":
        return model_fit(t, x, t_new)
    dfit, dfc = model_fit(t[1:], np.diff(x), t_new)
    fitted = np.concatenate([[np.nan], x[:-1] + dfit])
    return fitted, x[-1] + np.cumsum(dfc)


def rmse(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


# ---------------------------------------------------------------- selection
def select():
    """Rolling origin inside the training set: origins at 4, 3, 2, 1 weeks before its end,
    each forecasting one week; mean RMSE on y. Grid: k_day 1..23, k_week 0..48 and
    50..166 in steps of 4 (the weekly cap is 168)."""
    x, _ = load()
    n = len(x)
    origins = [n - k * H for k in (4, 3, 2, 1)]
    res = {}
    for target in ("y", "dy"):
        best, grid = None, []
        for k_day in range(1, 24):
            for k_week in list(range(0, 49)) + list(range(50, 167, 4)):
                if k_week and k_week % 7 == 0:
                    continue
                rows = multiplier_rows([list(range(1, k_day + 1)), weekly_list(k_week)], [])
                errs = []
                for o in origins:
                    fit = lambda t, y, tn: fourier_fit(t, y, rows, tn)  # noqa: E731
                    _, fc = forecast_on(target, fit, x[:o])
                    errs.append(rmse(fc, x[o:o + H]))
                score = float(np.mean(errs))
                grid.append((k_day, k_week, score))
                if best is None or score < best[2]:
                    best = (k_day, k_week, score)
        res[target] = {"k_day": best[0], "k_week": best[1], "ro_rmse": best[2],
                       "top5": sorted(grid, key=lambda g: g[2])[:5]}
        print(target, res[target])
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "selection.json"), "w"), indent=1)


# ---------------------------------------------------------------- fits
def fit(design, target):
    from twist import SeasonalTwist
    x, xx = load()
    sel = json.load(open(os.path.join(OUT, "selection.json")))[target] if design == "ro" else None
    harmonics, cross = design_terms(design, sel)
    rows = multiplier_rows(harmonics, cross)
    out = {"design": design, "target": target, "harmonics": harmonics, "cross": cross,
           "n_terms": int(len(rows))}

    fourier = lambda t, y, tn: fourier_fit(t, y, rows, tn)  # noqa: E731
    f_fit, f_fc = forecast_on(target, fourier, x)
    out["fourier"] = {"fitted": f_fit.tolist(), "forecast": f_fc.tolist()}

    holder = {}

    def twist_fit(t, y, tn):
        m = SeasonalTwist(level=None, periods=[DAY, WEEK], harmonics=harmonics, cross_terms=cross).fit(t, y)
        holder["m"] = m
        return m.predict(t), m.predict(tn)
    tic = time.time()
    w_fit, w_fc = forecast_on(target, twist_fit, x)
    m = holder["m"]
    d = m.diagnostics_
    out["twist"] = {"fitted": w_fit.tolist(), "forecast": w_fc.tolist(), "seconds": time.time() - tic,
                    "d": m.report()["d"].tolist(), "t0": m.report()["t0"].tolist(),
                    "restarts": [{"mse": r["mse"], "d": np.asarray(r["exponents"]).tolist(),
                                  "t0": np.asarray(r["t0"]).tolist()} for r in d["restarts"]],
                    "max_phase_step_over_pi": d["max_phase_step_over_pi"],
                    "floor_hits": d["floor_hits_training"]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"fit_{design}_{target}.json"), "w"))
    print(design, target, "done", round(time.time() - tic), "s")


# ---------------------------------------------------------------- report
def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, GREY, INK = "#257de0", "#b8b8b8", "#3d3d3d"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.titlesize": 10})
    x, xx = load()
    n = len(x)
    t, t_new = np.arange(n), np.arange(n, n + H)
    models = {}
    snaive_fit = np.concatenate([np.full(WEEK, np.nan), x[:-WEEK]])
    models["Seasonal naive (m=336)"] = (snaive_fit, x[-WEEK:].copy(), None)
    n_par = {"Seasonal naive (m=336)": 0}
    for design in ("ro", "informed", "small"):
        for target in ("y", "dy"):
            f = os.path.join(OUT, f"fit_{design}_{target}.json")
            if not os.path.exists(f):
                continue
            r = json.load(open(f))
            lab = f"{design}, {'y' if target == 'y' else 'diff y'}, {r['n_terms']} terms"
            models[f"Fourier ({lab})"] = (np.array(r["fourier"]["fitted"], dtype=float),
                                          np.array(r["fourier"]["forecast"]), None)
            models[f"TWIST ({lab})"] = (np.array(r["twist"]["fitted"], dtype=float),
                                        np.array(r["twist"]["forecast"]), r["twist"])
            n_par[f"Fourier ({lab})"] = 2 * r["n_terms"] + 1
            n_par[f"TWIST ({lab})"] = 2 * r["n_terms"] + 1 + 4          # d and t0 per clock
    sel_f = os.path.join(OUT, "mlp_selection.json")
    if os.path.exists(sel_f):
        sel = json.load(open(sel_f))
        for target in ("y", "dy"):
            for cfg, why in ((sel[target]["chosen"], "chosen by rolling origin"), ("H16-8", "two-layer check")):
                r = json.load(open(os.path.join(OUT, f"mlp_{cfg}_{target}.json")))
                lab = f"MLP ({cfg}, {'y' if target == 'y' else 'diff y'}, {why})"
                models[lab] = (np.array(r["fitted"], dtype=float), np.array(r["forecast"]), None)
                n_par[lab] = r["n_params"]
    os.makedirs(FIG, exist_ok=True)
    rows = []
    for i, (name, (fitted, fc, info)) in enumerate(models.items()):
        rows.append({"model": name, "rmse_in": rmse(fitted, x), "rmse_out": rmse(fc, xx), "k": n_par[name],
                     "d": info["d"] if info else None, "t0": info["t0"] if info else None})
        slug = f"{i:02d}_" + "".join(c if c.isalnum() else "_" for c in name).strip("_")
        # fit image: whole training sample and its last two weeks
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
        ax[0].plot(t, x, color=GREY, lw=0.6, label="actual")
        ax[0].plot(t, fitted, color=BLUE, lw=0.6, label="fitted")
        ax[0].set(title=f"{name}: in-sample fit, RMSE {rows[-1]['rmse_in']:.0f}", ylabel="demand (MW)")
        ax[0].legend(frameon=False, loc="lower left", ncol=2)
        z = t >= n - 2 * WEEK
        ax[1].plot(t[z], x[z], color=GREY, lw=1.5, label="actual")
        ax[1].plot(t[z], fitted[z], color=BLUE, lw=1.2, label="fitted")
        ax[1].set(title="last two weeks of the training sample", xlabel="half-hour", ylabel="demand (MW)")
        fig.savefig(os.path.join(FIG, f"{slug}_fit.png"), dpi=120)
        plt.close(fig)
        # forecast image: last two training weeks, then the holdout week
        fig, ax = plt.subplots(figsize=(11, 3.8), constrained_layout=True)
        z = t >= n - 2 * WEEK
        ax.plot(t[z], x[z], color=GREY, lw=1.5, label="actual")
        ax.plot(t_new, xx, color=GREY, lw=1.5)
        ax.plot(t_new, fc, color=BLUE, lw=1.5, label="forecast")
        ax.axvline(n - 0.5, color=INK, lw=0.8, ls=":")
        ax.legend(frameon=False, loc="lower left", ncol=2)
        ax.set(title=f"{name}: forecast of the holdout week, RMSE {rows[-1]['rmse_out']:.0f}",
               xlabel="half-hour", ylabel="demand (MW)")
        fig.savefig(os.path.join(FIG, f"{slug}_forecast.png"), dpi=120)
        plt.close(fig)
    rows.sort(key=lambda r: r["rmse_out"])
    # summary chart
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(rows) + 1), constrained_layout=True)
    names = [r["model"] for r in rows][::-1]
    vals = [r["rmse_out"] for r in rows][::-1]
    ORANGE = "#f47230"
    ax.barh(names, vals, color=[BLUE if nm.startswith("TWIST") else ORANGE if nm.startswith("MLP") else GREY
                                for nm in names], height=0.6)
    for yv, v in enumerate(vals):
        ax.text(v, yv, f" {v:.0f}", va="center", color=INK)
    ax.set(title="Holdout RMSE, one week ahead (blue: TWIST, orange: MLP)", xlabel="RMSE (MW)")
    fig.savefig(os.path.join(FIG, "summary_rmse.png"), dpi=120)
    plt.close(fig)
    lines = ["| model | parameters | holdout RMSE | in-sample RMSE | fitted d (day, week) | t0 (day, week) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        dd = ", ".join(f"{v:.3f}" for v in r["d"]) if r["d"] else "—"
        tt = ", ".join(f"{v:.2f}" for v in r["t0"]) if r["t0"] else "—"
        lines.append(f"| {r['model']} | {r['k']} | {r['rmse_out']:.0f} | {r['rmse_in']:.0f} | {dd} | {tt} |")
    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "select":
        select()
    elif what == "fit":
        fit(sys.argv[2], sys.argv[3])
    else:
        report()
