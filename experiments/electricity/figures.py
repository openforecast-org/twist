# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Figures of the electricity study, drawn from results already on record (no data files are read).

    .venv/bin/python experiments/electricity/figures.py RN41_results.csv RN38_results.csv OUT_DIR

RN41: the run on the twelve series; RN38: the run on the ten zones (results.csv of each).
Writes warps.png, ranks_twelve_series.png, ranks_ten_zones.png, computing_time.png (ten zones) and
computing_time_twelve_series.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from twist.ts import WARPS

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
NAMES = {"snaive": "Seasonal naive", "twistts": "TwistTS", "twistts_tan": "TwistTS, tan", "tbats": "TBATS",
         "dhr": "ARIMA with Fourier terms", "adam": "ADAM", "lgbm": "LightGBM", "rf": "Random forest",
         "lr": "Linear regression", "gam": "GAM", "twistglobal": "TwistGlobal",
         "twistglobal_tan": "TwistGlobal, tan"}
SETS = [("hourly", "monthly", "Hourly data, long horizon (a month)"),
        ("daily", "monthly", "Daily data, long horizon (a month)"),
        ("hourly", "weekly", "Hourly data, short horizon (48 hours)"),
        ("daily", "weekly", "Daily data, short horizon (14 days)")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def read(path):
    d = pd.read_csv(path)
    c = d.conditions.map(json.loads)
    for key in ("frequency", "horizon set", "method"):
        d[key] = c.map(lambda x: x.get(key))
    return d


def warps(out):
    u = torch.linspace(0, 1, 501, dtype=torch.double)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    for ax, (name, values, symbol) in zip(axes, (("power", (0.5, 2.0), "d"), ("tan", (0.5, 2.0), "k"))):
        ax.plot(u, u, color=GREY, linewidth=1.2, linestyle=(0, (4, 3)))
        for value, colour in zip(values, (BLUE, ORANGE)):
            w = WARPS[name](u, torch.tensor(value, dtype=torch.double)).numpy()
            ax.plot(u, w, color=colour, linewidth=2)
            i = 150 if w[150] > u[150] else 350
            ax.annotate(f"{symbol} = {value:g}", (float(u[i]), w[i]), color=INK,
                        xytext=(-6, 6) if w[i] > u[i] else (6, -10), textcoords="offset points",
                        ha="right" if w[i] > u[i] else "left")
        ax.annotate("plain clock", (0.5, 0.5), color=MUTED, xytext=(4, -9), textcoords="offset points",
                    rotation=38, fontsize=8)
        ax.set_title(f"{name.capitalize()} warp")
        ax.set_xlabel("Position in the cycle, u")
        clean(ax)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    axes[0].set_ylabel("Warped position, w(u)")
    fig.tight_layout()
    fig.savefig(out / "warps.png", dpi=170)
    plt.close(fig)


def ranks(d, out, name, heading, accents):
    r = d[d.variable == "mean rank of RMSSE"]
    cd = d[d.variable == "Nemenyi critical difference of mean ranks"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), sharex=True)
    for ax, (freq, hset, title) in zip(axes.ravel(), SETS):
        s = r[(r.frequency == freq) & (r["horizon set"] == hset)].sort_values("value", ascending=False)
        c = float(cd[(cd.frequency == freq) & (cd["horizon set"] == hset)].value.iloc[0])
        own = float(s[s.method == "twistts"].value.iloc[0])
        y = np.arange(len(s))
        ax.axvspan(own - c, own + c, color=BLUE, alpha=0.10, linewidth=0)
        ax.hlines(y, s.value.min() - 0.3, s.value, color="#e4e4e4", linewidth=1)
        ax.scatter(s.value, y, s=46, zorder=3, edgecolor="white", linewidth=1,
                   color=[accents.get(m, GREY) for m in s.method])
        ax.set_yticks(y, [NAMES[m] for m in s.method])
        for tick, m in zip(ax.get_yticklabels(), s.method):
            tick.set_fontweight("bold" if m in accents else "normal")
        ax.set_title(f"{title}\ncritical difference {c:.2f}")
        clean(ax)
    for ax in axes[1]:
        ax.set_xlabel("Mean rank of RMSSE (lower is better)")
    fig.suptitle(heading + "\nShaded: within the Nemenyi critical difference (0.01) of TwistTS",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / name, dpi=170)
    plt.close(fig)


def time(d, out, name, where):
    t = d[d.variable == "CPU seconds per fit, mean"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharex=True)
    for ax, freq in zip(axes, ("hourly", "daily")):
        s = t[t.frequency == freq].pivot(index="method", columns="horizon set", values="value")
        s.loc[s.index.str.startswith("twistglobal")] /= 10      # one fit covers the ten zones
        s = s.loc[s.mean(axis=1).sort_values(ascending=False).index]
        y = np.arange(len(s))
        colours = [BLUE if m.startswith("twistts") else ORANGE if m.startswith("twistglobal") else GREY
                   for m in s.index]
        ax.hlines(y, s.min(axis=1), s.max(axis=1), color=colours, linewidth=2)
        ax.scatter(np.sqrt(s["monthly"] * s["weekly"]), y, s=46, color=colours, edgecolor="white",
                   linewidth=1, zorder=3)
        ax.set_xscale("log")
        ax.set_yticks(y, [NAMES[m] for m in s.index])
        ax.set_title(f"{freq.capitalize()} data")
        ax.set_xlabel("CPU seconds per series (log scale)")
        clean(ax)
    fig.suptitle(f"Mean computing time per series, run on the {where} (28 workers on 16 cores, so times include contention)\n"
                 + ("TwistGlobal: the time of its one fit of the ten zones, divided by ten. "
                    if where == "ten zones" else "") +
                 "Dot: geometric mean of the two horizon sets; line: their range",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / name, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    twelve, ten, out = read(sys.argv[1]), read(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    warps(out)
    ranks(twelve, out, "ranks_twelve_series.png", "Mean ranks of nine methods on the twelve series", {"twistts": BLUE})
    ranks(ten, out, "ranks_ten_zones.png", "Mean ranks of ten methods on the ten zones",
          {"twistts": BLUE, "twistglobal": ORANGE})
    time(ten, out, "computing_time.png", "ten zones")
    time(twelve, out, "computing_time_twelve_series.png", "twelve series")
