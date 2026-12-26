# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Fit both TWIST models to simulated data and plot the fit and the diagnostics.

Run from the repository root:  python examples/example.py
Writes examples/twist_cross_section.png and examples/twist_seasonal.png.
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from twist import TwistTS, Twist  # noqa: E402

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b8b8b8", "#3d3d3d"
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "font.size": 9, "axes.titlesize": 10})


def diagnostics_panels(axes, model, exponent_of):
    """Loss paths of every restart, fitted exponent per restart, max phase step vs pi."""
    diag = model.diagnostics_
    ax = axes[0]
    for r in diag["restarts"]:
        best = r["restart"] == diag["best_restart"]
        ax.plot(r["loss_path"], color=BLUE if best else GREY, lw=2 if best else 1,
                zorder=3 if best else 1)
    ax.set_yscale("log")
    ax.set(title="Training MSE by restart (blue: kept)", xlabel="step", ylabel="MSE")

    ax = axes[1]
    for r in diag["restarts"]:
        best = r["restart"] == diag["best_restart"]
        ax.scatter(r["restart"], exponent_of(r), s=40, color=BLUE if best else GREY, zorder=3)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set(title="Fitted exponent d by restart", xlabel="restart", ylabel="d")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    ax = axes[2]
    steps = diag["max_phase_step_per_unit"]
    ax.bar(np.arange(len(steps)), steps, color=BLUE, width=0.6)
    ax.axhline(math.pi, color=ORANGE, lw=2)
    ax.text(len(steps) - 0.5, math.pi, " π (aliasing)", color=INK, va="bottom", ha="right")
    ax.set(title=f"Largest phase change per step (floor hits: {diag['floor_hits_training']})",
           xlabel="phase unit k", ylabel="radians")


# ------------------------------------------------------------------ cross-section: Twist
rng = np.random.default_rng(0)
X = rng.uniform(size=(500, 4))                  # the last two features have no effect
effect = lambda X: 8 * (X[:, 0] - 0.5) * (X[:, 1] - 0.5)  # noqa: E731
y = effect(X) + 0.3 * rng.normal(size=500)
new = rng.uniform(size=(500, 4))

cs = Twist().fit(X, y)
mse = cs.diagnostics_["search"]["mse"]
print(f"cross-section: {cs.hidden[0]} units, d = {np.round(cs.report()['exponents'][0], 2)}, "
      f"error of the new means = {np.sqrt(np.mean((cs.predict(new) - effect(new)) ** 2)):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
axes[0].plot(mse, color=BLUE, marker="o")
axes[0].axhline(0.09, color=INK, lw=0.8, ls=":")
axes[0].set(title="Cross-validation (dotted: noise variance)", xlabel="number of units", ylabel="MSE")
axes[1].scatter(cs.predict(new), effect(new), s=6, color=BLUE)
axes[1].axline((0, 0), slope=1, color=INK, lw=0.8, ls=":")
axes[1].set(title="New observations", xlabel="prediction", ylabel="true mean")
x = np.linspace(0, 1, 100)
for level, colour in ((0.1, BLUE), (0.9, ORANGE)):
    grid = np.column_stack([x, np.full(100, level), np.full((100, 2), 0.5)])
    axes[2].plot(x, cs.predict(grid), color=colour, lw=2, label=f"feature 1 = {level}")
    axes[2].plot(x, effect(grid), color=INK, lw=0.8, ls=":")
axes[2].legend(frameon=False)
axes[2].set(title="Interaction (dotted: truth)", xlabel="feature 0", ylabel="prediction")
fig.savefig(os.path.join(OUT, "twist_cross_section.png"), dpi=130)

# ------------------------------------------------------------------ time series: TwistTS
T, d_day = 24 * 7 * 8, 1.8
t = np.arange(T, dtype=float)
u_day = (t % 24) / 24
y = (np.sin(2 * np.pi * u_day ** d_day) + 0.5 * np.cos(4 * np.pi * u_day ** d_day)
     + 0.6 * np.sin(2 * np.pi * t / 168) + 0.15 * rng.normal(size=T))

sea = TwistTS(periods=[24, 168], harmonics=[3, 2], verbose=True).fit(t, y)
srep = sea.report()
print(f"seasonal: k = {srep['exponents']} (data: power warp, daily d = {d_day}, weekly 1), t0 = {srep['t0']}")

fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
ax = axes[0, 0]
t_new = np.arange(T - 24 * 7, T + 24 * 3, dtype=float)
last = t >= T - 24 * 7
ax.scatter(t[last], y[last], s=6, color=GREY, label="data (last week)")
ax.plot(t_new, sea.predict(t_new), color=BLUE, lw=2, label="TWIST fit / forecast")
ax.axvline(T - 0.5, color=INK, lw=0.8, ls=":")
ax.legend(frameon=False, loc="lower left")
ax.set(title=f"TwistTS: fitted daily k = {srep['exponents'][0]:.3f} (data: u^{d_day})",
       xlabel="hour", ylabel="y")
diagnostics_panels([axes[0, 1], axes[1, 0], axes[1, 1]], sea, lambda r: r["exponents"][0])
axes[1, 0].set_title("Fitted daily-clock shape k by restart")
fig.savefig(os.path.join(OUT, "twist_seasonal.png"), dpi=130)
print("wrote", os.path.join(OUT, "twist_cross_section.png"), "and", os.path.join(OUT, "twist_seasonal.png"))
