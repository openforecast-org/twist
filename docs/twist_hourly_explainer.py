# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Draws docs/twist_hourly_explainer.svg, the figure of TwistTS on hourly data in README.md.

    .venv/bin/python docs/twist_hourly_explainer.py          # the SVG (NumPy and matplotlib)
    python3 docs/twist_hourly_explainer.py --png             # the PNG from it (needs PyMuPDF only)

The warps, the waves and the output are computed from the formulas in the figure. The shapes k and
the output are an illustration, not a fit to data.
"""
import math
import sys
from pathlib import Path

SVG = Path(__file__).with_suffix(".svg")
W, H = 1500, 640
INK, GREY, LIGHT, RED = "#2C2C2C", "#5E5E5E", "#878787", "#993C1D"
GREEN, GREEN_FILL, PURPLE, PURPLE_FILL, RED_FILL = "#0F6E56", "#E1F5EE", "#534AB7", "#EEEDFE", "#FAECE7"
HOUR = 24 * 90 + 9                 # Wed 1 April, 09:00, in hours from 1 January
# name, period, position of the hand, ticks, shape k, what the shape does
CLOCKS = [("Hour of day", 24, 9 / 24, 24, 2.0, ("fast middle,", "slow ends")),
          ("Day of week", 168, (2 * 24 + 9) / 168, 7, 1.0, ("no warp",)),
          ("Week of year", 8766, HOUR / 8766, 12, 0.4, ("slow middle,", "fast ends"))]
out = []


def angle_of(u):
    """psi at the share u of the cycle, with the shift tau = -m / 2: from -pi/2 to pi/2."""
    return math.pi * (u - 0.5)


def warp(psi, k):
    """The tan warp, as twist.ts._warp_tan on [-pi/2, pi/2]."""
    return math.atan2(k * math.sin(psi), math.cos(psi))


def text(x, y, s, size=13, color=GREY, anchor="middle", weight=400):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" '
               f'text-anchor="{anchor}" font-family="Helvetica, Arial, sans-serif">{s}</text>')


def formula(x, y, s, size, color=INK, anchor="middle"):
    """matplotlib mathtext as an outline, centred vertically at y."""
    from matplotlib.textpath import TextPath
    path = TextPath((0, 0), s, size=size)
    box = path.get_extents()
    dx = x - (box.x0 if anchor == "start" else (box.x0 + box.x1) / 2)
    dy = y + (box.y0 + box.y1) / 2
    d = []
    for points, code in path.iter_segments(curves=True, simplify=False):
        p = " ".join(f"{dx + a:.2f} {dy - b:.2f}" for a, b in points.reshape(-1, 2))
        d.append("Z" if code == 79 else {1: "M", 2: "L", 3: "Q", 4: "C"}[code] + p)
    out.append(f'<path d="{"".join(d)}" fill="{color}"/>')


def curve(points, color, width):
    out.append('<path d="M' + " L".join(f"{x:.1f} {y:.1f}" for x, y in points) + f'" fill="none" stroke="{color}" '
               f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')


def dashed(x1, y1, x2, y2, color, step):
    """Dashes as separate pieces and arrow heads as lines (below): PyMuPDF draws neither
    stroke-dasharray nor markers."""
    n = int(math.hypot(x2 - x1, y2 - y1) / step)
    d = "".join(f"M{x1 + (x2 - x1) * i / n:.1f} {y1 + (y2 - y1) * i / n:.1f} "
                f"L{x1 + (x2 - x1) * (i + 0.5) / n:.1f} {y1 + (y2 - y1) * (i + 0.5) / n:.1f}" for i in range(n))
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1"/>')


def arrow(x1, y1, x2, y2):
    curve([(x1, y1), (x2, y2)], GREY, 1.6)
    angle = math.atan2(y2 - y1, x2 - x1)
    curve([(x2 - 10 * math.cos(angle + a), y2 - 10 * math.sin(angle + a)) if a else (x2, y2)
           for a in (0.45, 0, -0.45)], GREY, 1.6)


def circle(x, y, r, fill, stroke, width):
    out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def rect(x, y, w, h, fill, stroke, rx=0):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>')


def headings():
    for x, title, s in [(110, "1. Input", r"$t$, hours"),
                        (340, "2. Clocks", r"$\psi_j = \pi\,(t + \tau_j)\, /\, m_j$"),
                        (575, "3. Hidden layer 1: warps",
                         r"$\psi'_j = \mathrm{atan}(k_j\, \tan(\psi_j))$"),
                        (830, "4. Hidden layer 2: phases", r"$g_i = 2 \sum_j n_{i,j}\, \psi'_j$"),
                        (1075, "5. Head", r"$s_t = c_0 + \sum_i (c_{1,i} \sin g_i + c_{2,i} (\cos g_i - r_i))$"),
                        (1320, "6. Output", r"$\hat{y}_t = \mathrm{level}_t + s_t$")]:
        text(x, 36, title, 18, INK, weight=700)
        formula(x, 65, s, {575: 13, 1075: 13}.get(x, 15))


def input_box():
    rect(25, 230, 170, 200, "#F4F4F4", "#B3B3B3", 10)
    curve([(40, 330), (180, 330)], INK, 2)
    for i in range(15):
        half = 12 if i % 6 == 0 else 6
        curve([(40 + 10 * i, 330 - half), (40 + 10 * i, 330 + half)], INK, 1.2)
    circle(130, 330, 6, RED, RED, 0)
    text(110, 272, "t = 0, 1, 2, … hours", 14, INK)
    text(110, 298, "shown: Wed 1 Apr, 09:00", 13, RED, weight=700)
    text(110, 371, "one value per hour;")
    text(110, 391, "level taken out first")
    text(110, 411, "(SES with drift)")


def row(j, y):
    """One clock, its warp and its three phases, centred at height y."""
    name, m, u, ticks, k, words = CLOCKS[j]
    arrow(197, 330, 262, y)
    circle(330, y, 48, GREEN_FILL, GREEN, 1.5)

    def on_dial(share, r):
        return 330 + r * math.sin(2 * math.pi * share), y - r * math.cos(2 * math.pi * share)

    x1, y1 = on_dial(u, 48)
    out.append(f'<path d="M330 {y} L330 {y - 48} A48 48 0 0 1 {x1:.1f} {y1:.1f} Z" fill="{GREEN}" fill-opacity="0.18"/>')
    for i in range(ticks):
        curve([on_dial(i / ticks, 40.8), on_dial(i / ticks, 48)], GREEN, 1.3 if i else 2.2)
    curve([(330, y), on_dial(u, 38.4)], RED, 3)
    circle(330, y, 4, RED, RED, 0)
    text(400, y - 8, name, 15, INK, "start", 700)
    formula(401, y + 11, rf"$m_{j + 1} = {m:,}$ h".replace(",", "{,}"), 11.5, GREY, "start")
    formula(401, y + 32, rf"$\psi_{j + 1} = {angle_of(u):.2f}$", 13, GREEN, "start")
    arrow(452, y, 505, y)

    rect(515, y - 50, 100, 100, PURPLE_FILL, PURPLE)
    dashed(515, y + 50, 615, y - 50, LIGHT, 8)
    curve([(515 + i, y - 100 / math.pi * warp(angle_of(i / 100), k)) for i in range(101)], PURPLE, 2.5)
    formula(628, y - 6, rf"$k_{j + 1} = {k:.1f}$", 14, PURPLE, "start")
    for i, s in enumerate(words):
        text(627, y + 16 + 15 * i, s, 12, GREY, "start")
    formula(565, y + 64, rf"$\psi_{j + 1}$", 11, GREY)
    formula(500, y - 39, rf"$\psi'_{j + 1}$", 11, GREY)
    curve([(690, y), (738, y)], GREY, 1.6)

    for n in (1, 2, 3):
        yn = y + 44 * (n - 2)
        circle(790, yn, 20, GREEN_FILL, GREEN, 1.3)
        curve([(775 + 30 * i / 120, yn - 9 * math.sin(2 * n * warp(angle_of(i / 120), k))) for i in range(121)],
              GREEN, 1.6)
        formula(817, yn + 1, rf"$g_{3 * j + n} = 2 \cdot {n}\, \psi'_{j + 1}$", 11, GREY, "start")
        curve([(738, y), (768, yn)], LIGHT, 1)
        curve([(902, yn), (940, y)], LIGHT, 1)
    arrow(940, y, 1022, {170: 300, 330: 330, 490: 360}[y])


def one_week():
    """Monday to Sunday from the model form in the figure: a level with a small drift and the head's
    waves (the shapes k above, the shifts -m / 2), with coefficients that follow a made-up daily and
    weekly pattern as closely as these terms can."""
    import numpy as np
    t = np.arange(0, 168.01, 0.25)
    columns = [np.ones_like(t)]
    for name, m, u, ticks, k, words in CLOCKS[:2]:      # the yearly wave hardly moves in a week
        w = np.array([warp(angle_of(v), k) for v in (t % m) / m])
        rho = (1 - k) / (1 + k)
        for n in (1, 2, 3):
            columns += [np.sin(2 * n * w), np.cos(2 * n * w) - rho ** n]
    X = np.column_stack(columns)
    hour, day = t % 24, (t % 168) // 24
    made_up = (np.exp(-((hour - 9) / 3) ** 2) + 1.2 * np.exp(-((hour - 18.5) / 3) ** 2)
               - 0.6 * np.exp(-((hour - 3) / 3) ** 2) - 0.7 * (day >= 5))
    return t, 0.0005 * t + X @ np.linalg.lstsq(X, made_up, rcond=None)[0]


def head_and_output():
    circle(1075, 330, 52, RED_FILL, RED, 1.5)
    text(1075, 342, "Σ", 40, RED)
    formula(1075, 409, r"$c_0,\ c_{1,i},\ c_{2,i}$", 14)
    text(1075, 432, "coefficients solved exactly")
    text(1075, 450, "at every training step")
    formula(1075, 480, r"$r_i = \rho_j^{\,n_{i,j}},\ \ \rho_j = (1 - k_j)\, /\, (1 + k_j)$", 12, GREY)
    text(1075, 504, "the mean of each cosine is taken out,", 12)
    text(1075, 520, "so every cycle averages to zero", 12)
    arrow(1130, 330, 1188, 330)
    rect(1195, 250, 250, 160, "#FAFAFA", "#B3B3B3", 8)
    for i in range(1, 7):
        x = 1205 + 230 * i / 7
        dashed(x, 258, x, 402, "#D1D1D1", 6)
    t, y = one_week()
    low, high = y.min(), y.max()
    curve([(1205 + 230 * a / 168, 390 - 120 * (b - low) / (high - low)) for a, b in zip(t, y)], RED, 1.8)
    text(1320, 432, "one week of hourly values, Monday to Sunday")
    text(1320, 452, "(illustration; weekend days lower)", 12)


def notes():
    text(330, 572, "same moment on all clocks; ticks = hours, days, months", 13, RED)
    formula(330, 588, r"$\tau_j$ learned (here $-m_j / 2$), $m_j$ fixed", 12, GREY)
    formula(575, 588, r"$k_j$ learned; $\psi'_j$ runs $-\pi/2 \to \pi/2$ per cycle", 12, GREY)
    formula(830, 588, r"$n_{i,j}$ fixed whole numbers: seamless cycles", 12, GREY)
    formula(830, 610, r"here $n_{i,j} = 0$ off the own clock (no cross terms)", 11, GREY)
    for x, fill, stroke, s in [(40, GREEN_FILL, GREEN, "fixed trigonometric maps"),
                               (250, PURPLE_FILL, PURPLE, "learned shapes k"), (420, RED_FILL, RED, "linear head")]:
        rect(x, 602, 14, 14, fill, stroke)
        text(x + 22, 614, s, 13, INK, "start")
    text(750, 634, "TwistTS with its default warp and level, on hourly data", 12, LIGHT)


def draw():
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    out.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    headings()
    input_box()
    for j, y in enumerate((170, 330, 490)):
        row(j, y)
    head_and_output()
    notes()
    out.append("</svg>")
    SVG.write_text("\n".join(out) + "\n", encoding="utf-8")


def render():
    import fitz
    page = fitz.open(str(SVG))[0]
    zoom = 1.5 * W / page.rect.width
    page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(str(SVG.with_suffix(".png")))


if __name__ == "__main__":
    render() if "--png" in sys.argv[1:] else draw()
