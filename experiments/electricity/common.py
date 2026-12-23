# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Settings of the electricity experiment shared by its scripts: frequencies, horizon sets,
origins, training windows, seeds and the series.

Horizon sets (the same for every method):
* weekly: from 52 origins at midnight, 7 days apart, the first at the start of the test set
  (the last HOLDOUT_DAYS = 14 + 51 * 7 = 371 days of the series): hourly h = 48, daily h = 14.
* monthly (GEFCom default): the last 12 whole calendar months of the series are the target months.
  GEFCom2014-L (Hong et al. 2016, the load track's 15 tasks) forecasts the next calendar month
  from the data up to the end of the month before; the same is used for vic_elec. GEFCom2017-D
  (the qualifying match, Hong, Xie & Black 2019; schedule in Ziel's arXiv:1809.03561) forecasts
  the month after next: data up to the end of month m-1, forecasts of month m+1, so the origin
  is the start of month m and the first month of the forecasts is not scored. Hourly: every
  hour of the target month; daily: every day of it.

Training: a moving window of the last WINDOW observations before each origin (two years:
17,520 hours or 730 days), or all that precede the origin when there are fewer.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
HOLDOUT_DAYS = 371
N_WEEKLY = 52
FREQS = {
    "hourly": {"per_day": 24, "window": 17520, "periods": (24.0, 168.0), "snaive": 168,
               "h_weekly": 48},
    "daily": {"per_day": 1, "window": 730, "periods": (7.0,), "snaive": 7, "h_weekly": 14},
}
SCHEMES = ("weekly", "monthly")
# margins of the four sets, two sets pooled in each: (level, column of the forecast tables)
MARGINS = tuple((f, "freq") for f in FREQS) + tuple((s, "scheme") for s in SCHEMES)
GEF17 = ["ME", "NH", "VT", "CT", "RI", "SEMASS", "WCMASS", "NEMASSBOST", "MASS", "TOTAL"]
SERIES = ["GEF14"] + GEF17 + ["VIC"]
GAP_MONTHS = {"GEF14": 0, "VIC": 0, **{z: 1 for z in GEF17}}

MASTER_SEED = 20261220
N_SEEDS = 5
STOCHASTIC = ("twistts", "twistts_tan", "rf", "lgbm", "twistglobal", "twistglobal_tan")
GLOBAL = ("twistglobal", "twistglobal_tan")          # one fit for the ten GEF17 zones
# (warp="power", warp="tan"); the tan methods run only when named in --methods and are compared
# with their power version only (power_tan.py), not ranked with the other methods
TAN_PAIRS = (("twistts", "twistts_tan"), ("twistglobal", "twistglobal_tan"))
METHODS_Q2 = ("snaive", "twistts", "tbats", "dhr", "adam", "lgbm", "rf", "lr", "gam")
METHODS_Q3 = ("twistts", "twistglobal")
R_METHODS = ("tbats", "dhr", "adam", "gam")

# Tuning (LightGBM, random forest, GAM): rolling origin inside the training window, the same
# budget for each: at most 6 candidate settings, each scored by the mean squared error of its
# forecasts of the scheme's horizon from 3 origins at the end of the window, H apart.
N_TUNE_ORIGINS = 3


def seeds():
    """The N_SEEDS seeds of the stochastic methods: numpy SeedSequence(MASTER_SEED).spawn."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(MASTER_SEED).spawn(N_SEEDS)]


def load(files):
    """Long data (series, time, y) from one or more CSV files, joined per series in time."""
    d = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in files], ignore_index=True)
    d = d.sort_values(["series", "time"]).drop_duplicates(["series", "time"])
    out = {}
    for s, g in d.groupby("series", sort=False):
        out[s] = (pd.DatetimeIndex(g["time"]), g["y"].to_numpy(float))
    return out


def time_index(times, freq):
    """Time in the units of the periods: hours (hourly) or days (daily) since 2000-01-01."""
    unit = pd.Timedelta("1h") if freq == "hourly" else pd.Timedelta("1D")
    return ((times - pd.Timestamp("2000-01-01")) / unit).to_numpy(float)


def origins(series, times, freq, scheme, max_origins=None):
    """List of dicts: index of the origin (first forecast time) in times, H (steps forecast
    from it) and the slice of steps scored (start, stop) within 0..H-1, with labels."""
    per_day = FREQS[freq]["per_day"]
    end = times[-1] + (pd.Timedelta("1h") if freq == "hourly" else pd.Timedelta("1D"))
    pos = {t: i for i, t in enumerate(times)}
    out = []
    if scheme == "weekly":
        start = end - pd.Timedelta(days=HOLDOUT_DAYS)
        h = FREQS[freq]["h_weekly"]
        for j in range(N_WEEKLY):
            o = start + pd.Timedelta(days=7 * j)
            out.append({"label": f"w{j + 1:02d}", "origin": pos[o], "time": o, "H": h,
                        "score": (0, h)})
    else:
        last_month = end.to_period("M") - 1          # the last whole calendar month
        for j in range(12):
            target = last_month - 11 + j
            t0 = target.start_time
            t1 = (target + 1).start_time
            o = (target - GAP_MONTHS[series]).start_time
            H = int((t1 - o) / pd.Timedelta(days=1)) * per_day
            skip = int((t0 - o) / pd.Timedelta(days=1)) * per_day
            out.append({"label": f"m{j + 1:02d}", "origin": pos[o], "time": o, "H": H,
                        "score": (skip, H), "target": str(target)})
    if max_origins:
        out = out[-max_origins:]
    return out


def window(times, y, freq, origin):
    """Training window before origin (index): (times, y)."""
    lo = max(0, origin - FREQS[freq]["window"])
    return times[lo:origin], y[lo:origin]


def scale(y_train):
    """RMSSE scale: root mean square of the one-step naive errors in the training window."""
    return float(np.sqrt(np.mean(np.diff(y_train) ** 2)))
