# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Build the hourly and daily electricity demand series of the experiment from the raw sources.

Sources (data/raw, gitignored; their hashes are written to data/manifest.json):
* GEFCom2014-L (Hong et al. 2016): the LOAD of Task 1 to Task 15 train files and the solution
  of Task 15, hourly from 2005-01-01 to 2011-12-31, hour-ending stamps; one series, GEF14.
* GEFCom2017-D (ISO New England SMD hourly workbooks, the DEMAND column, as used in the
  competition), 2013 to 2016, converted to CSV by export_raw.R: the eight load zones (ME, NH,
  VT, CT, RI, SEMASS, WCMASS, NEMASSBOST), MASS = SEMASS + WCMASS + NEMASSBOST and
  TOTAL = the sum of the eight zones.
* tsibbledata::vic_elec, half-hourly, 2012 to 2014, on a fixed UTC+11 clock (export_raw.R); the
  two half hours of each hour summed: VIC.

Each series is regular (24 values per day on its own clock; checked). The daily series are the
sums of the 24 hours of each day. The last HOLDOUT_DAYS days of every series are written to the
holdout files (kept from exploration), the rest to the exploration files: long format with
columns series, time (start of the hour or the day) and y.

Usage: python prepare_data.py [data dir]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOLDOUT_DAYS = 371          # 14 + 51 * 7: the daily weekly-origin test set, which holds all others
ZONES = ["ME", "NH", "VT", "CT", "RI", "SEMASS", "WCMASS", "NEMASSBOST"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gefcom2014(raw):
    load = raw / "gefcom2014" / "GEFCom2014 Data" / "Load"
    files = [load / f"Task {k}" / f"L{k}-train.csv" for k in range(1, 16)]
    files.append(load / "Solution to Task 15" / "solution15_L.csv")
    parts = []
    for f in files:
        d = pd.read_csv(f, usecols=["TIMESTAMP", "LOAD"])
        parts.append(d[d["LOAD"].notna()])
    d = pd.concat(parts, ignore_index=True)
    # the stamps (M D YYYY run together, hour ending) are ambiguous to parse; the rows are
    # consecutive hours from hour ending 01:00 on 1 January 2005: check the ends and the count
    assert d["TIMESTAMP"].iloc[0] == "112005 1:00" and d["TIMESTAMP"].iloc[-1] == "112012 0:00"
    time = pd.date_range("2005-01-01 00:00", periods=len(d), freq="h")
    assert time[-1] == pd.Timestamp("2011-12-31 23:00")
    return pd.DataFrame({"series": "GEF14", "time": time, "y": d["LOAD"].to_numpy(float)})


def gefcom2017(raw):
    d = pd.concat([pd.read_csv(raw / "isone" / f"smd_{y}.csv", dtype={"hour": int})
                   for y in range(2013, 2017)], ignore_index=True)
    d["time"] = pd.to_datetime(d["date"]) + pd.to_timedelta(d["hour"] - 1, unit="h")
    w = d.pivot(index="time", columns="zone", values="demand")[ZONES]
    # Daylight saving time: the workbooks of 2013-2015 give the hour lost in spring (hour
    # ending 02:00 of the second Sunday of March) as 0 and the hour gained in autumn (the first
    # Sunday of November) as the sum of the two; that of 2016 already gives one ordinary value
    # (the mean of its neighbours in spring). Spring: the mean of the hours before and after;
    # autumn: half the sum.
    for year in (2013, 2014, 2015):
        march = pd.date_range(f"{year}-03-01", periods=31, freq="D")
        november = pd.date_range(f"{year}-11-01", periods=30, freq="D")
        spring = march[march.day_of_week == 6][1] + pd.Timedelta("1h")
        autumn = november[november.day_of_week == 6][0] + pd.Timedelta("1h")
        assert (w.loc[spring] == 0).all()
        w.loc[spring] = (w.loc[spring - pd.Timedelta("1h")] + w.loc[spring + pd.Timedelta("1h")]) / 2
        w.loc[autumn] = w.loc[autumn] / 2
    assert w.notna().all().all()
    full = pd.date_range(w.index[0], w.index[-1], freq="h")
    assert len(full) == len(w) and (full == w.index).all()
    w["MASS"] = w[["SEMASS", "WCMASS", "NEMASSBOST"]].sum(axis=1)
    w["TOTAL"] = w[ZONES].sum(axis=1)
    out = w.reset_index().melt(id_vars="time", var_name="series", value_name="y")
    return out[["series", "time", "y"]]


def vic_elec(raw):
    d = pd.read_csv(raw / "vic_elec" / "vic_elec_halfhourly.csv")
    t = pd.to_datetime(d["time"])
    assert (t.diff().dropna() == pd.Timedelta("30min")).all() and len(d) % 2 == 0
    y = d["demand"].to_numpy(float).reshape(-1, 2).sum(axis=1)
    return pd.DataFrame({"series": "VIC", "time": t.iloc[::2].to_numpy(), "y": y})


def daily(hourly):
    h = hourly.copy()
    h["day"] = h["time"].dt.floor("D")
    g = h.groupby(["series", "day"])["y"].agg(["sum", "size"]).reset_index()
    g = g[g["size"] == 24]                       # whole days only
    return g.rename(columns={"day": "time", "sum": "y"})[["series", "time", "y"]]


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "data")
    raw = out / "raw"
    hourly = pd.concat([gefcom2014(raw), gefcom2017(raw), vic_elec(raw)], ignore_index=True)
    for s, g in hourly.groupby("series"):        # regular, whole days, positive
        assert (g["time"].diff().dropna() == pd.Timedelta("1h")).all(), s
        assert g["time"].iloc[0].hour == 0 and g["time"].iloc[-1].hour == 23, s
        assert (g["y"] > 0).all(), s
    day = daily(hourly)
    manifest = {"holdout_days": HOLDOUT_DAYS, "series": {}, "files": {}}
    for name, d, per_day in (("hourly", hourly, 24), ("daily", day, 1)):
        parts = {"explore": [], "holdout": []}
        for s, g in d.groupby("series", sort=False):
            g = g.sort_values("time")
            cut = len(g) - HOLDOUT_DAYS * per_day
            parts["explore"].append(g.iloc[:cut])
            parts["holdout"].append(g.iloc[cut:])
            manifest["series"].setdefault(s, {})[name] = {
                "start": str(g["time"].iloc[0]), "end": str(g["time"].iloc[-1]),
                "n": int(len(g)), "holdout_start": str(g["time"].iloc[cut])}
        for part, frames in parts.items():
            path = out / f"{part}_{name}.csv"
            pd.concat(frames).to_csv(path, index=False, date_format="%Y-%m-%d %H:%M")
            manifest["files"][path.name] = sha256(path)
    sources = [raw / "gefcom2014" / "GEFCom2014.zip", raw / "vic_elec" / "vic_elec_halfhourly.csv"]
    sources += sorted((raw / "gefcom2017" / "repo" / "inst" / "extdata" / "smd").glob("201[3-6]_smd_hourly.xls"))
    sources += sorted((raw / "isone").glob("smd_*.csv"))
    manifest["raw"] = {str(p.relative_to(out)): sha256(p) for p in sources}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["files"], indent=1))


if __name__ == "__main__":
    main()
