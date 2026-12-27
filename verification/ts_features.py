# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Features in TwistTS, with the default lowess level and harmonics="auto". Arms:
  none      no features
  features  fit(t, y, X)
  linear    the features enter linearly, in the same way otherwise (cycles of "none")
  oracle    simulated series only: no features, but their true effect is subtracted before the fit
            and added to the forecast

Simulated: 1000 hours with a daily (warped) and a weekly cycle, holdout one week, ten draws. Real:
hourly demand for electricity in Victoria (R's tsibbledata, temperature and holidays), 2000 hours
and then a week from ten origins; the same by day (730 days, then 28; temperature: mean, highest
and lowest of the day); UK drivers killed or injured (R's Seatbelts, in logs; petrol price,
distance driven, seat belt law), 120 months and then 12 from six origins.

The features are known over the holdout. Compared by the ratio of holdout RMSEs, the geometric
mean over the draws or origins with a 95% interval (t distribution; origins of one series are not
independent, so their intervals are too narrow).

Usage:  nice -n 19 python verification/ts_features.py run WORKERS | summary      (run resumes)
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import network_size as N  # noqa: E402  (pins the threads)
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from twist import TwistTS  # noqa: E402
from twist.features import Joint  # noqa: E402

FILE = os.path.join(HERE, "results", "ts_features.json")
CACHE = os.path.join(tempfile.gettempdir(), "twist_ts_features")
SIMULATED = ["temperature", "linear", "holiday", "interaction", "noise", "walk noise"]
REAL = {"victoria hourly": 10, "victoria daily": 10, "seatbelts": 6}
R_DATA = r"""
out <- commandArgs(TRUE)[1]; v <- as.data.frame(tsibbledata::vic_elec)
h <- rep(seq_len(nrow(v)/2), each=2)
write.csv(data.frame(y=tapply(v$Demand,h,sum)/1000, temp=tapply(v$Temperature,h,mean), hol=tapply(v$Holiday,h,max)), file.path(out,"hourly.csv"), row.names=FALSE)
d <- rep(seq_len(nrow(v)/48), each=48)
write.csv(data.frame(y=tapply(v$Demand,d,sum)/1000, temp=tapply(v$Temperature,d,mean), hi=tapply(v$Temperature,d,max), lo=tapply(v$Temperature,d,min), hol=tapply(v$Holiday,d,max)), file.path(out,"daily.csv"), row.names=FALSE)
s <- as.data.frame(Seatbelts)
write.csv(data.frame(y=log(s$drivers), petrol=s$PetrolPrice, kms=s$kms, law=s$law), file.path(out,"seatbelts.csv"), row.names=FALSE)
"""


def data(case, s):
    """t, y, X, the true effect or None, the size of the training sample, the periods."""
    if case in REAL:
        name, n, h, periods = {"victoria hourly": ("hourly", 2000, 168, [24, 168]),
                               "victoria daily": ("daily", 730, 28, [7, 365.25]),
                               "seatbelts": ("seatbelts", 120, 12, [12])}[case]
        d = np.genfromtxt(os.path.join(CACHE, name + ".csv"), delimiter=",", skip_header=1)
        first = round((len(d) - n - h) * s / (REAL[case] - 1))
        d = d[first:first + n + h]
        return np.arange(float(len(d))), d[:, 0], d[:, 1:], None, n, periods
    rng = np.random.default_rng([SIMULATED.index(case), s])
    n = 1168
    t = np.arange(float(n))

    def slow(hours):                # an autoregression with unit variance
        e = rng.normal(size=n + 1000)
        for i in range(1, len(e)):
            e[i] = math.exp(-1 / hours) * e[i - 1] + math.sqrt(1 - math.exp(-2 / hours)) * e[i]
        return e[1000:]
    heat = 12 + 5 * np.sin(2 * np.pi * t / 24 - 2) + 5 * slow(72)
    holiday = np.repeat(rng.uniform(size=n // 24 + 1) < 0.1, 24)[:n].astype(float)
    X, f = {"temperature": lambda: ([heat, rng.uniform(size=n)], 0.015 * (heat - 14) ** 2),
            "linear": lambda: ([heat, slow(24)], 0.1 * heat),
            "holiday": lambda: ([holiday, slow(24)], -1.5 * holiday),
            "interaction": lambda: ([heat, u := rng.uniform(size=n)], 0.2 * (heat - 12) * (u - 0.5) * 2),
            "noise": lambda: ([rng.normal(size=n), rng.uniform(size=n), holiday], 0 * t),
            "walk noise": lambda: ([np.cumsum(rng.normal(size=n)), heat], 0 * t)}[case]()
    level = np.cumsum(0.03 * rng.normal(size=n))
    cycles = np.sin(2 * np.pi * ((t % 24) / 24) ** rng.uniform(0.6, 1.7)) + 0.5 * np.sin(2 * np.pi * t / 168 + rng.uniform(0, 6))
    return t, level + cycles + f + 0.3 * rng.normal(size=n), np.column_stack(X), f, 1000, [24, 168]


def job(spec):
    torch.set_num_threads(1)
    case, s, arm = spec
    t, y, X, f, n, periods = data(case, s)
    tic, m = time.time(), TwistTS(periods=periods, warp="power")
    out = {"case": case, "s": s, "arm": arm}
    if arm == "features":
        p = m.fit(t[:n], y[:n], X[:n]).predict(t[n:], X[n:])
        out["units"] = len(m.features_["d"])
        if f is not None:
            out["effect_error"] = float(np.std(m.feature_effect(X[:n]) - f[:n]))
    elif arm == "oracle":
        p = m.fit(t[:n], y[:n] - f[:n]).predict(t[n:]) + f[n:]
    else:
        p = m.fit(t[:n], y[:n]).predict(t[n:])
        if arm == "linear":
            sd = X[:n].std(0)
            Z = np.hstack([m._waves(t), (X - X[:n].mean(0)) / np.where(sd > 0, sd, 1)])
            p = Joint(t[:n], y[:n], X[:n], Z[:n], m.ridge, m._method, m._span_of(t[:n], y[:n]), m._lambda(), m.trend).forecast(X[n:], Z[n:])
    return dict(out, holdout=float(np.sqrt(np.mean((p - y[n:]) ** 2))), seconds=time.time() - tic)


def run(workers):
    os.makedirs(CACHE, exist_ok=True)
    open(os.path.join(CACHE, "data.R"), "w").write(R_DATA)
    subprocess.run(["Rscript", os.path.join(CACHE, "data.R"), CACHE], check=True, capture_output=True)
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["s"], q["arm"]) for q in res}
    jobs = [(c, s, a) for c in [*REAL, *SIMULATED] for s in range(REAL.get(c, 10))
            for a in ("features", "none", "linear", "oracle") if (c, s, a) not in done and (a != "oracle" or c in SIMULATED)]
    with Pool(workers) as pool:
        for x in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary():
    from scipy.stats import t as student
    q = {(r["case"], r["s"], r["arm"]): r for r in json.load(open(FILE))}
    print("| data | none | features | linear | oracle | features / none | features / linear | features / oracle | units | seconds: with | without |\n" + "|---" * 11 + "|")
    for c in [*REAL, *SIMULATED]:
        S = range(REAL.get(c, 10))
        cells = [f"{N.gm([q[c, s, a]['holdout'] for s in S]):.3f}" if (c, 0, a) in q else "" for a in ("none", "features", "linear", "oracle")]
        for a in ("none", "linear", "oracle"):
            if (c, 0, a) not in q:
                cells.append("")
                continue
            v = np.array([math.log(q[c, s, "features"]["holdout"] / q[c, s, a]["holdout"]) for s in S])
            h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
            cells.append(f"{math.exp(v.mean()):.2f} ({math.exp(v.mean() - h):.2f}-{math.exp(v.mean() + h):.2f}), worst {math.exp(v.max()):.2f}")
        cells.append(" ".join(str(q[c, s, "features"]["units"]) for s in S))
        cells += [f"{np.mean([q[c, s, a]['seconds'] for s in S]):.0f}" for a in ("features", "none")]
        print(f"| {c} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
