# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Twist on cross-sectional data: one layer grown unit by unit (hidden="auto") against one layer
of 16 units with unit_penalty (Rprop, 10 restarts), 16-8 with Adam (10 restarts), linear
regression, a GAM (R's mgcv) and a random forest (scikit-learn, 500 trees).

Eight real data sets (from R and scikit-learn) and seven simulated ones, ten random splits each,
80% for training. Compared by the ratio of holdout RMSEs: geometric mean over the splits of each
data set, then the mean over the data sets with its 95% interval (t distribution; the data sets
are the independent units). No threshold.

Usage:  nice -n 19 python verification/cross_section.py run WORKERS | summary      (run resumes)
Needs R with mgcv, MASS, ggplot2 and nlme, and scikit-learn. unit_penalty existed up to version
0.16.0, which made the results of "penalty" and "16-8 Adam"; version 0.17.0 has no "penalty".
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

from twist import Twist  # noqa: E402

FILE = os.path.join(HERE, "results", "cross_section.json")
CACHE = os.path.join(tempfile.gettempdir(), "twist_cross_section")
REAL = ["boston", "cpus", "diamonds", "mpg", "quakes", "airquality", "diabetes", "math"]
SIMULATED = ["friedman1", "friedman2", "friedman3", "additive", "linear", "product", "noise"]
ARMS = ["grown", "penalty", "16-8 Adam", "linear", "gam", "forest"]
R_DATA = r"""
out <- commandArgs(TRUE)[1]; set.seed(1)
w <- function(d, name) write.csv(na.omit(d), file.path(out, paste0(name, ".csv")), row.names=FALSE)
library(MASS)
w(Boston[, c("crim","zn","indus","chas","nox","rm","age","dis","rad","tax","ptratio","lstat","medv")], "boston")
w(data.frame(cpus[, c("syct","mmin","mmax","cach","chmin","chmax")], y=log(cpus$perf)), "cpus")
d <- as.data.frame(ggplot2::diamonds)[sample(53940, 1500), ]
w(data.frame(d[, c("carat","depth","table","x","y","z")], cut=as.integer(d$cut), color=as.integer(d$color),
  clarity=as.integer(d$clarity), price=log(d$price)), "diamonds")
m <- as.data.frame(ggplot2::mpg)
w(data.frame(displ=m$displ, year=m$year, cyl=m$cyl, four=as.integer(m$drv=="4"), front=as.integer(m$drv=="f"), hwy=m$hwy), "mpg")
w(quakes[, c("lat","long","mag","stations","depth")], "quakes")
w(airquality[, c("Solar.R","Wind","Temp","Month","Ozone")], "airquality")
a <- nlme::MathAchieve[sample(7185, 1500), ]
w(data.frame(minority=as.integer(a$Minority=="Yes"), male=as.integer(a$Sex=="Male"), ses=a$SES, mean=a$MEANSES, y=a$MathAch), "math")
"""
R_GAM = r"""
a <- commandArgs(TRUE); suppressMessages(library(mgcv)); d <- read.csv(a[1]); h <- read.csv(a[2])
x <- setdiff(names(d), "y"); k <- sapply(x, function(v) length(unique(d[[v]])))
f <- ifelse(k > 5, paste0("s(", x, ", k=", pmin(10, k - 1), ")"), x)[k > 1]
m <- gam(as.formula(paste("y ~", paste(f, collapse="+"))), data=d, method="REML", select=TRUE)
write.table(predict(m, h), a[3], row.names=FALSE, col.names=FALSE)
"""


def data(case):
    """X, y of a data set."""
    if case == "diabetes":
        from sklearn.datasets import load_diabetes
        return load_diabetes(return_X_y=True)
    if case in REAL:
        d = np.genfromtxt(os.path.join(CACHE, case + ".csv"), delimiter=",", skip_header=1)
        return d[:, :-1], d[:, -1]
    rng = np.random.default_rng(SIMULATED.index(case))
    n = 600
    x, e = rng.uniform(size=(n, {"friedman1": 10, "friedman2": 4, "friedman3": 4}.get(case, 5))), rng.normal(size=n)
    if case == "friedman1":
        return x, 10 * np.sin(math.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4] + e
    if case in ("friedman2", "friedman3"):
        z = np.column_stack([100 * x[:, 0], math.pi * (40 + 520 * x[:, 1]), x[:, 2], 1 + 10 * x[:, 3]])
        b = z[:, 1] * z[:, 2] - 1 / (z[:, 1] * z[:, 3])
        return z, np.hypot(z[:, 0], b) + 125 * e if case == "friedman2" else np.arctan(b / z[:, 0]) + 0.1 * e
    if case == "additive":
        f = np.exp(2 * x[:, 0]) / 2 + 2 * np.sin(math.pi * x[:, 1]) + 5 * (x[:, 2] - 0.5) ** 2
        return x, f + 0.5 * e
    if case == "linear":
        return x, x @ [3, -2, 1, 0, 0] + 0.5 * e
    if case == "product":
        return x, 8 * (x[:, 0] - 0.5) * (x[:, 1] - 0.5) + x[:, 2] + 0.3 * e
    return x, e


def gam(X, y, Xh):
    with tempfile.TemporaryDirectory() as d:
        names = ",".join(f"x{j}" for j in range(X.shape[1]))
        np.savetxt(f"{d}/a.csv", np.column_stack([X, y]), delimiter=",", header=names + ",y", comments="")
        np.savetxt(f"{d}/h.csv", Xh, delimiter=",", header=names, comments="")
        open(f"{d}/g.R", "w").write(R_GAM)
        subprocess.run(["Rscript", f"{d}/g.R", f"{d}/a.csv", f"{d}/h.csv", f"{d}/p"], check=True, capture_output=True)
        return np.loadtxt(f"{d}/p")


def job(spec):
    torch.set_num_threads(1)
    case, s, arm = spec
    X, y = data(case)
    order = np.random.default_rng([s, 7]).permutation(len(y))
    a, h = np.split(order, [int(0.8 * len(y))])
    out, tic = {"case": case, "s": s, "arm": arm}, time.time()
    if arm == "grown":
        m = Twist().fit(X[a], y[a])
        f, out["units"] = m.predict(X[h]), m.hidden[0]
    elif arm in ("penalty", "16-8 Adam"):
        kw = dict(hidden=(16,), optimizer="rprop", unit_penalty=1.0) if arm == "penalty" else dict(hidden=(16, 8))
        m = Twist(n_restarts=10, **kw).fit(X[a], y[a])
        f = m.predict(X[h])
    elif arm == "gam":
        f = gam(X[a], y[a], X[h])
    else:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        m = LinearRegression() if arm == "linear" else RandomForestRegressor(500, min_samples_leaf=3, max_features=1 / 3, random_state=0)
        f = m.fit(X[a], y[a]).predict(X[h])
    return dict(out, holdout=float(np.sqrt(np.mean((f - y[h]) ** 2)) / np.std(y[a])), seconds=time.time() - tic)


def run(workers):
    os.makedirs(CACHE, exist_ok=True)
    open(os.path.join(CACHE, "data.R"), "w").write(R_DATA)
    subprocess.run(["Rscript", os.path.join(CACHE, "data.R"), CACHE], check=True, capture_output=True)
    res = json.load(open(FILE)) if os.path.exists(FILE) else []
    done = {(q["case"], q["s"], q["arm"]) for q in res}
    jobs = [(c, s, a) for a in ARMS for s in range(10) for c in REAL + SIMULATED if (c, s, a) not in done]
    with Pool(workers) as pool:
        for x in pool.imap_unordered(job, jobs, chunksize=1):
            res.append(x)
            json.dump(res, open(FILE + ".tmp", "w"))
            os.replace(FILE + ".tmp", FILE)


def summary():
    from scipy.stats import t as student
    q = {(r["case"], r["s"], r["arm"]): r for r in json.load(open(FILE))}
    print("holdout RMSE in sds of y\n| data | " + " | ".join(ARMS) + " | units grown | seconds: grown | penalty | 16-8 |\n" + "|---" * (5 + len(ARMS)) + "|")
    for c in REAL + SIMULATED:
        sec = lambda a: np.mean([q[c, s, a]["seconds"] for s in range(10)])  # noqa: E731
        print(f"| {c} | " + " | ".join(f"{N.gm([q[c, s, a]['holdout'] for s in range(10)]):.3f}" for a in ARMS) + " | "
              + " ".join(str(q[c, s, "grown"]["units"]) for s in range(10)) + f" | {sec('grown'):.1f} | {sec('penalty'):.0f} | {sec('16-8 Adam'):.0f} |")
    for name, cases in (("real", REAL), ("simulated", SIMULATED), ("all", REAL + SIMULATED)):
        for a in ARMS[1:]:
            v = np.array([np.mean([math.log(q[c, s, "grown"]["holdout"] / q[c, s, a]["holdout"]) for s in range(10)]) for c in cases])
            h = student.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
            print(f"{name}: grown to {a}: {math.exp(v.mean()):.3f} ({math.exp(v.mean() - h):.3f} to {math.exp(v.mean() + h):.3f}), "
                  f"better on {np.sum(v < 0)} of {len(v)}")


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else summary()
