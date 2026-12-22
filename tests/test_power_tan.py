# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""warp="power" against warp="tan" in experiments/electricity, on synthetic numbers only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiments" / "electricity"))
import common                                           # noqa: E402
import power_tan                                        # noqa: E402
import run_experiment                                   # noqa: E402

SETS = [(f, s) for f in common.FREQS for s in common.SCHEMES]
P = power_tan.PREFIX
STAT = P + "Diebold-Mariano statistic, tan minus power"


def value(res, variable, **cond):
    hits = [r["value"] for r in res if r["variable"] == variable
            and all(r["conditions"].get(k) == v for k, v in cond.items())]
    assert len(hits) == 1, (variable, cond, len(hits))
    return hits[0]


def frame(methods, series=("A", "B"), n=8, seeds=(1, 2), seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"method": m, "series": s, "freq": f, "scheme": h, "origin": f"{h[0]}{o + 1:02d}", "seed": sd,
             "rmsse": 1 + rng.random(), "rmse": 1 + rng.random(), "failed": False}
            for m in methods for f, h in SETS for s in series for o in range(n) for sd in seeds]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("q", [0, 1, 2])
def test_dm_against_direct_formula(q):
    d = np.random.default_rng(3).normal(0.2, 1, 12)
    n = len(d)
    # Newey-West as a quadratic form in the deviations; HLN factor written with q = h - 1
    dev = d - np.mean(d)
    total = 0.0
    for i in range(n):
        for j in range(n):
            if abs(i - j) <= q:
                total += (q + 1 - abs(i - j)) / (q + 1) * dev[i] * dev[j]
    se = np.sqrt(total) / n
    stat = np.mean(d) / se * np.sqrt((n - 1 - 2 * q + q * (q + 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(stat), n - 1))
    np.testing.assert_allclose(power_tan.dm_test(d, q), (stat, p), rtol=1e-10)
    if q == 0:                                          # the factor turns it into the paired t test
        np.testing.assert_allclose(power_tan.dm_test(d, 0), stats.ttest_1samp(d, 0), rtol=1e-10)


def test_dm_missing_when_all_equal():
    assert power_tan.dm_test(np.full(12, 0.1), 1) is None


def test_holm_by_hand():
    # sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 = 0.02, 0.03, 0.06, 0.04 -> 0.06 (monotone)
    np.testing.assert_allclose(power_tan.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(power_tan.holm([0.5, 0.9]), [1, 1])


def test_lags_from_the_origins():
    data = {f: {s: (pd.date_range("2010-01-01", "2012-12-31 23:00", freq=u), None) for s in ("GEF14", "ME")}
            for f, u in (("hourly", "h"), ("daily", "D"))}
    def lags(series):
        return [power_tan.set_lags(data, series, f, s) for f, s in SETS]
    assert SETS == [("hourly", "weekly"), ("hourly", "monthly"), ("daily", "weekly"), ("daily", "monthly")]
    assert lags(["GEF14", "ME"]) == [0, 1, 1, 1]        # the gap month of GEFCom2017-D overlaps
    assert lags(["GEF14"]) == [0, 0, 1, 0]


def test_regret_and_dropped_pairs_by_hand():
    df = frame(["twistts", "twistts_tan"], series=("A",), n=4, seeds=(1, 2))
    df["rmsse"] = np.where(df.method == "twistts", 1.0, 1.25)
    daily = (df.freq == "daily") & (df.method == "twistts_tan")
    df.loc[daily, "rmsse"] = 0.8
    # a failed fit is left out with its partner, whatever the error of its fallback
    bad = (df.freq == "daily") & (df.scheme == "weekly") & (df.origin == "w02") & (df.seed == 1) & daily
    df.loc[bad, ["rmsse", "failed"]] = [99.0, True]
    res = power_tan.compare_pair(df, "twistts", "twistts_tan", dict.fromkeys(SETS, 0))
    # regret of tan 1.25, 1.25, 1, 1; of power 1, 1, 1.25, 1.25
    for m in ("twistts", "twistts_tan"):
        assert value(res, P + "maximum regret over the cells", method=m) == pytest.approx(1.25)
        assert value(res, P + "mean regret over the cells", method=m) == pytest.approx(1.125)
    assert value(res, P + "ratio of the mean RMSSE, tan to power", series="A", frequency="daily",
                 **{"horizon set": "weekly"}) == pytest.approx(0.8)
    assert value(res, P + "number of cells (series x frequency x horizon set)") == 4
    assert value(res, P + "pairs of forecasts dropped (an arm failed or is missing), all sets") == 1
    assert value(res, P + "number of sets with a Diebold-Mariano test") == 0      # every d_o is equal
    assert not any(r["variable"] == STAT for r in res)


def test_origin_without_a_pair_gives_no_test():
    df = frame(["twistts", "twistts_tan"])
    lost = (df.freq == "daily") & (df.scheme == "weekly") & (df.origin == "w03") & (df.method == "twistts")
    df.loc[lost, "failed"] = True
    res = power_tan.compare_pair(df, "twistts", "twistts_tan", dict.fromkeys(SETS, 1))
    c = {"frequency": "daily", "horizon set": "weekly"}
    assert value(res, P + "number of origins without a pair (if any, the Diebold-Mariano test is missing)", **c) == 1
    assert sum(r["variable"] == STAT for r in res) == 3
    assert not any(r["variable"] == STAT and r["conditions"]["frequency"] == "daily"
                   and r["conditions"]["horizon set"] == "weekly" for r in res)


def test_tan_methods_leave_the_other_results_unchanged():
    base = ["snaive", "twistts", "lr", "twistglobal"]
    df = frame(base + ["twistts_tan", "twistglobal_tan"])
    steps = df.assign(lead=1, e2=df.rmsse ** 2)
    without = ~df.method.isin(["twistts_tan", "twistglobal_tan"])
    for run in (lambda d, s: run_experiment.evaluate_q2(d, s), lambda d, s: run_experiment.evaluate_q3(d)):
        alone, with_tan = run(df[without], steps[without]), run(df, steps)
        kept = [r for r in with_tan if not str(r["conditions"].get("method", "")).endswith("_tan")]
        assert kept == alone
        extra = {r["variable"] for r in with_tan if r not in kept}
        assert extra and not any("rank" in v or "ratio" in v for v in extra)


def test_whole_script_on_cached_synthetic_forecasts(tmp_path, monkeypatch):
    """Q3 from forecast files written here (nothing is fitted): both pairs, statistic recomputed."""
    rng = np.random.default_rng(1)
    times = {"hourly": pd.date_range("2010-01-01", "2011-12-31 23:00", freq="h"),
             "daily": pd.date_range("2010-01-01", "2011-12-31", freq="D")}
    data = {f: {z: (t, rng.normal(size=len(t))) for z in common.GEF17} for f, t in times.items()}
    methods = ["twistts", "twistts_tan", "twistglobal", "twistglobal_tan"]
    for f, h in SETS:
        for o in common.origins("ME", times[f], f, h, 4):
            for m in methods:
                for sd in common.seeds()[:2]:
                    rec = {"failed": False, "cpu_seconds": 1.0, "info": {}}
                    fc = {z: rng.normal(size=o["H"]).tolist() for z in common.GEF17}
                    names = {"GEF17": fc} if m in common.GLOBAL else fc
                    for s, x in names.items():
                        run_experiment._write(run_experiment.out_path(tmp_path, m, s, f, h, o["label"], sd),
                                              dict(rec, forecast=x))
    monkeypatch.setattr(run_experiment, "load",
                        lambda files: data["daily" if "_daily" in files[0] else "hourly"])
    monkeypatch.delenv("CLAIMSET_RESULTS", raising=False)
    monkeypatch.setenv("CLAIMSET_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--question", "Q3", "--data", "x_hourly.csv", "--cache",
                                      str(tmp_path), "--max-origins", "4", "--seeds", "2", "--methods", *methods])
    run_experiment.main()
    res = json.loads((tmp_path / "results_Q3.json").read_text())
    df = pd.read_csv(tmp_path / "rmsse_per_origin_Q3.csv")
    assert not df.failed.any()
    for power, tan in common.TAN_PAIRS:
        pair = f"{tan} against {power}"
        assert value(res, P + "number of cells (series x frequency x horizon set)", pair=pair) == 40
        w = df[(df.freq == "daily") & (df.scheme == "monthly")].pivot_table(index="origin", columns="method", values="rmsse")
        got = value(res, STAT, pair=pair, frequency="daily", **{"horizon set": "monthly"})
        assert got == pytest.approx(power_tan.dm_test(w[tan] - w[power], 1)[0])


def test_twistglobal_tan_task_uses_the_tan_warp(monkeypatch):
    import twist
    seen = []

    class Stub:
        diagnostics_ = {}

        def __init__(self, **kw):
            seen.append(kw)

        def fit(self, *a):
            return self

        def predict(self, t, s):
            return np.zeros(len(t))

    monkeypatch.setattr(twist, "TwistGlobal", Stub)
    from methods import GLOBAL_METHODS
    for m in common.GLOBAL:
        GLOBAL_METHODS[m]([("ME", np.arange(5.0), np.ones(5))], np.arange(5.0, 7), "daily", seed=7)
    assert seen[1] == dict(seen[0], warp="tan") and seen[0]["warp"] == "power"
    assert not {"twistts_tan", "twistglobal_tan"} & set(common.METHODS_Q2 + common.METHODS_Q3)
