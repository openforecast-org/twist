# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Evaluation of experiments/electricity (missing forecasts, comparisons of two methods), on synthetic numbers only."""
import hashlib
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
P = "power against tan: "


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


def compare(df, unit=None):
    return power_tan.compare_pair(df, "twistts", "twistts_tan", "power", "tan", unit)


def cond(freq, scheme):
    return {"frequency": freq, "horizon set": scheme}


def test_wilcoxon_by_hand():
    # the zero is dropped; ranks of |d|: 1 2 3 4 5, the negative one is 0.2 (rank 2), so W- = 2, W+ = 13.
    # subsets of {1..5} with sum <= 2: {}, {1}, {2}: p = 2 * 3 / 32
    d = [0.1, -0.2, 0.3, 0.0, 0.4, 0.5]
    assert power_tan.wilcoxon_test(d) == (2.0, pytest.approx(6 / 32), True)
    # Walsh averages of (0, 1, 5): 0, 0.5, 1, 2.5, 3, 5 -> 1.75
    assert power_tan.hodges_lehmann([5.0, 0.0, 1.0]) == pytest.approx(1.75)
    assert power_tan.wilcoxon_test([0.0, 0.0]) is None and power_tan.wilcoxon_test([]) is None


def test_wilcoxon_is_exact_above_50_pairs():
    n = 52                                              # the number of weekly origins
    d = np.random.default_rng(5).normal(0.2, 1, n)
    counts = np.zeros(n * (n + 1) // 2 + 1)             # subsets of {1..n} by their sum
    counts[0] = 1
    for r in range(1, n + 1):
        counts[r:] = counts[r:] + counts[:-r]
    ranks = stats.rankdata(np.abs(d))
    w = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    got = power_tan.wilcoxon_test(d)
    assert got == (w, pytest.approx(2 * counts[:int(w) + 1].sum() / 2.0 ** n), True)
    assert not power_tan.wilcoxon_test(np.repeat([0.1, -0.2, 0.3], 20))[2]      # ties: not exact


def test_holm_by_hand():
    # sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 = 0.02, 0.03, 0.06, 0.04 -> 0.06 (monotone)
    np.testing.assert_allclose(power_tan.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(power_tan.holm([0.5, 0.9]), [1, 1])


def test_regret_with_failures_by_hand():
    df = frame(["twistts", "twistts_tan"], n=2)
    df["rmsse"] = np.where(df.method == "twistts", 1.0, 1.25)
    tan, daily, a = df.method == "twistts_tan", df.freq == "daily", df.series == "A"
    df.loc[daily & tan, "rmsse"] = 0.8
    weekly = df.scheme == "weekly"
    # origin 1 of A, daily weekly: power would be 9, but tan is NA: the origin is left out of both
    o1 = a & daily & weekly & (df.origin == "w01")
    df.loc[o1, "rmsse"] = np.where(tan[o1], np.nan, 9.0)
    df.loc[~a & (df.freq == "hourly") & ~tan, "rmsse"] = np.nan      # two cells without power
    res = compare(df)
    # cells left: A hourly x 2 (power 1, tan 1.25), A and B daily x 2 (power 1.25, tan 1)
    assert value(res, P + "number of cells (series x frequency x horizon set)") == 6
    assert value(res, P + "number of cells skipped (no origin where both methods have a forecast)") == 2
    assert value(res, P + "series x origins dropped (a method is NA), all sets") == 5
    assert value(res, P + "maximum regret over the cells", method="twistts") == pytest.approx(1.25)
    assert value(res, P + "mean regret over the cells", method="twistts") == pytest.approx((2 + 4 * 1.25) / 6)
    assert value(res, P + "mean regret over the cells", method="twistts_tan") == pytest.approx((2 * 1.25 + 4) / 6)
    assert value(res, P + "ratio of the mean RMSSE, tan to power", series="A",
                 **cond("daily", "weekly")) == pytest.approx(0.8)


def test_seed_mean_is_over_the_seeds_that_ran():
    df = frame(["twistts", "twistts_tan"], series=("A",), n=3)
    df["rmsse"] = np.where(df.method == "twistts", 1.0, np.where(df.seed == 1, 2.0, 4.0))
    lost = (df.method == "twistts_tan") & (df.freq == "daily") & (df.scheme == "weekly") & (df.seed == 2)
    df.loc[lost, "rmsse"] = np.nan
    res = compare(df)
    v = P + "mean RMSSE difference, tan minus power"
    assert value(res, v, **cond("daily", "weekly")) == pytest.approx(1)
    assert value(res, v, **cond("daily", "monthly")) == pytest.approx(2)
    assert value(res, P + "series x origins dropped (a method is NA), all sets") == 0


@pytest.mark.parametrize("unit", ["origin", "cell"])
def test_pairing_units_and_holm(unit):
    df = frame(["twistts", "twistts_tan"], n=8)
    bad = (df.freq == "daily") & (df.scheme == "weekly") & (df.method == "twistts")
    df.loc[bad & (df.series == "A") & (df.origin == "w03"), "rmsse"] = np.nan    # B stays at w03
    df.loc[bad & (df.origin == "w05"), "rmsse"] = np.nan                         # nobody at w05
    res = compare(df, unit)
    p = []
    for f, h in SETS:
        by = {}                                         # origin -> differences of its series
        for o in range(1, 9):
            for s in ("A", "B"):
                r = df[(df.freq == f) & (df.scheme == h) & (df.series == s) & (df.origin == f"{h[0]}{o:02d}")]
                x, y = (r[r.method == m].rmsse.mean() for m in ("twistts", "twistts_tan"))
                if np.isfinite(x) and np.isfinite(y):
                    by.setdefault(o, []).append(y - x)
        d = np.array([np.mean(v) for v in by.values()] if unit == "origin" else sum(by.values(), []))
        c = cond(f, h)
        lost = (f, h) == ("daily", "weekly")
        assert value(res, P + "number of pairs", **c, **{"pairing unit": unit}) == len(d) \
            == {("origin", False): 8, ("origin", True): 7, ("cell", False): 16, ("cell", True): 13}[unit, lost]
        assert value(res, P + "series x origins dropped (a method is NA)", **c) == 3 * lost
        assert value(res, P + "number of origins without a pair", **c) == lost
        assert value(res, P + "share of pairs where power is better", **c) == np.mean(d > 0)
        assert value(res, P + "Hodges-Lehmann estimate of the RMSSE difference, tan minus power", **c) \
            == pytest.approx(np.median([(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i + 1)]))
        p.append(stats.wilcoxon(d).pvalue)
        assert value(res, P + "Wilcoxon p-value, two-sided", **c) == pytest.approx(p[-1])
    for (f, h), a in zip(SETS, power_tan.holm(p)):
        assert value(res, P + "Wilcoxon p-value, Holm-adjusted over the four sets", **cond(f, h)) == pytest.approx(a)


def test_pairing_unit_default_and_unknown(monkeypatch):
    df = frame(["twistts", "twistts_tan"])
    assert power_tan.PAIR_UNIT == "cell" and compare(df) == compare(df, "cell")
    monkeypatch.setattr(power_tan, "PAIR_UNIT", "origin")
    assert compare(df) == compare(df, "origin")
    with pytest.raises(ValueError):
        compare(df, "series")


def test_not_computable_counts_as_one():
    df = frame(["twistts", "twistts_tan"], n=9)
    tan, f, h = df.method == "twistts_tan", df.freq, df.scheme
    df["rmsse"] = 1 + 0.01 * df.origin.str[1:].astype(int) * tan     # tan worse at all 9 origins: p = 2 / 2^9
    df.loc[(f == "hourly") & (h == "weekly"), "rmsse"] = 1.0         # only zero differences
    df.loc[(f == "daily") & (h == "weekly") & tan, "rmsse"] = np.nan   # no pairs
    res = compare(df, "origin")
    flag = P + "Wilcoxon test not computable (1: no pairs or only zero differences)"
    assert [value(res, flag, **cond(*c)) for c in SETS] == [1, 0, 1, 0]
    adj = [r["value"] for r in res if r["variable"] == P + "Wilcoxon p-value, Holm-adjusted over the four sets"]
    assert adj == pytest.approx([4 * 2 / 2 ** 9] * 2)                # factor 4: the missing tests count
    assert value(res, P + "number of sets with a computable Wilcoxon test") == 2
    assert value(res, P + "number of sets with Holm-adjusted p-value below 0.01") == 0
    assert value(res, P + "share of pairs where power is better", **cond("daily", "monthly")) == 1


EQ = {"tan": P + "equivalence test, one-sided Wilcoxon p-value (H0: tan worse by 1% or more)",
      "power": P + "equivalence test, one-sided Wilcoxon p-value (H0: power worse by 1% or more)",
      "p": P + "equivalence p-value, margin 1% (the larger of the two one-sided)",
      "exact": P + "equivalence p-value is exact (0: ties in a one-sided test, scipy's choice)",
      "none": P + "equivalence test not computable (1: no pairs or only zero differences in a one-sided test)",
      "computable": P + "number of sets with a computable equivalence test",
      "equivalent": P + "number of sets equivalent within 1% (equivalence p-value below 0.01)",
      "ratio": P + "Hodges-Lehmann estimate of the RMSSE ratio, tan to power"}


def test_equivalence_by_hand():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = x + [0.005, 0.05, -0.01, -0.02, 0.025]
    # y - 1.01 x: -0.005, 0.03, -0.04, -0.06, -0.025; ranks 1 3 4 5 2, W+ = 3.
    # subsets of {1..5} with sum <= 3: {}, {1}, {2}, {3}, {1, 2}: p = 5 / 32
    # x - 1.01 y: -0.01505, -0.0705, -0.0199, -0.0198, -0.07525: all negative, W+ = 0: p = 1 / 32
    assert power_tan.EQUIVALENCE_MARGIN == 0.01
    assert power_tan.equivalence_test(x, y) == (pytest.approx(5 / 32), pytest.approx(1 / 32), True)
    assert power_tan.equivalence_test(y, x) == (pytest.approx(1 / 32), pytest.approx(5 / 32), True)
    assert power_tan.equivalence_test([], []) is None
    assert power_tan.equivalence_test([0.0, 0.0], [0.0, 0.0]) is None
    assert power_tan.equivalence_test([1.0], [1.01]) is None         # zero in the first test only
    assert power_tan.equivalence_test([1.01], [1.0]) is None         # zero in the second test only


@pytest.mark.parametrize("shift, sets", [(1.0, 4), (1.05, 0), (1 / 1.05, 0)])
def test_equivalence_of_near_identical_and_shifted_arms(shift, sets):
    df = frame(["twistts", "twistts_tan"], n=20)
    tan = df.method == "twistts_tan"
    noise = np.random.default_rng(3).normal(0, 0.002, tan.sum())
    df.loc[tan, "rmsse"] = df[~tan].rmsse.to_numpy() * shift * (1 + noise)
    res = compare(df)
    assert value(res, EQ["computable"]) == 4 and value(res, EQ["equivalent"]) == sets
    for c in SETS:
        r = df[(df.freq == c[0]) & (df.scheme == c[1])].groupby(["series", "origin", "method"]).rmsse.mean().unstack()
        x, y = r["twistts"], r["twistts_tan"]
        p = [stats.wilcoxon(y - 1.01 * x, alternative="less").pvalue, stats.wilcoxon(x - 1.01 * y, alternative="less").pvalue]
        assert [value(res, EQ[k], **cond(*c)) for k in ("tan", "power")] == pytest.approx(p)
        assert value(res, EQ["p"], **cond(*c)) == pytest.approx(max(p))
        assert value(res, EQ["exact"], **cond(*c)) == 1 and value(res, EQ["none"], **cond(*c)) == 0
        assert value(res, EQ["ratio"], **cond(*c)) == pytest.approx(shift, abs=0.002)
    if shift != 1:                                      # the arm that is 5% worse is the one not cleared
        worse, better = ("tan", "power") if shift > 1 else ("power", "tan")
        assert all(value(res, EQ[worse], **cond(*c)) > 0.99 > 0.01 > value(res, EQ[better], **cond(*c)) for c in SETS)


def test_equivalence_not_computable_counts_as_one():
    df = frame(["twistts", "twistts_tan"], n=9)
    tan, f, h = df.method == "twistts_tan", df.freq, df.scheme
    df["rmsse"] = 1.0                                                # identical: equivalent
    df.loc[(f == "hourly") & (h == "weekly") & tan, "rmsse"] = 1.01  # only zeros in one of the two tests
    df.loc[(f == "daily") & (h == "weekly") & tan, "rmsse"] = np.nan   # no pairs
    res = compare(df)
    assert [value(res, EQ["none"], **cond(*c)) for c in SETS] == [1, 0, 1, 0]
    assert value(res, EQ["computable"]) == 2 and value(res, EQ["equivalent"]) == 2
    assert len([r for r in res if r["variable"] == EQ["p"]]) == 2
    assert value(res, EQ["exact"], **cond("hourly", "monthly")) == 0   # ties
    assert value(res, EQ["ratio"], **cond("hourly", "weekly")) == pytest.approx(1.01)


def test_missing_values_in_the_tables_and_the_friedman_test():
    df = frame(["snaive", "twistts", "lr"], n=6)
    sel = (df.freq == "daily") & (df.scheme == "weekly") & (df.method == "lr") & (df.series == "A")
    df.loc[sel & (df.origin == "w01"), ["rmsse", "rmse", "failed"]] = [np.nan, np.nan, True]       # both seeds
    df.loc[sel & (df.origin == "w02") & (df.seed == 1), ["rmsse", "rmse", "failed"]] = [np.nan, np.nan, True]
    all_lost = (df.freq == "hourly") & (df.scheme == "weekly") & (df.method == "lr")
    df.loc[all_lost, ["rmsse", "rmse", "failed"]] = [np.nan, np.nan, True]
    df["failed"] = df.failed.astype(bool)
    res = run_experiment.evaluate_q2(df, df.assign(lead=1, e2=df.rmsse ** 2))
    res += run_experiment.diagnostics(df.assign(warned=False, cpu=1.0))
    c = cond("daily", "weekly")
    wide = df[(df.freq == "daily") & (df.scheme == "weekly")].groupby(["series", "origin", "method"]).rmsse.mean().unstack()
    assert value(res, "RMSSE, mean over series and origins", method="lr", **c) == pytest.approx(np.nanmean(wide["lr"]))
    na = "number of NA (series x origins without a forecast from any seed)"
    assert value(res, na, method="lr", **c) == 1 and value(res, na, method="twistts", **c) == 0
    assert value(res, na, method="lr", **cond("hourly", "weekly")) == 12
    assert value(res, "forecast failures (fits without a forecast, recorded as NA)", method="lr", **c) == 3
    full = wide.dropna()
    n, lost = "number of blocks (series x origins) in the Friedman test", \
        "number of blocks dropped from the Friedman test (a ranked method is NA)"
    assert (value(res, n, **c), value(res, lost, **c)) == (11, 1) and len(full) == 11
    assert value(res, "Friedman test p-value", **c) == pytest.approx(
        stats.friedmanchisquare(*full.to_numpy().T).pvalue)
    # no complete block: no test, counted as p = 1 in the Holm adjustment (three tests, factor 4)
    assert (value(res, n, **cond("hourly", "weekly")), value(res, lost, **cond("hourly", "weekly"))) == (0, 12)
    raw = [r["value"] for r in res if r["variable"] == "Friedman test p-value"]
    adj = [r["value"] for r in res if r["variable"] == "Friedman test p-value, Holm-adjusted over the four tests"]
    assert len(raw) == 3 and adj == pytest.approx(power_tan.holm(raw + [1.0])[:3])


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


NINE = list(common.METHODS_Q2)
STATS = {"mean": np.nanmean, "median": np.nanmedian, "first quartile": lambda x: np.nanquantile(x, 0.25),
         "third quartile": lambda x: np.nanquantile(x, 0.75)}
FOUR = "over series, origins and the four sets"


def experiment(methods, series, n=5):
    """frame() with seed 0 only for the methods without seeds, as in the experiment, and NA: adam
    without a forecast at VIC w02 and ME w03 (daily), one seed of twistts lost at NH w01 (daily)."""
    df = frame(methods, series=series, n=n)
    fixed = ~df.method.isin(common.STOCHASTIC)
    df = df[~fixed | (df.seed == 1)].copy()
    df.loc[~df.method.isin(common.STOCHASTIC), "seed"] = 0
    weekly = (df.freq == "daily") & (df.scheme == "weekly")
    lost = weekly & (((df.method == "adam") & ((df.series == "VIC") & (df.origin == "w02")
                                               | (df.series == "ME") & (df.origin == "w03")))
                     | (df.method == "twistts") & (df.series == "NH") & (df.origin == "w01") & (df.seed == 1))
    df.loc[lost, ["rmsse", "rmse"]] = np.nan
    return df


@pytest.mark.parametrize("question", ["Q2", "Q3"])
def test_summary_tables_per_set_and_pooled(question):
    if question == "Q2":
        methods, zone = NINE + ["twistts_tan"], {}
        df = experiment(methods, common.SERIES)
        res = run_experiment.evaluate_q2(df, df.assign(lead=1, e2=df.rmsse ** 2))
        res += run_experiment.diagnostics(df.assign(warned=False, cpu=1.0))
        na = "number of NA (series x origins without a forecast from any seed)"
    else:
        methods, zone = NINE + ["twistts_tan", "twistglobal", "twistglobal_tan"], {"zone": "all ten"}
        df = experiment(methods, common.GEF17)
        res = run_experiment.evaluate_q3(df)
        na = "number of NA (no forecast from any seed) over series and origins"
    lost = 2 if question == "Q2" else 1                 # VIC is not one of the ten zones
    for m in methods:
        every = []
        for f, h in SETS:
            r = df[(df.method == m) & (df.freq == f) & (df.scheme == h)]
            x = r.groupby(["series", "origin"]).rmsse.mean().to_numpy()
            every.append(x)
            for name, stat in STATS.items():
                assert value(res, f"RMSSE, {name} over series and origins", method=m, **zone, **cond(f, h)) \
                    == pytest.approx(stat(x))
            assert value(res, na, method=m, **zone, **cond(f, h)) == lost * (m == "adam" and (f, h) == ("daily", "weekly"))
        for name, stat in STATS.items():
            assert value(res, f"RMSSE, {name} {FOUR}", method=m, **zone) == pytest.approx(stat(np.concatenate(every)))
        assert value(res, f"number of NA (no forecast from any seed) {FOUR}", method=m, **zone) == lost * (m == "adam")


def test_ranking_on_the_ten_zones():
    df = experiment(NINE + ["twistts_tan", "twistglobal", "twistglobal_tan"], common.GEF17)
    res = run_experiment.evaluate_q3(df)
    ten, p = NINE + ["twistglobal"], []
    assert {r["conditions"]["method"] for r in res if "rank" in r["variable"]
            and "method" in r["conditions"]} == set(ten)
    for f, h in SETS:
        c = {"zone": "all ten", **cond(f, h)}
        sub = df[(df.freq == f) & (df.scheme == h) & df.method.isin(ten)]
        wide = sub.groupby(["series", "origin", "method"]).rmsse.mean().unstack()[ten].dropna()
        dropped = int((f, h) == ("daily", "weekly"))
        assert len(wide) == 50 - dropped
        assert value(res, "number of blocks (series x origins) in the Friedman test", **c) == len(wide)
        assert value(res, "number of blocks dropped from the Friedman test (a ranked method is NA)", **c) == dropped
        ranks = wide.rank(axis=1).mean()
        cd = value(res, "Nemenyi critical difference of mean ranks", **c)
        # q(0.01; 10 groups, infinite degrees of freedom) = 5.157 (tables of the studentized range)
        assert cd == pytest.approx(5.157 / np.sqrt(2) * np.sqrt(10 * 11 / (6 * len(wide))), rel=1e-3)
        for m in ten:
            assert value(res, "mean rank of RMSSE", method=m, **c) == pytest.approx(ranks[m])
            if m != "twistts":
                assert value(res, "mean rank difference, method minus TwistTS, over the Nemenyi critical difference",
                             method=m, **c) == pytest.approx((ranks[m] - ranks["twistts"]) / cd)
        p.append(stats.friedmanchisquare(*wide.to_numpy().T).pvalue)
        assert value(res, "Friedman test p-value", **c) == pytest.approx(p[-1])
    for (f, h), a in zip(SETS, power_tan.holm(p)):
        assert value(res, "Friedman test p-value, Holm-adjusted over the four tests", zone="all ten", **cond(f, h)) \
            == pytest.approx(a)


def test_other_methods_leave_the_ratios_of_q3_unchanged():
    # methods without seeds have seed 0 only: they must not add rows to the ratio's counts
    df = experiment(NINE + ["twistts_tan", "twistglobal", "twistglobal_tan"], common.GEF17)
    alone = run_experiment.evaluate_q3(df[df.method.isin(common.METHODS_Q3)])
    ratios = [[r for r in res if "atio" in r["variable"]] for res in (run_experiment.evaluate_q3(df), alone)]
    assert ratios[0] == ratios[1] and len(ratios[0]) == 4 * 12
    assert value(alone, "zones x origins x seeds left out of the RMSE ratio (a method is NA)", **cond("daily", "weekly")) == 1
    assert not any("rank" in r["variable"] or "Friedman" in r["variable"] for r in alone)


def test_ranking_of_the_nine_methods_is_that_of_version_0_34_2():
    df = frame(NINE + ["twistts_tan"], series=common.SERIES, n=5)
    df.loc[(df.method == "adam") & (df.series == "VIC") & (df.origin == "w02"), ["rmsse", "rmse"]] = np.nan
    res = run_experiment.evaluate_q2(df, df.assign(lead=1, e2=df.rmsse ** 2))
    # computed with run_experiment.py of 0.34.2 on this frame: critical difference, mean ranks (order of NINE)
    old = {("hourly", "weekly"): (1.810318726322497, [5.6271186441, 4.9152542373, 4.3559322034, 4.7966101695, 4.8813559322,
                                                      5.0508474576, 5.0338983051, 5.0677966102, 5.2711864407]),
           ("hourly", "monthly"): (1.7951693493073784, [5.6166666667, 5.3, 4.6333333333, 4.5166666667, 5.2666666667,
                                                        4.7333333333, 4.8333333333, 5.2166666667, 4.8833333333]),
           ("daily", "weekly"): (1.810318726322497, [5.2881355932, 4.8474576271, 4.7796610169, 5.0, 5.3050847458,
                                                     5.2033898305, 4.2203389831, 5.0677966102, 5.2881355932]),
           ("daily", "monthly"): (1.7951693493073784, [5.3166666667, 4.1666666667, 5.1, 4.65, 5.4666666667,
                                                       4.7833333333, 5.1166666667, 5.2, 5.2])}
    for s, (cd, ranks) in old.items():
        assert value(res, "Nemenyi critical difference of mean ranks", **cond(*s)) == pytest.approx(cd)
        assert [value(res, "mean rank of RMSSE", method=m, **cond(*s)) for m in NINE] == pytest.approx(ranks)
        assert value(res, "number of blocks dropped from the Friedman test (a ranked method is NA)", **cond(*s)) \
            == (s[1] == "weekly")
    assert sum(r["variable"] == "mean rank of RMSSE" for r in res) == 4 * 9
    assert value(res, "Friedman test p-value, Holm-adjusted over the four tests", **cond("daily", "monthly")) \
        == pytest.approx(0.9825060509123309)


def test_tasks_of_q2_cover_the_12_series_by_default():
    from types import SimpleNamespace
    times = {"hourly": pd.date_range("2010-01-01", "2011-12-31 23:00", freq="h"),
             "daily": pd.date_range("2010-01-01", "2011-12-31", freq="D")}
    data = {f: {s: (t, np.zeros(len(t))) for s in common.SERIES} for f, t in times.items()}
    args = SimpleNamespace(question="Q2", methods=None, series=None, seeds=1, max_origins=1)
    tasks = run_experiment.build_tasks(data, args)
    assert {t["series"] for t in tasks} == set(common.SERIES) and len(tasks) == 4 * 9 * 12


def test_whole_script_on_cached_synthetic_forecasts(tmp_path, monkeypatch):
    """Q3 from forecast files written here (nothing is fitted): the three comparisons with
    failed and missing fits, recomputed from the RMSSE per origin."""
    rng = np.random.default_rng(1)
    times = {"hourly": pd.date_range("2010-01-01", "2011-12-31 23:00", freq="h"),
             "daily": pd.date_range("2010-01-01", "2011-12-31", freq="D")}
    data = {f: {z: (t, rng.normal(size=len(t))) for z in common.GEF17} for f, t in times.items()}
    methods = ["twistts", "twistts_tan", "twistglobal", "twistglobal_tan"]
    for f, h in SETS:
        for o in common.origins("ME", times[f], f, h, 4):
            for m in methods:
                for sd in common.seeds()[:2]:
                    ok = not (m == "twistglobal" and f == "daily" and h == "monthly" and o["label"] == "m10")
                    rec = {"failed": not ok, "cpu_seconds": 1.0, "info": {}}
                    fc = {z: rng.normal(size=o["H"]).tolist() for z in common.GEF17}
                    names = {"GEF17": fc} if m in common.GLOBAL else fc
                    for s, x in names.items():
                        run_experiment._write(run_experiment.out_path(tmp_path, m, s, f, h, o["label"], sd),
                                              dict(rec, forecast=x if ok else None))
    sd = common.seeds()[0]                              # one file missing, the other seed stays
    run_experiment.out_path(tmp_path, "twistts", "ME", "daily", "monthly", "m11", sd).unlink()
    monkeypatch.setattr(run_experiment, "build_tasks", lambda data, args: [])      # nor fit it
    monkeypatch.setattr(run_experiment, "load",
                        lambda files: data["daily" if "_daily" in files[0] else "hourly"])
    monkeypatch.delenv("CLAIMSET_RESULTS", raising=False)
    monkeypatch.setenv("CLAIMSET_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--question", "Q3", "--data", "x_hourly.csv", "--cache",
                                      str(tmp_path), "--max-origins", "4", "--seeds", "2", "--methods", *methods])
    run_experiment.main()
    res = json.loads((tmp_path / "results_Q3.json").read_text())
    df = pd.read_csv(tmp_path / "rmsse_per_origin_Q3.csv")
    assert df.rmsse.isna().equals(df.failed) and df.failed.sum() == 10 * 2 + 1 and df.missing.sum() == 1
    c = cond("daily", "monthly")
    na = "number of NA (series x origins without a forecast from any seed)"
    assert value(res, na, method="twistglobal", **c) == 10 and value(res, na, method="twistts", **c) == 0
    assert value(res, "zones x origins x seeds left out of the RMSE ratio (a method is NA)", **c) == 21
    sub = df[(df.freq == "daily") & (df.scheme == "monthly")]
    w = sub.groupby(["series", "origin", "method"]).rmsse.mean().unstack()
    for first, second, a, b in power_tan.COMPARISONS:
        pre, pair = f"{a} against {b}: ", f"{first} against {second}"
        assert value(res, pre + "number of cells (series x frequency x horizon set)", pair=pair) == 40
        assert value(res, pre + "number of pairs", pair=pair, **c) == 10 * (4 - (first == "twistglobal"))
        d = (w[second] - w[first]).dropna()
        assert value(res, pre + "Wilcoxon p-value, two-sided", pair=pair, **c) == pytest.approx(stats.wilcoxon(d).pvalue)
    assert {r["conditions"]["pair"] for r in res if r["variable"].startswith("global against local: ")} \
        == {"twistglobal against twistts"}
    # TwistTS, power against tan, on the ten zones is told apart from the one on 12 series (Q2)
    zones = {r["conditions"]["pair"] for r in res if "pair" in r["conditions"] and r["conditions"].get("zone") == "all ten"}
    assert zones == {"twistts against twistts_tan"}
    # the default methods of Q3 give the comparison of TwistGlobal with TwistTS alone, with the same values
    monkeypatch.setattr(sys, "argv", sys.argv[:sys.argv.index("--methods")])
    run_experiment.main()
    alone = [r for r in json.loads((tmp_path / "results_Q3.json").read_text()) if "pair" in r["conditions"]]
    assert alone == [r for r in res if r["variable"].startswith("global against local: ")]


MARGINS = [("hourly", "freq"), ("daily", "freq"), ("weekly", "scheme"), ("monthly", "scheme")]
M = "pooled over two sets: "


def marginal(r):
    return M in r["variable"]


@pytest.mark.parametrize("question", ["Q2", "Q3"])
def test_marginal_summaries_and_rankings(question):
    if question == "Q2":
        ranked, tan, zone = NINE, ["twistts_tan"], {}
        df = experiment(NINE + tan, common.SERIES, n=3)
        res = run_experiment.evaluate_q2(df, df.assign(lead=1, e2=df.rmsse ** 2))
    else:
        ranked, tan, zone = NINE + ["twistglobal"], ["twistts_tan", "twistglobal_tan"], {"zone": "all ten"}
        df = experiment(ranked + tan, common.GEF17, n=3)
        res = run_experiment.evaluate_q3(df)
    p, n_series, lost = [], df.series.nunique(), 2 if question == "Q2" else 1
    for level, column in MARGINS:
        c = {"margin": level, **zone}
        wide = df[df[column] == level].groupby(["freq", "scheme", "series", "origin", "method"]).rmsse.mean().unstack()
        assert len(wide) == 2 * 3 * n_series            # a block per series, origin and set
        dropped = lost * (level in ("daily", "weekly"))
        for m in ranked + tan:
            for name, stat in STATS.items():
                assert value(res, f"{M}RMSSE, {name} over series and origins", method=m, **c) == pytest.approx(stat(wide[m]))
            assert value(res, M + "number of NA (no forecast from any seed) over series and origins", method=m, **c) \
                == dropped * (m == "adam")
        full = wide[ranked].dropna()
        assert value(res, M + "number of blocks (series x origins) in the Friedman test", **c) == len(full)
        assert value(res, M + "number of blocks dropped from the Friedman test (a ranked method is NA)", **c) == dropped
        test = stats.friedmanchisquare(*full.to_numpy().T)
        p.append(test.pvalue)
        assert value(res, M + "Friedman test p-value", **c) == pytest.approx(test.pvalue)
        assert value(res, M + "Friedman test statistic", **c) == pytest.approx(test.statistic)
        k, ranks = len(ranked), full.rank(axis=1).mean()
        cd = stats.studentized_range.ppf(0.99, k, 1e7) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * len(full)))
        assert value(res, M + "Nemenyi critical difference of mean ranks", **c) == pytest.approx(cd)
        assert [value(res, M + "mean rank of RMSSE", method=m, **c) for m in ranked] == pytest.approx(ranks[ranked].tolist())
        over = [value(res, M + "mean rank difference, method minus TwistTS, over the Nemenyi critical difference",
                      method=m, **c) for m in ranked if m != "twistts"]
        assert over == pytest.approx([(ranks[m] - ranks["twistts"]) / cd for m in ranked if m != "twistts"])
    for (level, _), a in zip(MARGINS, power_tan.holm(p)):
        assert value(res, M + "Friedman test p-value, Holm-adjusted over the four margins", margin=level, **zone) \
            == pytest.approx(a)


@pytest.mark.parametrize("unit", ["origin", "cell"])
def test_marginal_tests_of_two_methods(unit):
    df = frame(["twistts", "twistts_tan"], n=6)
    bad = (df.freq == "daily") & (df.scheme == "weekly") & (df.method == "twistts")
    df.loc[bad & (df.origin == "w05"), "rmsse"] = np.nan
    res, p = compare(df, unit), []
    q = P + M
    for level, column in MARGINS:
        c = {"margin": level}
        w = df[df[column] == level].groupby(["freq", "scheme", "series", "origin", "method"]).rmsse.mean().unstack()
        used = w.dropna()
        if unit == "origin":
            used = used.groupby(["freq", "scheme", "origin"]).mean()       # within a set, never over two
        x, y = used["twistts"].to_numpy(), used["twistts_tan"].to_numpy()
        lost = level in ("daily", "weekly")
        assert value(res, q + "number of pairs", **c, **{"pairing unit": unit}) == len(x) \
            == (24 - 2 * lost) // (2 if unit == "origin" else 1)
        assert value(res, q + "series x origins used", **c) == 24 - 2 * lost
        assert value(res, q + "series x origins dropped (a method is NA)", **c) == 2 * lost
        assert value(res, q + "number of origins without a pair", **c) == lost
        i, j = np.triu_indices(len(x))
        d, r = y - x, np.log(y / x)
        assert value(res, q + "Hodges-Lehmann estimate of the RMSSE difference, tan minus power", **c) \
            == pytest.approx(np.median((d[i] + d[j]) / 2))
        assert value(res, q + "Hodges-Lehmann estimate of the RMSSE ratio, tan to power", **c) \
            == pytest.approx(np.exp(np.median((r[i] + r[j]) / 2)))
        assert value(res, q + "share of pairs where power is better", **c) == np.mean(d > 0)
        p.append(stats.wilcoxon(d).pvalue)
        assert value(res, q + "Wilcoxon p-value, two-sided", **c) == pytest.approx(p[-1])
        both = [stats.wilcoxon(y - 1.01 * x, alternative="less").pvalue, stats.wilcoxon(x - 1.01 * y, alternative="less").pvalue]
        assert [value(res, EQ[k].replace(P, q), **c) for k in ("tan", "power", "p")] == pytest.approx(both + [max(both)])
    for (level, _), a in zip(MARGINS, power_tan.holm(p)):
        assert value(res, q + "Wilcoxon p-value, Holm-adjusted over the four margins", margin=level) == pytest.approx(a)


def test_marginal_tests_not_computable():
    df = frame(["twistts", "twistts_tan"], n=9)
    tan, daily = df.method == "twistts_tan", df.freq == "daily"
    df["rmsse"] = 1 + 0.001 * df.origin.str[1:].astype(int) * tan
    df.loc[daily & tan, "rmsse"] = np.nan                            # the daily margin has no pairs
    df.loc[(df.freq == "hourly") & (df.scheme == "weekly"), "rmsse"] = 1.0   # the weekly margin only zeros
    res, q = compare(df), P + M
    flag = "Wilcoxon test not computable (1: no pairs or only zero differences)"
    assert [value(res, q + flag, margin=m) for m, _ in MARGINS] == [0, 1, 1, 0]
    assert [value(res, EQ["none"].replace(P, q), margin=m) for m, _ in MARGINS] == [0, 1, 0, 0]
    raw = [r["value"] for r in res if r["variable"] == q + "Wilcoxon p-value, two-sided"]
    adj = [r["value"] for r in res if r["variable"] == q + "Wilcoxon p-value, Holm-adjusted over the four margins"]
    assert len(raw) == 2 and adj == pytest.approx([4 * p for p in raw])      # the two missing tests count as 1
    assert value(res, P + "number of sets with a computable Wilcoxon test") == 1      # the four sets only


def whole_script(question, tmp_path, monkeypatch, script=run_experiment):
    """Results of main() of the script on synthetic RMSSE in place of the forecasts read from the cache."""
    methods = NINE + ["twistts_tan"] + (["twistglobal", "twistglobal_tan"] if question == "Q3" else [])
    df = experiment(methods, common.GEF17[:3] + ["VIC"] * (question == "Q2"), n=4)
    df["failed"] = df.rmsse.isna()
    df = df.assign(warned=False, missing=False, cpu=1.0)
    monkeypatch.setattr(script, "load", lambda files: {})
    monkeypatch.setattr(script, "build_tasks", lambda data, args: [])
    monkeypatch.setattr(script, "read_forecasts", lambda data, args, m: (df, df.assign(lead=1, e2=df.rmsse ** 2)))
    monkeypatch.delenv("CLAIMSET_RESULTS", raising=False)
    monkeypatch.setenv("CLAIMSET_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--question", question, "--data", "x_hourly.csv",
                                      "--cache", str(tmp_path)])
    script.main()
    return json.loads((tmp_path / f"results_{question}.json").read_text())


def names_digest(res):
    return hashlib.sha256(json.dumps([[r["variable"], r["conditions"]] for r in res], sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("question", ["Q2", "Q3"])
def test_earlier_rows_of_the_whole_script_are_those_of_version_0_34_4(question, tmp_path, monkeypatch):
    # electricity_rows_0_34_4.json: whole_script() with the two scripts of 0.34.4 (commit 0c2b7a8):
    # the values in order, and a digest of the variables and conditions in the same order
    old = json.loads((Path(__file__).parent / "electricity_rows_0_34_4.json").read_text())[question]
    res = whole_script(question, tmp_path, monkeypatch)
    kept = [r for r in res if not marginal(r)]
    assert names_digest(kept) == old["names"] and len(kept) == len(old["values"])
    assert [r["value"] for r in kept] == pytest.approx(old["values"], rel=1e-9, abs=1e-12, nan_ok=True)
    # marginal rows are never picked up by a query for the earlier rows, and are told apart by it
    new = [r for r in res if marginal(r)]
    assert new and not {r["variable"] for r in new} & {r["variable"] for r in kept}
    assert all("margin" in r["conditions"] and not {"frequency", "horizon set"} & set(r["conditions"]) for r in new)
    assert not any("margin" in r["conditions"] for r in kept)
    keys = [json.dumps([r["variable"], r["conditions"]], sort_keys=True) for r in res]
    assert len(set(keys)) == len(keys)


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
