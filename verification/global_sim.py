# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""The simulation of verification/global_plan.md ("Simulation", "Computational time"; the
choices it left open are under "Implementation decisions", "Simulation"): TwistGlobal against
TwistTS fitted to each series and the oracle, six scenarios, K in {2, 10, 50} series of
n in {48, 240} observations, 10 replications, horizon 24.

One task is one replication of one cell (scenario, K, n): it draws the K series, fits
TwistGlobal to all of them (in scenario 6 also with transform="log") and TwistTS to each, times
every fit and forecast inside its own worker process (threads pinned to 1), and writes its own
file under verification/global_sim_parts/ (forecasts included; not committed; a rerun resumes).
"summary" gathers the parts into verification/results/global_sim.json and global_sim.md and
plots the ten worst series to verification/global_sim_worst_*.png (not committed).

Usage:  nice -n 19 .venv/bin/python verification/global_sim.py run WORKERS [SCENARIO K N] | summary | all WORKERS
        nice -n 19 .venv/bin/python verification/global_sim.py confirm-twist WORKERS --master-seed S
confirm-twist: TwistGlobal with smoother='twist' (trend clock) against the default 'theta' on the
same cells, new series (rng seeded [S, scenario, K, n, rep] instead of [scenario, K, n, rep]); in
scenario 6 also both with transform="log" (reported apart). No TwistTS fits. At n = 48, where
harmonics="auto" raises, one harmonic per clock (twist_harmonics). Parts to
global_twist_parts/, the RMSSE per series to global_twist.md, the regret of the two arms
(verification/regret.py; loss RMSSE as in global_rmsse.py) to $CLAIMSET_RESULTS.
Under `claimset lab run` (CLAIMSET_RUN_DIR set) the parts, results and plots go to that fresh
folder instead, and "all" also writes global_rmsse.md there and the RMSSE per cell to
$CLAIMSET_RESULTS.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twist import TwistGlobal, TwistTS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.environ.get("CLAIMSET_RUN_DIR")
PARTS = os.path.join(RUN_DIR or HERE, "global_sim_parts")
JSON = os.path.join(RUN_DIR or os.path.join(HERE, "results"), "global_sim.json")
MD = os.path.join(RUN_DIR or os.path.join(HERE, "results"), "global_sim.md")
PLOTS = RUN_DIR or HERE
SCENARIOS, KS, NS, REPS, H, M = (1, 2, 3, 4, 5, 6), (2, 10, 50), (48, 240), 10, 24, 24.0
B, LEVEL_SD, NOISE_SD = 10000, 0.05, 0.5


def shape(t, lag=0.0, d=2.0, w=0.4):
    """s(u) = sin(2 pi u^d) + w cos(4 pi u^d), u the phase of t + lag in the cycle of 24."""
    u = np.remainder(t + lag, M) / M
    return np.sin(2 * np.pi * u ** d) + w * np.cos(4 * np.pi * u ** d)


def draw(scenario, K, n, rep, master=None):
    """The K series of one replication: in-sample t and y (NaN where missing), horizon t and y,
    and the oracle (the conditional mean given the true state at the origin)."""
    rng = np.random.default_rng([scenario, K, n, rep] if master is None else [master, scenario, K, n, rep])
    out = []
    for i in range(K):
        start = int(rng.integers(0, n + 1)) if scenario == 5 else 0
        t = start + np.arange(n + H, dtype=float)
        walk = np.cumsum(rng.normal(0, LEVEL_SD, n + H))
        noise = rng.normal(0, NOISE_SD, n + H)
        mean, scale = rng.uniform(10, 100), rng.uniform(1, 20)
        if scenario == 2:
            seas = lambda tt, d=rng.uniform(0.5, 2), w=rng.uniform(-0.6, 0.6): shape(tt, d=d, w=w)  # noqa: E731
        elif scenario == 4:
            seas = lambda tt, lag=rng.uniform(0, 24): shape(tt, lag)  # noqa: E731
        elif scenario == 3 and i >= K // 2:
            seas = lambda tt: 0.0 * tt  # noqa: E731
        else:
            seas = shape
        th = t[n:]
        if scenario == 6:
            slope = rng.uniform(0, 0.1)
            level = 50 + slope * (t - start) + walk
            y = scale * (level * (1 + 0.2 * seas(t)) + noise)
            oracle = scale * (50 + slope * (th - start) + walk[n - 1]) * (1 + 0.2 * seas(th))
        else:
            y = mean + scale * (walk + seas(t) + noise)
            oracle = mean + scale * (walk[n - 1] + seas(th))
        y_in = y[:n].copy()
        if scenario == 5:
            g = n // 4
            a = int(rng.integers(0, n - g + 1))
            y_in[a:a + g] = np.nan
            seen = np.flatnonzero(np.isfinite(y_in))
            y_in[rng.choice(seen, int(round(0.05 * n)), replace=False)] = np.nan
        out.append({"t": t[:n], "y": y_in, "th": th, "yh": y[n:], "oracle": oracle})
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def part_file(scenario, K, n, rep):
    return os.path.join(PARTS, f"s{scenario}_K{K}_n{n}_r{rep}.json")


def fit_global(series, transform, smoother="theta", harmonics="auto"):
    """Fit and forecast of TwistGlobal on all series; wall seconds of both."""
    t = np.concatenate([s["t"] for s in series])
    y = np.concatenate([s["y"] for s in series])
    lab = np.repeat(np.arange(len(series)), [len(s["t"]) for s in series])
    tic = time.perf_counter()
    m = TwistGlobal(periods=[M], warp="power", transform=transform, smoother=smoother, harmonics=harmonics).fit(t, y, lab)
    fc = [m.predict(s["th"], np.full(H, i)) for i, s in enumerate(series)]
    sec = time.perf_counter() - tic
    lam = m.diagnostics_["lambda"]
    return fc, sec, {"lambda": None if np.isinf(lam) else float(lam), "weight": float(m.diagnostics_["weight"])}


def task(spec):
    """One replication of one cell; writes its part file."""
    torch.set_num_threads(1)
    scenario, K, n, rep = spec
    series = draw(scenario, K, n, rep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)         # 'auto' on two cycles
        fc_g, sec_g, sel = fit_global(series, None)
        fc_l, sec_l, sel_l = fit_global(series, "log") if scenario == 6 else (None, None, None)
        fc_t, sec_t = [], 0.0
        for s in series:
            seen = np.isfinite(s["y"])
            tic = time.perf_counter()
            fc_t.append(TwistTS(periods=[M], warp="power").fit(s["t"][seen], s["y"][seen]).predict(s["th"]))
            sec_t += time.perf_counter() - tic
    rows = []
    for i, s in enumerate(series):
        r = {"scenario": scenario, "K": K, "n": n, "rep": rep, "series": i,
             "rmse_global": rmse(fc_g[i], s["yh"]), "rmse_ts": rmse(fc_t[i], s["yh"]),
             "rmse_oracle": rmse(s["oracle"], s["yh"])}
        if scenario == 6:
            r["rmse_global_log"] = rmse(fc_l[i], s["yh"])
        rows.append(r)
    out = {"set": {"scenario": scenario, "K": K, "n": n, "rep": rep, **sel,
                   "seconds_global": sec_g, "seconds_ts": sec_t},
           "series": rows,
           "curves": [{k: np.asarray(v).tolist() for k, v in s.items()} | {
               "fc_global": np.asarray(fc_g[i]).tolist(), "fc_ts": np.asarray(fc_t[i]).tolist(),
               "fc_global_log": None if fc_l is None else np.asarray(fc_l[i]).tolist()}
               for i, s in enumerate(series)]}
    if scenario == 6:
        out["set"].update({"lambda_log": sel_l["lambda"], "weight_log": sel_l["weight"],
                           "seconds_global_log": sec_l})
    tmp = part_file(*spec) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, allow_nan=True)
    os.replace(tmp, part_file(*spec))
    return spec, sec_g, sec_t


def all_tasks():
    """Largest first, so that the pool ends with the short ones."""
    tasks = [(s, K, n, r) for s in SCENARIOS for K in KS for n in NS for r in range(REPS)]
    return sorted(tasks, key=lambda x: -x[1] * x[2])


def run(workers, only=None):
    os.makedirs(PARTS, exist_ok=True)
    todo = [x for x in all_tasks() if not os.path.exists(part_file(*x))
            and (only is None or x[:3] == only)]
    print(f"{len(todo)} tasks, {workers} workers", flush=True)
    tic = time.time()
    with Pool(workers, maxtasksperchild=1) as pool:
        for spec, sg, st in pool.imap_unordered(task, todo):
            print(f"{spec}: global {sg:.1f}s, TwistTS {st:.1f}s, elapsed {time.time() - tic:.0f}s", flush=True)


# ---------------------------------------------------------------------------------- summary
def boot_gm(by_rep, rng):
    """Geometric mean of the ratios pooled over replications, and its 95% percentile bootstrap
    interval resampling replications. by_rep: one array of log ratios per replication."""
    sums = np.array([v.sum() for v in by_rep])
    cnts = np.array([len(v) for v in by_rep])
    idx = rng.integers(0, len(by_rep), (B, len(by_rep)))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.exp(sums.sum() / cnts.sum())), *np.exp(np.percentile(bs, [2.5, 97.5])).tolist()


def verdict(lo, hi):
    return "better" if hi < 1 else "worse" if lo > 1 else "no difference shown"


def weights_text(ws):
    vals, cnt = np.unique(np.round(ws, 3), return_counts=True)
    return ", ".join(f"{v:g}x{c}" if c > 1 else f"{v:g}" for v, c in zip(vals[::-1], cnt[::-1]))


def summary():
    parts = {x: json.load(open(part_file(*x))) for x in all_tasks() if os.path.exists(part_file(*x))}
    missing = len(all_tasks()) - len(parts)
    sets = [p["set"] for p in parts.values()]
    rows = [r for p in parts.values() for r in p["series"]]
    sets.sort(key=lambda s: (s["scenario"], s["K"], s["n"], s["rep"]))
    rows.sort(key=lambda r: (r["scenario"], r["K"], r["n"], r["rep"], r["series"]))
    with open(JSON, "w") as f:
        json.dump({"note": "verification/global_sim.py; lambda null = infinite (delta = 0)",
                   "sets": sets, "series": rows}, f, indent=0)

    rng = np.random.default_rng(0)
    lines = ["# TwistGlobal simulation (verification/global_sim.py)", "",
             "Plan: verification/global_plan.md. Ratios are geometric means over series and "
             "replications with 95% percentile bootstrap intervals resampling the 10 replications "
             f"(B = {B}). Verdict by the plan's rule on G/TS: better if the whole interval is below 1, "
             "worse if above 1. Time: TwistGlobal fit+forecast for all K series against the sum "
             "of the K TwistTS fits+forecasts; geometric mean over replications. s/series: mean "
             "over replications of seconds / K. Weight w = lambda / (1 + lambda) chosen by GCV, "
             "one per replication (value x count).", ""]
    if missing:
        lines += [f"**{missing} tasks missing.**", ""]
    lines += ["| scen | K | n | G/TS | verdict | G/oracle | TS/oracle | time G/TS | s/series G | s/series TS | weights |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda e: f"{e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]"  # noqa: E731
    cells = []
    for sc in SCENARIOS:
        for arm in ([""] if sc != 6 else ["", "_log"]):
            for K in KS:
                for n in NS:
                    ss = [s for s in sets if (s["scenario"], s["K"], s["n"]) == (sc, K, n)]
                    if not ss:
                        continue
                    reps = [s["rep"] for s in ss]
                    rr = [[r for r in rows if (r["scenario"], r["K"], r["n"], r["rep"]) == (sc, K, n, q)] for q in reps]
                    lg = lambda a, b: [np.log([r[a] / r[b] for r in x]) for x in rr]  # noqa: E731
                    gt, go, to = boot_gm(lg("rmse_global" + arm, "rmse_ts"), rng), \
                        boot_gm(lg("rmse_global" + arm, "rmse_oracle"), rng), boot_gm(lg("rmse_ts", "rmse_oracle"), rng)
                    tm = boot_gm([np.log([s["seconds_global" + arm] / s["seconds_ts"]]) for s in ss], rng)
                    spg = np.mean([s["seconds_global" + arm] / K for s in ss])
                    spt = np.mean([s["seconds_ts"] / K for s in ss])
                    label = f"{sc}{' log' if arm else (' None' if sc == 6 else '')}"
                    cells.append((label, K, n, gt, verdict(gt[1], gt[2])))
                    lines.append(f"| {label} | {K} | {n} | {fmt(gt)} | {verdict(gt[1], gt[2])} | {fmt(go)} | "
                                 f"{fmt(to)} | {fmt(tm)} | {spg:.2f} | {spt:.2f} | "
                                 f"{weights_text([s['weight' + arm] for s in ss])} |")

    worst = sorted(rows, key=lambda r: -r["rmse_global"] / r["rmse_ts"])[:10]
    lines += ["", "## Ten worst series (largest RMSE TwistGlobal / TwistTS, transform None)", "",
              "| # | scen | K | n | rep | series | G/TS | G/oracle | TS/oracle | plot |", "|---|---|---|---|---|---|---|---|---|---|"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_all, axes = plt.subplots(5, 2, figsize=(13, 15))
    for j, r in enumerate(worst, 1):
        c = parts[(r["scenario"], r["K"], r["n"], r["rep"])]["curves"][r["series"]]
        name = f"global_sim_worst_{j:02d}.png"
        for ax in ([plt.subplots(figsize=(9, 4))[1]], [axes.flat[j - 1]]):
            ax = ax[0]
            ax.plot(c["t"], c["y"], ".", color="0.5", ms=3, label="in-sample")
            ax.plot(c["th"], c["yh"], ".", color="k", ms=3, label="holdout")
            ax.plot(c["th"], c["oracle"], color="k", lw=1, label="oracle")
            ax.plot(c["th"], c["fc_global"], color="C3", lw=1.5, label="TwistGlobal")
            ax.plot(c["th"], c["fc_ts"], color="C0", lw=1.5, label="TwistTS")
            ax.set_title(f"#{j}: scen {r['scenario']}, K {r['K']}, n {r['n']}, rep {r['rep']}, "
                         f"series {r['series']}; G/TS {r['rmse_global'] / r['rmse_ts']:.2f}", fontsize=9)
            if ax.figure is not fig_all:
                ax.legend(fontsize=7)
                ax.figure.tight_layout()
                ax.figure.savefig(os.path.join(PLOTS, name), dpi=90)
                plt.close(ax.figure)
        lines.append(f"| {j} | {r['scenario']} | {r['K']} | {r['n']} | {r['rep']} | {r['series']} | "
                     f"{r['rmse_global'] / r['rmse_ts']:.2f} | {r['rmse_global'] / r['rmse_oracle']:.2f} | "
                     f"{r['rmse_ts'] / r['rmse_oracle']:.2f} | {name} |")
    axes.flat[0].legend(fontsize=7)
    fig_all.tight_layout()
    fig_all.savefig(os.path.join(PLOTS, "global_sim_worst_all.png"), dpi=70)
    with open(MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


TWIST_PARTS = os.path.join(RUN_DIR or HERE, "global_twist_parts")
ARMS = ("theta", "twist")


def twist_part(scenario, K, n, rep):
    return os.path.join(TWIST_PARTS, f"s{scenario}_K{K}_n{n}_r{rep}.json")


def twist_harmonics(n, smoother):
    """harmonics of confirm-twist: 'auto', except where 'auto' raises (n - 3 M < 3: no series has
    more than three cycles, n = 48), one harmonic per clock, the rule of PL5 (level_trends.py):
    theta 1, twist [1, 1] (the cycle and the trend clock)."""
    if n - 3 * M >= 3:
        return "auto"
    return [1, 1] if smoother == "twist" else 1


def task_twist(spec):
    """confirm-twist: one replication of one cell, both arms (and their log forms in scenario 6)."""
    from global_rmsse import rmsse
    torch.set_num_threads(1)
    scenario, K, n, rep, master = spec
    series = draw(scenario, K, n, rep, master)
    out = {"set": {"scenario": scenario, "K": K, "n": n, "rep": rep, "master": master}, "series": []}
    fcs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for arm in ARMS:
            for transform in ([None, "log"] if scenario == 6 else [None]):
                name = arm + (" log" if transform else "")
                fcs[name], sec, sel = fit_global(series, transform, arm, twist_harmonics(n, arm))
                out["set"][name] = {"seconds": sec, **sel}
    for i, s in enumerate(series):
        out["series"].append({"series": i, **{f"rmsse {name}": float(rmsse(s["t"], s["y"], s["th"], s["yh"], fc[i]))
                                               for name, fc in fcs.items()},
                              **{f"rmse {name}": rmse(fc[i], s["yh"]) for name, fc in fcs.items()}})
    tmp = twist_part(*spec[:4]) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, allow_nan=True)
    os.replace(tmp, twist_part(*spec[:4]))
    return spec, {k: v["seconds"] for k, v in out["set"].items() if isinstance(v, dict)}


def confirm_twist(workers, master):
    import regret
    os.makedirs(TWIST_PARTS, exist_ok=True)
    only = os.environ.get("GLOBAL_SIM_ONLY")                    # "s,K,n,reps": a rehearsal subset
    tasks = [x + (master,) for x in all_tasks()]
    if only:
        sc, K, n, reps = map(int, only.split(","))
        tasks = [x for x in tasks if x[:3] == (sc, K, n) and x[3] < reps]
    todo = [x for x in tasks if not os.path.exists(twist_part(*x[:4]))]
    print(f"{len(todo)} tasks, {workers} workers", flush=True)
    tic = time.time()
    with Pool(workers, maxtasksperchild=1) as pool:
        for spec, sec in pool.imap_unordered(task_twist, todo):
            print(f"{spec[:4]}: " + ", ".join(f"{k} {v:.1f}s" for k, v in sec.items())
                  + f", elapsed {time.time() - tic:.0f}s", flush=True)
    parts = {x[:4]: json.load(open(twist_part(*x[:4]))) for x in tasks}
    rows, lines = [], ["# TwistGlobal: smoother='twist' against 'theta' (verification/global_sim.py confirm-twist)", "",
                       f"Master seed {master}. RMSSE (as global_rmsse.py), mean over the K x replications series of a "
                       "cell (MCSE: sd / sqrt(number of series), series of one replication share a fit); regret = mean "
                       "/ the lower of the two arms. Seconds: fit and forecast of the K series, mean over replications.", ""]
    for arms, label in ((ARMS, "untransformed"), (tuple(a + " log" for a in ARMS), "transform='log' (scenario 6)")):
        losses, secs = {}, {}
        for (sc, K, n, rep), p in sorted(parts.items()):
            if f"rmsse {arms[0]}" not in p["series"][0]:
                continue
            cell = losses.setdefault((sc, K, n), {a: [] for a in arms})
            for a in arms:
                cell[a] += [r[f"rmsse {a}"] for r in p["series"]]
                secs.setdefault((sc, K, n, a), []).append(p["set"][a]["seconds"])
        part = regret.rows(losses, "RMSSE", key="smoother", cell_names=("scenario", "K", "n"))
        rows += part
        get = {(x["variable"], tuple(sorted(x["conditions"].items()))): x["value"] for x in part}
        lines += [f"## {label}", "", "| scen | K | n | " + " | ".join(f"{a} RMSSE (MCSE)" for a in arms)
                  + " | " + " | ".join(f"regret {a}" for a in arms) + " | " + " | ".join(f"s {a}" for a in arms) + " |",
                  "|---|---|---|" + "---|" * (3 * len(arms))]
        for (sc, K, n) in losses:
            cond = lambda a: tuple(sorted({"scenario": sc, "K": K, "n": n, "smoother": a}.items()))  # noqa: E731
            lines.append(f"| {sc} | {K} | {n} | " + " | ".join(
                f"{get[('mean RMSSE over the series of the cell', cond(a))]:.3f} "
                f"({get[('Monte Carlo standard error of the mean RMSSE of the cell', cond(a))]:.3f})" for a in arms)
                + " | " + " | ".join(f"{get[('regret, mean RMSSE relative to the lowest of the cell', cond(a))]:.3f}"
                                     for a in arms)
                + " | " + " | ".join(f"{np.mean(secs[(sc, K, n, a)]):.1f}" for a in arms) + " |")
        lines += ["", "| smoother | maximum regret | mean regret |", "|---|---|---|"]
        lines += [f"| {a} | {get[('maximum regret over the cells', (('smoother', a),))]:.3f} | "
                  f"{get[('mean regret over the cells', (('smoother', a),))]:.3f} |" for a in arms] + [""]
    with open(os.path.join(RUN_DIR or os.path.join(HERE, "results"), "global_twist.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), tuple(int(v) for v in sys.argv[3:6]) if len(sys.argv) > 3 else None)
    elif sys.argv[1] == "confirm-twist":
        confirm_twist(int(sys.argv[2]), int(sys.argv[sys.argv.index("--master-seed") + 1]))
    elif sys.argv[1] == "all":
        import global_rmsse
        run(int(sys.argv[2]))
        summary()
        global_rmsse.main(PARTS, RUN_DIR)
    else:
        summary()
