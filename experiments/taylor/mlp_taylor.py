# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""MLP on Taylor's series, trained like TWIST for a fair comparison.

Inputs: sin and cos of the daily (48) and weekly (336) positions. Hidden layers: tanh.
Output layer: ridge least squares inside every step (as TWIST's head), on standardised y.
Hidden weights: Adam (lr 0.01, 2000 steps, clip 10, best iterate kept), then L-BFGS (200
iterations, kept if better). 20 restarts, the best objective kept. Fitted on y and on dy.
Widths: one layer H in {4, 8, 16, 32, 64}, chosen by the rolling origin of run_taylor.py
(origins 4, 3, 2, 1 weeks before the end of training); two layers 16-8 as a check.

Usage:  python experiments/taylor/mlp_taylor.py run      (all jobs, 24 worker processes)
"""
import copy
import json
import math
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_taylor as R  # noqa: E402

CONFIGS = {"H4": (4,), "H8": (8,), "H16": (16,), "H32": (32,), "H64": (64,), "H16-8": (16, 8)}
N_RESTARTS, N_STEPS, LR, CLIP, LBFGS_ITER, RIDGE = 20, 2000, 0.01, 10.0, 200, 1e-6


def n_params(widths, p=4):
    n, k = 0, p
    for h in widths:
        n += h * (k + 1)
        k = h
    return n + k + 1               # output layer: intercept + one weight per last unit


def features(t):
    import torch
    t = torch.as_tensor(t, dtype=torch.float64)
    a, b = 2 * math.pi * t / R.DAY, 2 * math.pi * t / R.WEEK
    return torch.stack([torch.sin(a), torch.cos(a), torch.sin(b), torch.cos(b)], 1)


def mlp_fit(widths, seed0=0):
    """Returns fit(t, y, t_new) -> (fitted, forecast), as run_taylor.forecast_on expects."""
    import torch
    from torch import nn
    torch.set_num_threads(1)

    def head(Hm, y):
        X = torch.cat([torch.ones(Hm.shape[0], 1, dtype=torch.float64), Hm], 1)
        P = torch.eye(X.shape[1], dtype=torch.float64)
        P[0, 0] = 0
        c = torch.linalg.solve(X.T @ X / len(y) + RIDGE * P, X.T @ y / len(y))
        return c, X @ c

    def fit(t, y, t_new):
        F, Fn = features(t), features(t_new)
        mu, sd = float(np.mean(y)), float(np.std(y))
        ys = torch.as_tensor((y - mu) / sd, dtype=torch.float64)
        best_run = None
        for r in range(N_RESTARTS):
            torch.manual_seed(seed0 + r)
            layers, k = [], 4
            for h in widths:
                lin = nn.Linear(k, h).double()
                nn.init.xavier_normal_(lin.weight)
                layers += [lin, nn.Tanh()]
                k = h
            net = nn.Sequential(*layers)
            params = list(net.parameters())

            def obj():
                return torch.mean((ys - head(net(F), ys)[1]) ** 2)
            opt = torch.optim.Adam(params, lr=LR)
            best = (math.inf, None)
            for _ in range(N_STEPS):
                opt.zero_grad()
                L = obj()
                if not torch.isfinite(L):
                    break
                if L.item() < best[0]:
                    best = (L.item(), copy.deepcopy(net.state_dict()))
                L.backward()
                torch.nn.utils.clip_grad_norm_(params, CLIP)
                opt.step()
            net.load_state_dict(best[1])
            before, saved = best[0], copy.deepcopy(net.state_dict())
            lb = torch.optim.LBFGS(params, lr=1.0, max_iter=LBFGS_ITER, history_size=20,
                                   line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                   tolerance_change=1e-15)

            def closure():
                lb.zero_grad()
                L = obj()
                L.backward()
                return L
            try:
                lb.step(closure)
                with torch.no_grad():
                    after = obj().item()
            except RuntimeError:
                after = math.nan
            if not (np.isfinite(after) and after < before):
                net.load_state_dict(saved)
                after = before
            if best_run is None or after < best_run[0]:
                best_run = (after, copy.deepcopy(net.state_dict()), net)
        net = best_run[2]
        net.load_state_dict(best_run[1])
        with torch.no_grad():
            c, fitted = head(net(F), ys)
            Hn = net(Fn)
            fc = torch.cat([torch.ones(Hn.shape[0], 1, dtype=torch.float64), Hn], 1) @ c
        return fitted.numpy() * sd + mu, fc.numpy() * sd + mu
    return fit


def job(args):
    name, target, origin = args
    x, _ = R.load()
    data = x if origin == "full" else x[:origin]
    fitted, fc = R.forecast_on(target, mlp_fit(CONFIGS[name]), data)
    out = {"config": name, "target": target, "origin": origin}
    if origin == "full":
        out.update(fitted=fitted.tolist(), forecast=fc.tolist())
    else:
        out["rmse"] = R.rmse(fc, x[origin:origin + R.H])
    return out


def run():
    from multiprocessing import Pool
    x, _ = R.load()
    n = len(x)
    origins = [n - k * R.H for k in (4, 3, 2, 1)]
    jobs = [(c, g, o) for c in CONFIGS for g in ("y", "dy") for o in origins + ["full"]]
    jobs.sort(key=lambda j: -sum(CONFIGS[j[0]]))           # biggest first
    with Pool(24) as pool:
        results = pool.map(job, jobs, chunksize=1)
    sel = {}
    for g in ("y", "dy"):
        scores = {c: float(np.mean([r["rmse"] for r in results
                                    if r["config"] == c and r["target"] == g and r["origin"] != "full"]))
                  for c in CONFIGS}
        one_layer = {c: s for c, s in scores.items() if c != "H16-8"}
        sel[g] = {"ro_rmse": scores, "chosen": min(one_layer, key=one_layer.get)}
    for r in results:
        if r["origin"] == "full":
            r["n_params"] = n_params(CONFIGS[r["config"]])
            json.dump(r, open(os.path.join(R.OUT, f"mlp_{r['config']}_{r['target']}.json"), "w"))
    json.dump(sel, open(os.path.join(R.OUT, "mlp_selection.json"), "w"), indent=1)
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    run()
