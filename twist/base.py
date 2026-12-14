# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Training loop shared by both TWIST models: Adam, clipping, restarts, diagnostics."""

import copy
import math

import numpy as np
import torch

from .layers import DTYPE, FloorCounter, ridge_head


class _TwistBase:
    """Subclasses provide:
        _prepare(data) -> dict of tensors used in training ('y' required)
        _build(rng, prep) -> network (nn.Module with project_(), forward(prep) -> phases,
                              phase_steps(prep) -> (n-1, K) tensor or None)
        _penalty(net) -> exponent ridge penalties (tensor)
        _restart_summary(net) -> dict of fitted quantities, for comparing restarts
    """

    def __init__(self, ridge=1e-6, lr=0.01, n_steps=2000, clip=10.0, n_restarts=5,
                 alias_penalty=0.0, fix_exponents=False, seed=0, verbose=False):
        self.ridge = ridge
        self.lr = lr
        self.n_steps = n_steps
        self.clip = clip
        self.n_restarts = n_restarts
        self.alias_penalty = alias_penalty
        self.fix_exponents = fix_exponents
        self.seed = seed
        self.verbose = verbose
        self.counter = FloorCounter()

    # ------------------------------------------------------------ objective
    def _objective(self, net, prep):
        g = net(prep)
        c, fitted = ridge_head(g, prep["y"], self.ridge)
        mse = torch.mean((prep["y"] - fitted) ** 2)
        obj = mse + self._penalty(net)
        if self.alias_penalty > 0:
            steps = net.phase_steps(prep)
            if steps is not None:
                obj = obj + self.alias_penalty * torch.mean(torch.relu(steps.abs() - math.pi) ** 2)
        return obj, mse, c

    # ------------------------------------------------------------ one restart
    def _train_one(self, net, prep):
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.lr)
        path_mse, path_obj = [], []
        best = (math.inf, None)
        nonfinite = False
        for step in range(self.n_steps):
            opt.zero_grad()
            obj, mse, _ = self._objective(net, prep)
            if not torch.isfinite(obj):
                nonfinite = True
                break
            path_mse.append(mse.item())
            path_obj.append(obj.item())
            if obj.item() < best[0]:   # keep the best iterate, not the last one
                best = (obj.item(), copy.deepcopy(net.state_dict()))
            obj.backward()
            grads_ok = all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
            if not grads_ok:
                nonfinite = True
                break
            torch.nn.utils.clip_grad_norm_(params, self.clip)
            opt.step()
            net.project_()
        if best[1] is not None:
            net.load_state_dict(best[1])
        with torch.no_grad():
            obj, mse, c = self._objective(net, prep)
        return dict(net=net, coef=c.detach(), objective=obj.item(), mse=mse.item(),
                    loss_path=np.array(path_mse), objective_path=np.array(path_obj),
                    nonfinite=nonfinite)

    # ------------------------------------------------------------ restarts
    def _fit_prepared(self, prep):
        self.counter.reset()
        runs = []
        for r in range(self.n_restarts):
            torch.manual_seed(self.seed + r)
            rng = np.random.default_rng(self.seed + r)
            net = self._build(rng, prep, restart=r)
            if self.fix_exponents:
                net.fix_exponents(True)
            run = self._train_one(net, prep)
            run["restart"] = r
            run["summary"] = self._restart_summary(net)
            runs.append(run)
            if self.verbose:
                print(f"restart {r}: mse={run['mse']:.6g} objective={run['objective']:.6g}")
        training_floor_hits = self.counter.hits
        best = min(runs, key=lambda d: d["objective"] if np.isfinite(d["objective"]) else math.inf)
        self.net_ = best["net"]
        self.coef_ = best["coef"]
        self.best_restart_ = best["restart"]
        self.runs_ = runs
        self.net_.eval()

        # diagnostics on the chosen network, on the training data
        self.counter.reset()
        with torch.no_grad():
            g = self.net_(prep)
            steps = self.net_.phase_steps(prep)
        final_floor_hits = self.counter.hits
        diag = {
            "best_restart": best["restart"],
            "mse": best["mse"],
            "objective": best["objective"],
            "loss_path": best["loss_path"],
            "phase_range": torch.stack([g.min(0).values, g.max(0).values], 1).numpy(),
            "floor_hits_training": training_floor_hits,
            "floor_hits_final": final_floor_hits,
            "restarts": [dict(restart=r["restart"], mse=r["mse"], objective=r["objective"],
                              nonfinite=r["nonfinite"], loss_path=r["loss_path"], **r["summary"])
                         for r in runs],
        }
        if steps is not None:
            per_unit = steps.abs().max(0).values.numpy()
            diag["max_phase_step"] = float(per_unit.max())
            diag["max_phase_step_per_unit"] = per_unit
            diag["max_phase_step_over_pi"] = float(per_unit.max() / math.pi)
            diag["aliasing"] = bool(per_unit.max() > math.pi)
        self.diagnostics_ = diag
        return self

    def _predict_prepared(self, prep):
        with torch.no_grad():
            g = self.net_(prep)
            X = torch.cat([torch.ones(g.shape[0], 1, dtype=DTYPE), torch.sin(g)], 1)
            return (X @ self.coef_).numpy()
