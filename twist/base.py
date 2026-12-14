# Copyright 2026 OpenForecast Ltd
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
"""Training shared by both TWIST models: standardised y, two-stage Adam, L-BFGS polish,
restarts and diagnostics."""

import copy
import math

import numpy as np
import torch

from .layers import DTYPE, FloorCounter, design, ridge_head


class _TwistBase:
    """Subclasses provide:
        _build(rng, prep, restart) -> network with forward(prep) -> phases (n, K),
            hidden_values(prep), project_(), exponent_params(), shift_params(),
            log_exponents_all(), phase_steps(prep, create_graph) -> (n_steps, K) or None
        _extra_penalty(net) -> tensor (optional)
        _restart_summary(net) -> dict
    """

    def __init__(self, ridge=1e-6, lr=0.01, n_steps=2000, stage1_fraction=0.25, clip=10.0,
                 n_restarts=20, lambda_exponent=0.0, alias_penalty=0.0, fix_exponents=False,
                 lbfgs=True, lbfgs_iter=200, seed=0, verbose=False):
        self.ridge = ridge
        self.lr = lr
        self.n_steps = n_steps
        self.stage1_fraction = stage1_fraction
        self.clip = clip
        self.n_restarts = n_restarts
        self.lambda_exponent = lambda_exponent
        self.alias_penalty = alias_penalty
        self.fix_exponents = fix_exponents
        self.lbfgs = lbfgs
        self.lbfgs_iter = lbfgs_iter
        self.seed = seed
        self.verbose = verbose
        self.counter = FloorCounter()

    def _fixed_exponent_params(self, net):
        """Exponent parameters held at their starting values for the whole fit."""
        if self.fix_exponents is True:
            return net.exponent_params()
        if not self.fix_exponents:
            return []
        raise ValueError("fix_exponents must be True or False for this model")

    # ------------------------------------------------------------ objective
    def _extra_penalty(self, net):
        return torch.zeros((), dtype=DTYPE)

    def _objective(self, net, prep):
        """Objective on standardised y: MSE + penalties. Returns (objective, mse, coef)."""
        g = net(prep)
        c, fitted = ridge_head(g, prep["y"], self.ridge)
        mse = torch.mean((prep["y"] - fitted) ** 2)
        obj = mse + self._extra_penalty(net)
        if self.lambda_exponent > 0:
            obj = obj + self.lambda_exponent * (net.log_exponents_all() ** 2).sum()
        if self.alias_penalty > 0:
            steps = net.phase_steps(prep, create_graph=True)
            if steps is not None:
                obj = obj + self.alias_penalty * torch.mean(torch.relu(steps.abs() - math.pi) ** 2)
        return obj, mse, c

    # ------------------------------------------------------------ one restart
    def _train_one(self, net, prep):
        exp_params = net.exponent_params()
        for p in self._fixed_exponent_params(net):
            p.requires_grad_(False)
        stage1_frozen = {id(p) for p in exp_params + net.shift_params()}
        params = [p for p in net.parameters() if p.requires_grad]
        n1 = int(round(self.stage1_fraction * self.n_steps))
        if all(id(p) in stage1_frozen for p in params):
            n1 = 0      # stage 1 would freeze everything (e.g. SeasonalTwist): skip it, so
            #             all n_steps are active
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
            if step < n1:              # stage 1: exponents and shifts held fixed
                for p in params:
                    if id(p) in stage1_frozen:
                        p.grad = None
            live = [p for p in params if p.grad is not None]
            if not all(torch.isfinite(p.grad).all() for p in live):
                nonfinite = True
                break
            torch.nn.utils.clip_grad_norm_(live, self.clip)
            opt.step()
            net.project_()
        if best[1] is not None:
            net.load_state_dict(best[1])
        before_polish = self._restart_summary(net)       # state after Adam, for diagnostics
        lbfgs_gain = self._polish(net, prep, params) if self.lbfgs and params else 0.0
        with torch.set_grad_enabled(self.alias_penalty > 0):   # the alias term needs dg/dt
            obj, mse, c = self._objective(net, prep)
        return dict(net=net, coef_std=c.detach(), objective=obj.item(), mse_std=mse.item(),
                    loss_path=np.array(path_mse), objective_path=np.array(path_obj),
                    nonfinite=nonfinite, lbfgs_gain=lbfgs_gain, stage1_steps=n1,
                    before_polish=before_polish)

    def _polish(self, net, prep, params):
        """L-BFGS on the same objective; kept only if the objective improved."""
        def value():
            return self._objective(net, prep)[0]
        with torch.set_grad_enabled(self.alias_penalty > 0):
            before = value().item()
        saved = copy.deepcopy(net.state_dict())
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=self.lbfgs_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                tolerance_change=1e-15)

        def closure():
            opt.zero_grad()
            obj = value()
            obj.backward()
            return obj
        try:
            opt.step(closure)
            net.project_()
            after = value().item()
        except RuntimeError:          # e.g. a singular solve on a wild line-search step
            after = math.nan
        if np.isfinite(after) and after < before:
            return before - after
        net.load_state_dict(saved)
        return 0.0

    # ------------------------------------------------------------ restarts
    def _standardise(self, y):
        y = np.asarray(y, dtype=float).ravel()
        self.y_mean_ = float(y.mean())
        self.y_sd_ = float(y.std()) or 1.0
        return torch.tensor((y - self.y_mean_) / self.y_sd_, dtype=DTYPE)

    def _fit_prepared(self, prep):
        self.counter.reset()
        runs = []
        for r in range(self.n_restarts):
            torch.manual_seed(self.seed + r)
            rng = np.random.default_rng(self.seed + r)
            net = self._build(rng, prep, restart=r)
            run = self._train_one(net, prep)
            run["restart"] = r
            run["mse"] = run["mse_std"] * self.y_sd_ ** 2
            run["summary"] = self._restart_summary(net)
            runs.append(run)
            if self.verbose:
                print(f"restart {r}: mse={run['mse']:.6g} objective={run['objective']:.6g} "
                      f"lbfgs gain={run['lbfgs_gain']:.3g}")
        training_floor_hits = self.counter.hits
        best = min(runs, key=lambda d: d["objective"] if np.isfinite(d["objective"]) else math.inf)
        self.net_ = best["net"]
        self._set_coef_from_std(best["coef_std"])
        self.best_restart_ = best["restart"]
        self.runs_ = runs
        self.net_.eval()

        self.counter.reset()
        with torch.no_grad():
            g = self.net_(prep)
        steps = self.net_.phase_steps(prep, create_graph=False)
        final_floor_hits = self.counter.hits
        diag = {
            "best_restart": best["restart"],
            "mse": best["mse"],
            "objective_standardised": best["objective"],
            "loss_path": best["loss_path"],
            "stage1_steps": best["stage1_steps"],
            "lbfgs_gain": best["lbfgs_gain"],
            "phase_range": torch.stack([g.min(0).values, g.max(0).values], 1).numpy(),
            "floor_hits_training": training_floor_hits,
            "floor_hits_final": final_floor_hits,
            "restarts": [dict(restart=r["restart"], mse=r["mse"], objective=r["objective"],
                              nonfinite=r["nonfinite"], lbfgs_gain=r["lbfgs_gain"],
                              loss_path=r["loss_path"], before_polish=r["before_polish"],
                              **r["summary"]) for r in runs],
        }
        if steps is not None:
            per_unit = steps.detach().abs().max(0).values.numpy()
            diag["max_phase_step"] = float(per_unit.max())
            diag["max_phase_step_per_unit"] = per_unit
            diag["max_phase_step_over_pi"] = float(per_unit.max() / math.pi)
            diag["aliasing"] = bool(per_unit.max() > math.pi)
        self.diagnostics_ = diag
        return self

    # ------------------------------------------------------------ head in original units
    def _set_coef_from_std(self, c):
        c = c.detach().clone() * self.y_sd_
        c[0] += self.y_mean_
        self.coef_ = c

    def _predict_prepared(self, prep):
        with torch.no_grad():
            return (design(self.net_(prep)) @ self.coef_).numpy()

    def _refit_head_prepared(self, prep, y):
        """Re-solve the head for the current hidden parameters on (inputs, y)."""
        ys = torch.tensor(np.asarray(y, dtype=float).ravel(), dtype=DTYPE)
        with torch.no_grad():
            c, _ = ridge_head(self.net_(prep), ys, self.ridge)
        self.coef_ = c
        return self

    def _head_dict(self):
        c = self.coef_.numpy()
        K = (len(c) - 1) // 2
        return {"c0": float(c[0]), "a": c[1:K + 1].copy(), "e": c[K + 1:].copy()}

    def _set_head(self, params):
        a = np.asarray(params["a"], dtype=float)
        e = np.asarray(params["e"], dtype=float)
        self.coef_ = torch.tensor(np.concatenate([[float(params["c0"])], a, e]), dtype=DTYPE)
